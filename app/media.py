from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings

AUDIO_MIME = {
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}

VIDEO_MIME = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}

BROWSER_AUDIO_EXTS = set(AUDIO_MIME)
BROWSER_VIDEO_CODECS = {"h264", "vp8", "vp9", "av1"}
BROWSER_AUDIO_CODECS = {"aac", "mp3", "opus", "vorbis", "flac", "pcm_s16le"}


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str], timeout: int = 3600) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError as exc:
        raise MediaError(f"Could not find {cmd[0]}. Is FFmpeg installed and on PATH?") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"{Path(cmd[0]).name} timed out") from exc
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-6:]
        raise MediaError(f"{Path(cmd[0]).name} failed: {' | '.join(tail)}")
    return result


def probe_media(path: Path, settings: Settings) -> dict[str, Any]:
    result = _run(
        [
            settings.ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=120,
    )
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError("FFprobe returned invalid data") from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not audio_streams:
        raise MediaError("This file has no audio track, so it cannot be transcribed.")

    def _duration(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    duration = _duration(fmt.get("duration"))
    if duration is None:
        candidates = [_duration(s.get("duration")) for s in streams]
        candidates = [value for value in candidates if value]
        duration = max(candidates) if candidates else None

    video = video_streams[0] if video_streams else None
    audio = audio_streams[0]
    media_type = "video" if video else "audio"
    return {
        "duration": duration,
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
        "format_name": fmt.get("format_name") or "",
        "media_type": media_type,
        "video_codec": (video or {}).get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "width": (video or {}).get("width"),
        "height": (video or {}).get("height"),
        "sample_rate": audio.get("sample_rate"),
        "channels": audio.get("channels"),
    }


def extract_asr_audio(source: Path, destination: Path, settings: Settings) -> None:
    _run(
        [
            settings.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ]
    )


def _is_browser_video(probe: dict[str, Any], suffix: str) -> bool:
    if suffix not in {".mp4", ".mov", ".webm"}:
        return False
    if probe.get("video_codec") not in BROWSER_VIDEO_CODECS:
        return False
    if probe.get("audio_codec") not in BROWSER_AUDIO_CODECS:
        return False
    return True


def prepare_playback(
    source: Path,
    out_dir: Path,
    probe: dict[str, Any],
    settings: Settings,
) -> tuple[Path, str]:
    """Create a browser-friendly playback file and return (path, mime)."""
    suffix = source.suffix.lower()
    media_type = probe["media_type"]

    if media_type == "audio":
        if suffix in BROWSER_AUDIO_EXTS:
            destination = out_dir / f"playback{suffix}"
            shutil.copy2(source, destination)
            return destination, AUDIO_MIME[suffix]
        destination = out_dir / "playback.m4a"
        _run(
            [
                settings.ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(destination),
            ]
        )
        return destination, "audio/mp4"

    # Video: remux when the codecs are already browser-friendly.
    if _is_browser_video(probe, suffix):
        if suffix == ".webm":
            destination = out_dir / "playback.webm"
            shutil.copy2(source, destination)
            return destination, VIDEO_MIME[".webm"]
        if suffix == ".mov":
            destination = out_dir / "playback.mp4"
            try:
                _run(
                    [
                        settings.ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(source),
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(destination),
                    ]
                )
                return destination, VIDEO_MIME[".mp4"]
            except MediaError:
                pass  # fall through to a full transcode
        else:
            destination = out_dir / "playback.mp4"
            shutil.copy2(source, destination)
            return destination, VIDEO_MIME[".mp4"]

    destination = out_dir / "playback.mp4"
    _run(
        [
            settings.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    return destination, VIDEO_MIME[".mp4"]


def build_poster(source: Path, destination: Path, settings: Settings) -> Path:
    """Extract a single representative frame for the video player poster."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            settings.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "0.2",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            "scale=1280:-2",
            "-q:v",
            "3",
            str(destination),
        ],
        timeout=120,
    )
    return destination


def build_waveform(wav_path: Path, destination: Path, buckets: int = 1200) -> list[float]:
    """Create a compact peak array for the audio player's waveform."""
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        frames = wav.getnframes()
        rate = wav.getframerate()
        if channels != 1 or width != 2:
            raise MediaError("Unexpected WAV format for waveform extraction")
        if frames <= 0:
            peaks = [0.0] * buckets
            destination.write_text(json.dumps(peaks), encoding="utf-8")
            return peaks

        peaks = np.zeros(buckets, dtype=np.float32)
        block_frames = max(rate * 5, 16000)
        offset = 0
        while offset < frames:
            raw = wav.readframes(block_frames)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            count = len(samples)
            positions = (offset + np.arange(count, dtype=np.int64)) * buckets // frames
            np.maximum.at(peaks, positions, np.abs(samples))
            offset += count

    maximum = float(peaks.max())
    if maximum > 0:
        peaks = peaks / maximum
    values = [round(float(value), 3) for value in peaks]
    destination.write_text(json.dumps(values, separators=(",", ":")), encoding="utf-8")
    return values


def read_waveform(path: Path) -> list[float]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def media_mime(path: Path, fallback: str = "application/octet-stream") -> str:
    suffix = path.suffix.lower()
    return VIDEO_MIME.get(suffix) or AUDIO_MIME.get(suffix) or fallback
