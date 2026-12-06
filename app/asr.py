from __future__ import annotations

import gc
import logging
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

from .chunking import normalize_text
from .config import Settings

logger = logging.getLogger(__name__)

SegmentCallback = Callable[[dict[str, Any]], None]
ProgressCallback = Callable[[float, str], None]


class ASRError(RuntimeError):
    pass


def read_wav_mono16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        if channels != 1 or width != 2 or rate != 16000:
            raise ASRError(
                f"Expected 16 kHz mono PCM WAV, got {rate} Hz, {channels} channels, {width * 8}-bit"
            )
        raw = wav.readframes(frames)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def detect_speech(
    audio: np.ndarray,
    settings: Settings,
) -> list[dict[str, float]]:
    """Run Silero VAD and return speech regions in seconds."""
    options = VadOptions(
        threshold=settings.vad_threshold,
        min_speech_duration_ms=settings.vad_min_speech_ms,
        min_silence_duration_ms=max(300, settings.vad_min_silence_ms - 100),
        speech_pad_ms=100,
        max_speech_duration_s=float("inf"),
    )
    regions = get_speech_timestamps(audio, options, sampling_rate=16000)
    return [
        {"start": round(region["start"] / 16000.0, 3), "end": round(region["end"] / 16000.0, 3)}
        for region in regions
    ]


class WhisperEngine:
    """Lazily loaded CTranslate2 Whisper model with a lighter fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model: WhisperModel | None = None
        self._label = ""
        self._reference = ""
        self._lock = threading.RLock()
        self._force_fallback = False

    @property
    def label(self) -> str:
        return self._label

    @property
    def configured_label(self) -> str | None:
        """Best model name available before the lazy load happens."""
        if not self._force_fallback and self._primary_reference():
            return "large-v3-turbo Egyptian (int8)"
        if self._fallback_reference():
            return "faster-whisper small (fallback, int8)"
        return None

    def _primary_reference(self) -> str | None:
        path = self.settings.asr_model_path
        if path is not None and (path / "model.bin").exists():
            return str(path)
        raw = self.settings.asr_model.strip()
        if "/" in raw and not raw.lower().endswith((".bin", ".gguf")):
            # Looks like a Hugging Face repo id, not a missing local path.
            if not raw.startswith(("data/", "models/", "./", ".\\")):
                return raw
        return None

    def _fallback_reference(self) -> str | None:
        path = self.settings.asr_fallback_path
        if path is not None and (path / "model.bin").exists():
            return str(path)
        raw = self.settings.asr_fallback_model.strip()
        if "/" in raw and not raw.startswith(("data/", "models/", "./", ".\\")):
            return raw
        return None

    def _load(self, reference: str, label: str) -> WhisperModel:
        logger.info("Loading Whisper model %s (%s)", reference, label)
        model = WhisperModel(
            reference,
            device=self.settings.asr_device,
            compute_type=self.settings.asr_compute_type,
            cpu_threads=max(1, self.settings.asr_cpu_threads),
            num_workers=1,
            download_root=str(self.settings.asr_download_dir),
        )
        self._model = model
        self._reference = reference
        self._label = label
        return model

    def ensure_model(self) -> WhisperModel:
        with self._lock:
            if self._model is not None:
                return self._model

            primary = None if self._force_fallback else self._primary_reference()
            fallback = self._fallback_reference()

            if primary:
                try:
                    return self._load(primary, "large-v3-turbo Egyptian (int8)")
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Primary ASR model failed to load: %s", exc)
                    if not fallback:
                        raise ASRError(
                            f"Could not load the primary Whisper model. {exc}"
                        ) from exc
                    logger.warning("Falling back to the lighter Whisper model")

            if fallback:
                return self._load(fallback, "faster-whisper small (fallback, int8)")

            raise ASRError(
                "No ASR model is available. Run `uv run scripts/prepare_asr_model.py` "
                "or set ASR_MODEL / ASR_FALLBACK_MODEL in .env."
            )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._reference = ""
            self._label = ""
            gc.collect()

    def force_fallback(self) -> None:
        with self._lock:
            self._model = None
            self._label = ""
            self._force_fallback = True
            gc.collect()

    def transcribe(
        self,
        wav_path: Path,
        duration: float | None,
        *,
        on_segment: SegmentCallback | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        model = self.ensure_model()
        audio = read_wav_mono16k(wav_path)
        actual_duration = float(duration or (len(audio) / 16000.0))

        if on_progress:
            on_progress(10.0, "Detecting speech and pauses…")
        try:
            vad_regions = detect_speech(audio, self.settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("VAD failed; falling back to transcript gaps: %s", exc)
            vad_regions = []
        if on_progress:
            on_progress(13.0, "Transcribing speech…")

        language = self.settings.asr_language.strip() or None
        segments_iter, info = model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=max(1, self.settings.asr_beam_size),
            vad_filter=True,
            vad_parameters={
                "threshold": self.settings.vad_threshold,
                "min_silence_duration_ms": self.settings.vad_min_silence_ms,
                "speech_pad_ms": self.settings.vad_speech_pad_ms,
                "min_speech_duration_ms": self.settings.vad_min_speech_ms,
            },
            condition_on_previous_text=False,
            word_timestamps=False,
            without_timestamps=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )

        segments: list[dict[str, Any]] = []
        last_report = 0.0
        last_percent = -1
        for segment in segments_iter:
            text = normalize_text(segment.text)
            if not text:
                continue
            item = {
                "idx": len(segments),
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": text,
            }
            segments.append(item)
            if on_segment:
                on_segment(item)

            percent = int(min(99.0, 13.0 + 60.0 * (item["end"] / max(actual_duration, 0.1))))
            now = time.monotonic()
            if on_progress and (percent != last_percent or now - last_report > 2.0):
                on_progress(float(percent), "Transcribing speech…")
                last_percent = percent
                last_report = now

        del audio
        gc.collect()

        return {
            "segments": segments,
            "vad_regions": vad_regions,
            "language": getattr(info, "language", None),
            "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "duration": actual_duration,
            "model": self._label,
        }
