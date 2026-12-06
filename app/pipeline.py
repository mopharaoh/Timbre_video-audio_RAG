from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .asr import ASRError, WhisperEngine
from .bm25 import BM25Store
from .chunking import build_chunks
from .config import Settings
from .db import Database
from .embeddings import CohereEmbedder
from .media import (
    MediaError,
    build_poster,
    build_waveform,
    extract_asr_audio,
    prepare_playback,
    probe_media,
)
from .qdrant_store import VectorStore
from .utils import abs_path, rel_path

logger = logging.getLogger(__name__)


class IngestPipeline:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: CohereEmbedder,
        vectors: VectorStore,
        bm25: BM25Store,
        engine: WhisperEngine,
    ):
        self.settings = settings
        self.db = db
        self.embedder = embedder
        self.vectors = vectors
        self.bm25 = bm25
        self.engine = engine

    def _status(
        self,
        media_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
    ) -> None:
        self.db.set_status(
            media_id,
            status=status,
            stage=stage,
            progress=progress,
            message=message,
        )

    def process(self, media_id: str) -> None:
        media = self.db.get_media(media_id)
        if not media:
            return
        media_dir = self.settings.media_root / media_id
        media_dir.mkdir(parents=True, exist_ok=True)
        original = abs_path(media.get("original_path"))
        if original is None or not original.exists():
            self._fail(media_id, "The uploaded file is missing.")
            return

        asr_wav = media_dir / "audio16k.wav"
        waveform_path = media_dir / "waveform.json"
        try:
            self._status(
                media_id,
                status="processing",
                stage="preparing",
                progress=1,
                message="Reading media…",
            )
            probe = probe_media(original, self.settings)
            duration = float(probe.get("duration") or 0.0)
            self.db.update_media(
                media_id,
                duration=duration or None,
                media_type=probe["media_type"],
                size_bytes=int(probe.get("size_bytes") or media.get("size_bytes") or 0),
            )

            self._status(media_id, progress=4, message="Extracting audio…")
            extract_asr_audio(original, asr_wav, self.settings)

            self._status(media_id, progress=7, message="Preparing playback…")
            playback, mime = prepare_playback(original, media_dir, probe, self.settings)
            if probe["media_type"] == "video":
                try:
                    build_poster(playback, media_dir / "poster.jpg", self.settings)
                except Exception:  # noqa: BLE001
                    logger.warning("Could not extract a video poster", exc_info=True)
            build_waveform(asr_wav, waveform_path)
            self.db.update_media(
                media_id,
                playback_path=rel_path(playback),
                mime_type=mime,
                waveform_path=rel_path(waveform_path),
            )

            self.db.clear_segments(media_id)
            self.db.clear_chunks(media_id)
            self.vectors.delete_media(media_id)
            self.bm25.invalidate(media_id)

            self._status(
                media_id,
                status="processing",
                stage="transcribing",
                progress=10,
                message="Loading the speech model…",
            )
            result = self._transcribe_with_fallback(media_id, asr_wav, duration)

            segments = self.db.get_segments(media_id)
            if not segments:
                raise ASRError("No speech was detected in this recording.")

            self._status(
                media_id,
                stage="chunking",
                progress=70,
                message="Finding natural pauses…",
            )
            chunks = build_chunks(segments, result.get("vad_regions", []), self.settings)
            if not chunks:
                raise ASRError("The transcript was empty after chunking.")
            chunk_dicts = [chunk.to_dict(media_id, idx) for idx, chunk in enumerate(chunks)]
            self.db.add_chunks(media_id, chunk_dicts)
            self.db.update_media(
                media_id,
                chunk_count=len(chunk_dicts),
                language=result.get("language"),
                language_probability=result.get("language_probability"),
                asr_model=result.get("model"),
                duration=result.get("duration") or duration or None,
            )

            self._status(
                media_id,
                stage="indexing",
                progress=74,
                message="Creating semantic index…",
            )
            self._embed_and_index(media_id, chunk_dicts)

            self.bm25.invalidate(media_id)
            self.db.update_media(media_id, error=None)
            self._status(
                media_id,
                status="ready",
                stage="ready",
                progress=100,
                message="Ready",
            )
            logger.info(
                "Finished %s: %s segments, %s chunks",
                media_id,
                len(segments),
                len(chunk_dicts),
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Ingestion failed for %s: %s", media_id, exc)
            logger.debug(traceback.format_exc())
            self._fail(media_id, self._friendly_error(exc))
        finally:
            if self.settings.asr_unload_after_job:
                self.engine.unload()
            current = self.db.get_media(media_id)
            if current and current.get("status") == "ready":
                try:
                    asr_wav.unlink(missing_ok=True)
                except OSError:
                    pass

    def _transcribe_with_fallback(
        self,
        media_id: str,
        asr_wav: Path,
        duration: float,
    ) -> dict[str, Any]:
        buffer: list[dict[str, Any]] = []
        last_flush = time.monotonic()

        def flush(force: bool = False) -> None:
            nonlocal last_flush
            if not buffer:
                return
            if not force and len(buffer) < 8 and time.monotonic() - last_flush < 2.0:
                return
            self.db.add_segments(media_id, buffer)
            buffer.clear()
            last_flush = time.monotonic()

        def on_segment(segment: dict[str, Any]) -> None:
            buffer.append(segment)
            flush()

        def on_progress(progress: float, message: str) -> None:
            # ASR reports 10–73; keep the overall ingestion scale readable.
            self._status(
                media_id,
                stage="transcribing",
                progress=progress,
                message=message,
            )

        try:
            result = self.engine.transcribe(
                asr_wav,
                duration,
                on_segment=on_segment,
                on_progress=on_progress,
            )
            flush(force=True)
            return result
        except Exception as exc:  # noqa: BLE001
            flush(force=True)
            logger.warning("ASR failed with %s: %s", self.engine.label or "model", exc)
            if "fallback" in (self.engine.label or "").lower():
                raise
            self.db.clear_segments(media_id)
            self.engine.force_fallback()
            self._status(
                media_id,
                stage="transcribing",
                progress=10,
                message="Retrying with the lighter speech model…",
            )
            result = self.engine.transcribe(
                asr_wav,
                duration,
                on_segment=on_segment,
                on_progress=on_progress,
            )
            flush(force=True)
            return result

    def _embed_and_index(self, media_id: str, chunks: list[dict[str, Any]]) -> None:
        total = len(chunks)
        batch_size = max(1, self.settings.cohere_embed_batch_size)
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk["text"] for chunk in batch]
            vectors = self.embedder.embed_documents(texts)
            self.vectors.upsert_chunks(media_id, batch, vectors)
            done = min(total, start + batch_size)
            progress = 74.0 + 23.0 * (done / max(1, total))
            self._status(
                media_id,
                stage="indexing",
                progress=progress,
                message=f"Indexing {done}/{total} passages…",
            )

    def _fail(self, media_id: str, message: str) -> None:
        try:
            self.db.set_status(
                media_id,
                status="error",
                stage="error",
                message=message,
                error=message,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not persist failure for %s", media_id)

    @staticmethod
    def _friendly_error(exc: BaseException) -> str:
        if isinstance(exc, (MediaError, ASRError)):
            return str(exc)[:1000]
        text = str(exc).strip() or exc.__class__.__name__
        return text[:1000]


class IngestWorker:
    def __init__(self, pipeline: IngestPipeline):
        self.pipeline = pipeline
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="timbre-ingest", daemon=True)
        self._thread.start()

    def submit(self, media_id: str) -> None:
        with self._lock:
            if media_id in self._pending:
                return
            self._pending.add(media_id)
        self._queue.put(media_id)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                media_id = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if media_id is None:
                self._queue.task_done()
                break
            try:
                self.pipeline.process(media_id)
            except Exception:  # noqa: BLE001
                logger.exception("Unhandled ingestion error for %s", media_id)
            finally:
                with self._lock:
                    self._pending.discard(media_id)
                self._queue.task_done()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=5)
