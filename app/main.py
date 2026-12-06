from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import STATIC_DIR, Settings, get_settings
from .generation import GenerationError
from .media import MediaError, media_mime, read_waveform
from .retrieval import RetrievalError
from .schemas import ChatRequest, ChatResponse
from .services import Services
from .utils import abs_path, format_timestamp, rel_path, safe_filename

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".ts", ".flv"}
AUDIO_EXTS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac",
    ".wma", ".amr", ".aiff", ".aif", ".mka",
}
MIME_TO_EXT = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/webm": ".webm",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.ensure_dirs()
    services = Services(settings)
    services.startup()
    app.state.services = services
    try:
        yield
    finally:
        services.shutdown()


app = FastAPI(
    title="Timbre",
    description="Ask your video and audio recordings anything.",
    version=__version__,
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def revalidate_frontend(request: Request, call_next):
    """Keep the local SPA from serving stale JS/CSS after an update."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def services(request: Request) -> Services:
    return request.app.state.services


def media_payload(media: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": media["id"],
        "filename": media["filename"],
        "media_type": media.get("media_type") or "audio",
        "status": media.get("status"),
        "stage": media.get("stage"),
        "progress": round(float(media.get("progress") or 0.0), 1),
        "message": media.get("message") or "",
        "error": media.get("error"),
        "duration": media.get("duration"),
        "size_bytes": media.get("size_bytes"),
        "mime_type": media.get("mime_type"),
        "language": media.get("language"),
        "language_probability": media.get("language_probability"),
        "asr_model": media.get("asr_model"),
        "chunk_count": media.get("chunk_count") or 0,
        "created_at": media.get("created_at"),
        "updated_at": media.get("updated_at"),
        "has_playback": bool(media.get("playback_path")),
        "playback_url": f"/api/media/{media['id']}/file",
        "waveform_url": f"/api/media/{media['id']}/waveform",
        "poster_url": f"/api/media/{media['id']}/poster",
    }


def require_media(services_: Services, media_id: str) -> dict[str, Any]:
    media = services_.db.get_media(media_id)
    if not media:
        raise HTTPException(status_code=404, detail="Recording not found.")
    return media


def require_ready(services_: Services, media_id: str) -> dict[str, Any]:
    media = require_media(services_, media_id)
    if media.get("status") == "error":
        raise HTTPException(
            status_code=409,
            detail=media.get("error") or "This recording could not be processed.",
        )
    if media.get("status") != "ready":
        raise HTTPException(status_code=409, detail="This recording is still processing.")
    return media


# ---------------------------------------------------------------------------
# Media library
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health(services_: Services = Depends(services)) -> dict[str, Any]:
    payload = services_.health()
    payload["version"] = __version__
    return payload


@app.get("/api/config")
def app_config(services_: Services = Depends(services)) -> dict[str, Any]:
    settings = services_.settings
    return {
        "max_upload_mb": settings.max_upload_mb,
        "video_extensions": sorted(VIDEO_EXTS),
        "audio_extensions": sorted(AUDIO_EXTS),
        "embedding_model": services_.embedder.model,
        "rerank_model": settings.cohere_rerank_model,
        "gemini_model": settings.gemini_model,
        "asr_ready": services_.asr_ready(),
    }


@app.get("/api/media")
def list_media(services_: Services = Depends(services)) -> dict[str, Any]:
    return {"items": [media_payload(item) for item in services_.db.list_media()]}


@app.post("/api/media", status_code=201)
async def upload_media(
    file: UploadFile = File(...),
    services_: Services = Depends(services),
) -> dict[str, Any]:
    settings = services_.settings
    original_name = safe_filename(file.filename or "recording")
    suffix = Path(original_name).suffix.lower()
    if suffix not in VIDEO_EXTS | AUDIO_EXTS:
        mapped = MIME_TO_EXT.get((file.content_type or "").lower())
        if mapped:
            suffix = mapped
        else:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Upload a common video or audio file.",
            )

    media_id = uuid.uuid4().hex
    media_dir = settings.media_root / media_id
    media_dir.mkdir(parents=True, exist_ok=False)
    destination = media_dir / f"original{suffix}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    total = 0

    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is larger than the {settings.max_upload_mb} MB limit.",
                    )
                output.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        free = shutil.disk_usage(settings.media_root).free
        if free < total * 2:
            raise HTTPException(
                status_code=507,
                detail="Not enough disk space to process this file.",
            )

        mime = file.content_type or media_mime(destination)
        media_type = "video" if suffix in VIDEO_EXTS or mime.startswith("video/") else "audio"
        media = services_.db.create_media(
            media_id=media_id,
            filename=original_name,
            size_bytes=total,
            original_path=rel_path(destination),
            mime_type=mime,
            media_type=media_type,
        )
        services_.worker.submit(media_id)
        logger.info("Uploaded %s (%s, %.1f MB)", original_name, media_id, total / 1024 / 1024)
        return media_payload(media)
    except HTTPException:
        shutil.rmtree(media_dir, ignore_errors=True)
        raise
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(media_dir, ignore_errors=True)
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc


@app.get("/api/media/{media_id}")
def get_media(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    media = require_media(services_, media_id)
    payload = media_payload(media)
    payload["segments"] = services_.db.get_segments(media_id)
    return payload


@app.get("/api/media/{media_id}/file")
def stream_file(media_id: str, services_: Services = Depends(services)) -> FileResponse:
    media = require_media(services_, media_id)
    path = abs_path(media.get("playback_path") or media.get("original_path"))
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Media file not found.")
    filename = safe_filename(media["filename"])
    ascii_name = filename.encode("ascii", "ignore").decode() or "recording"
    disposition = (
        f"inline; filename=\"{ascii_name}\"; "
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )
    return FileResponse(
        path,
        media_type=media.get("mime_type") or media_mime(path),
        headers={
            "Content-Disposition": disposition,
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.get("/api/media/{media_id}/waveform")
def waveform(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    media = require_media(services_, media_id)
    path = abs_path(media.get("waveform_path"))
    return {
        "peaks": read_waveform(path) if path else [],
        "duration": media.get("duration"),
    }


@app.get("/api/media/{media_id}/poster")
def poster(media_id: str, services_: Services = Depends(services)) -> FileResponse:
    require_media(services_, media_id)
    path = services_.settings.media_root / media_id / "poster.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Poster not available.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.delete("/api/media/{media_id}")
def delete_media(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    media = require_media(services_, media_id)
    if media.get("status") in {"queued", "processing"}:
        raise HTTPException(
            status_code=409,
            detail="Wait for processing to finish before deleting this recording.",
        )
    services_.vectors.delete_media(media_id)
    services_.bm25.invalidate(media_id)
    services_.db.delete_media(media_id)
    shutil.rmtree(services_.settings.media_root / media_id, ignore_errors=True)
    return {"ok": True}


@app.post("/api/media/{media_id}/retry")
def retry_media(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    media = require_media(services_, media_id)
    if media.get("status") != "error":
        raise HTTPException(status_code=409, detail="Only failed recordings can be retried.")
    services_.db.reset_for_retry(media_id)
    services_.vectors.delete_media(media_id)
    services_.bm25.invalidate(media_id)
    services_.worker.submit(media_id)
    return media_payload(require_media(services_, media_id))


@app.get("/api/media/{media_id}/messages")
def list_messages(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    require_media(services_, media_id)
    return {"items": services_.db.get_messages(media_id)}


@app.delete("/api/media/{media_id}/messages")
def clear_messages(media_id: str, services_: Services = Depends(services)) -> dict[str, Any]:
    require_media(services_, media_id)
    services_.db.clear_messages(media_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Chat / retrieval
# ---------------------------------------------------------------------------


def _canned_no_answer(question: str) -> str:
    if re.search(r"[\u0600-\u06ff]", question):
        return (
            "مفيش حاجة في التسجيل ده بتجاوب على السؤال ده. "
            "جرّب تسأل عن موضوع أو كلمة تانية اتقالت في الفيديو."
        )
    return (
        "I couldn't find anything in this recording that answers that. "
        "Try asking about a different topic, name, or phrase that was discussed."
    )


def _chat_prepare(
    services_: Services,
    payload: ChatRequest,
) -> tuple[dict[str, Any], Any]:
    media = require_ready(services_, payload.media_id)
    media["segments"] = services_.db.get_segments(payload.media_id)
    try:
        outcome = services_.retriever.retrieve(payload.media_id, payload.question)
    except RetrievalError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=502,
            detail=f"Search failed: {exc}",
        ) from exc
    return media, outcome


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, services_: Services = Depends(services)) -> ChatResponse:
    media, outcome = _chat_prepare(services_, payload)
    sources = outcome.sources
    top = outcome.top
    timings = dict(outcome.timings)

    if not sources:
        answer = _canned_no_answer(payload.question)
        timings["generation_ms"] = 0.0
    else:
        import time

        started = time.perf_counter()
        try:
            answer = services_.generator.answer(payload.question, sources, media)
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        timings["generation_ms"] = round((time.perf_counter() - started) * 1000, 1)

    services_.db.add_message(payload.media_id, "user", payload.question)
    message_id = services_.db.add_message(
        payload.media_id,
        "assistant",
        answer,
        sources=sources,
        top_start=float(top["start"]) if top else None,
        top_end=float(top["end"]) if top else None,
    )
    return ChatResponse(
        message_id=message_id,
        answer=answer,
        sources=sources,
        top=top,
        timings=timings,
        rerank_used=outcome.rerank_used,
    )


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest, services_: Services = Depends(services)) -> StreamingResponse:
    media, outcome = _chat_prepare(services_, payload)
    sources = outcome.sources
    top = outcome.top
    timings = dict(outcome.timings)

    def generate() -> Iterator[str]:
        import time

        services_.db.add_message(payload.media_id, "user", payload.question)
        yield _sse(
            "meta",
            {
                "sources": sources,
                "top": top,
                "timings": timings,
                "rerank_used": outcome.rerank_used,
                "warnings": outcome.warnings,
            },
        )

        parts: list[str] = []
        error_message: str | None = None
        message_id: int | None = None
        generation_started = time.perf_counter()

        try:
            if not sources:
                text = _canned_no_answer(payload.question)
                parts.append(text)
                yield _sse("token", {"text": text})
            else:
                try:
                    for token in services_.generator.stream(payload.question, sources, media):
                        parts.append(token)
                        yield _sse("token", {"text": token})
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Generation failed")
                    error_message = str(exc)[:400]
                    if not parts:
                        fallback = (
                            f"I found the relevant passage at {format_timestamp(top['start'])}"
                            " but couldn't generate an answer right now. Please try again."
                        )
                        parts.append(fallback)
                        yield _sse("token", {"text": fallback})
                    yield _sse("error", {"message": error_message})
        finally:
            # Save even when the browser closes the stream mid-answer.
            timings["generation_ms"] = round(
                (time.perf_counter() - generation_started) * 1000, 1
            )
            answer = "".join(parts).strip()
            try:
                if answer:
                    message_id = services_.db.add_message(
                        payload.media_id,
                        "assistant",
                        answer,
                        sources=sources,
                        top_start=float(top["start"]) if top else None,
                        top_end=float(top["end"]) if top else None,
                    )
            except Exception:  # noqa: BLE001
                logger.exception("Could not save assistant message")

        yield _sse(
            "done",
            {
                "message_id": message_id,
                "answer": "".join(parts).strip(),
                "timings": timings,
                "error": error_message,
            },
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Frontend
# ---------------------------------------------------------------------------


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")
