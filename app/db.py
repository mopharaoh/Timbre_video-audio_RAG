from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

MEDIA_FIELDS = {
    "filename",
    "media_type",
    "status",
    "stage",
    "progress",
    "message",
    "error",
    "duration",
    "size_bytes",
    "original_path",
    "playback_path",
    "mime_type",
    "language",
    "language_probability",
    "asr_model",
    "chunk_count",
    "waveform_path",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 10000")
        try:
            yield conn
        finally:
            conn.close()

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS media (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL DEFAULT 'audio',
                    status TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0,
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    duration REAL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    original_path TEXT,
                    playback_path TEXT,
                    mime_type TEXT,
                    language TEXT,
                    language_probability REAL,
                    asr_model TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    waveform_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS segments (
                    media_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    start REAL NOT NULL,
                    end REAL NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (media_id, idx),
                    FOREIGN KEY (media_id) REFERENCES media(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    media_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    start REAL NOT NULL,
                    end REAL NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    UNIQUE (media_id, idx),
                    FOREIGN KEY (media_id) REFERENCES media(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT,
                    top_start REAL,
                    top_end REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (media_id) REFERENCES media(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_media_created ON media(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_segments_media ON segments(media_id, idx);
                CREATE INDEX IF NOT EXISTS idx_chunks_media ON chunks(media_id, idx);
                CREATE INDEX IF NOT EXISTS idx_messages_media ON messages(media_id, id);
                """
            )
            conn.commit()

    # --- media -----------------------------------------------------------
    def create_media(
        self,
        *,
        media_id: str,
        filename: str,
        size_bytes: int,
        original_path: str,
        mime_type: str,
        media_type: str = "audio",
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO media
                    (id, filename, media_type, size_bytes, original_path, mime_type,
                     status, stage, progress, message, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', 0, 'Waiting to process', ?, ?)
                """,
                (
                    media_id,
                    filename,
                    media_type,
                    size_bytes,
                    original_path,
                    mime_type,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_media(media_id)

    def get_media(self, media_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
        return dict(row) if row else None

    def list_media(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def update_media(self, media_id: str, **fields: Any) -> None:
        unknown = set(fields) - MEDIA_FIELDS
        if unknown:
            raise ValueError(f"Unknown media fields: {', '.join(sorted(unknown))}")
        if not fields:
            return
        fields["updated_at"] = utc_now()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = list(fields.values()) + [media_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE media SET {assignments} WHERE id = ?", values)
            conn.commit()

    def delete_media(self, media_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM media WHERE id = ?", (media_id,))
            conn.commit()

    def set_status(
        self,
        media_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if status is not None:
            fields["status"] = status
        if stage is not None:
            fields["stage"] = stage
        if progress is not None:
            fields["progress"] = max(0.0, min(100.0, float(progress)))
        if message is not None:
            fields["message"] = message
        if error is not None:
            fields["error"] = error
        self.update_media(media_id, **fields)

    def reset_for_retry(self, media_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM segments WHERE media_id = ?", (media_id,))
            conn.execute("DELETE FROM chunks WHERE media_id = ?", (media_id,))
            conn.execute("DELETE FROM messages WHERE media_id = ?", (media_id,))
            conn.execute(
                """
                UPDATE media SET status = 'queued', stage = 'queued', progress = 0,
                    message = 'Waiting to process', error = NULL, chunk_count = 0,
                    language = NULL, language_probability = NULL, asr_model = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (utc_now(), media_id),
            )
            conn.commit()

    def recover_interrupted(self) -> list[str]:
        """Mark interrupted jobs and return the ids that should be re-queued."""
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE media SET status = 'error', stage = 'error',
                    message = 'Processing was interrupted by a restart',
                    error = 'Processing was interrupted by a restart',
                    updated_at = ?
                WHERE status = 'processing'
                """,
                (utc_now(),),
            )
            rows = conn.execute(
                "SELECT id FROM media WHERE status = 'queued' ORDER BY created_at"
            ).fetchall()
            conn.commit()
        return [row["id"] for row in rows]

    # --- segments --------------------------------------------------------
    def clear_segments(self, media_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM segments WHERE media_id = ?", (media_id,))
            conn.commit()

    def add_segments(self, media_id: str, segments: Iterable[dict[str, Any]]) -> None:
        rows = [
            (media_id, int(seg["idx"]), float(seg["start"]), float(seg["end"]), seg["text"])
            for seg in segments
        ]
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO segments (media_id, idx, start, end, text)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(media_id, idx) DO UPDATE SET
                    start = excluded.start, end = excluded.end, text = excluded.text
                """,
                rows,
            )
            conn.commit()

    def get_segments(self, media_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT idx, start, end, text FROM segments WHERE media_id = ? ORDER BY idx",
                (media_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    # --- chunks ----------------------------------------------------------
    def clear_chunks(self, media_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE media_id = ?", (media_id,))
            conn.commit()

    def add_chunks(self, media_id: str, chunks: Iterable[dict[str, Any]]) -> None:
        rows = [
            (
                chunk["id"],
                media_id,
                int(chunk["idx"]),
                float(chunk["start"]),
                float(chunk["end"]),
                chunk["text"],
                len(chunk["text"]),
            )
            for chunk in chunks
        ]
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (id, media_id, idx, start, end, text, char_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    idx = excluded.idx, start = excluded.start, end = excluded.end,
                    text = excluded.text, char_count = excluded.char_count
                """,
                rows,
            )
            conn.commit()

    def get_chunks(self, media_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, media_id, idx, start, end, text, char_count
                FROM chunks WHERE media_id = ? ORDER BY idx
                """,
                (media_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    # --- messages --------------------------------------------------------
    def add_message(
        self,
        media_id: str,
        role: str,
        content: str,
        *,
        sources: list[dict[str, Any]] | None = None,
        top_start: float | None = None,
        top_end: float | None = None,
    ) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages
                    (media_id, role, content, sources_json, top_start, top_end, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    media_id,
                    role,
                    content,
                    json.dumps(sources, ensure_ascii=False) if sources is not None else None,
                    top_start,
                    top_end,
                    utc_now(),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_messages(self, media_id: str, limit: int = 300) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE media_id = ? ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (media_id, limit),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            raw = item.pop("sources_json", None)
            item["sources"] = json.loads(raw) if raw else []
            messages.append(item)
        return messages

    def clear_messages(self, media_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM messages WHERE media_id = ?", (media_id,))
            conn.commit()
