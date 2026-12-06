from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from .config import Settings

WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    return WHITESPACE.sub(" ", (text or "").replace("\u200f", "").replace("\u200e", "")).strip()


@dataclass
class Chunk:
    start: float
    end: float
    text: str

    def to_dict(self, media_id: str, idx: int) -> dict[str, Any]:
        return {
            "id": f"{media_id}:{idx:04d}",
            "idx": idx,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
        }


def _pause_between(
    previous_end: float,
    next_start: float,
    vad_regions: Iterable[dict[str, float]],
    min_gap: float,
) -> bool:
    """True when the gap looks like a real pause, not just a segment boundary.

    A speech region whose padded middle covers the midpoint means the VAD still
    hears speech across the gap, so it is not a safe cut.
    """
    gap = next_start - previous_end
    if gap < min_gap:
        return False
    midpoint = previous_end + gap / 2.0
    for region in vad_regions:
        if float(region["start"]) < midpoint < float(region["end"]):
            return False
    return True


def _group_segments(
    segments: list[dict[str, Any]],
    vad_regions: list[dict[str, float]],
    settings: Settings,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        text = normalize_text(" ".join(str(seg["text"]) for seg in current))
        if text:
            chunks.append(
                Chunk(
                    start=float(current[0]["start"]),
                    end=float(current[-1]["end"]),
                    text=text,
                )
            )
        current = []

    for raw in segments:
        text = normalize_text(str(raw.get("text", "")))
        if not text:
            continue
        segment = {
            "start": float(raw.get("start", 0.0)),
            "end": float(raw.get("end", raw.get("start", 0.0))),
            "text": text,
        }

        if not current:
            current = [segment]
            continue

        current_text = " ".join(str(seg["text"]) for seg in current)
        candidate_length = len(current_text) + 1 + len(text)
        gap = segment["start"] - float(current[-1]["end"])
        pause = _pause_between(
            float(current[-1]["end"]),
            segment["start"],
            vad_regions,
            settings.chunk_pause_cut_sec,
        )
        duration = float(current[-1]["end"]) - float(current[0]["start"])

        if candidate_length > settings.chunk_max_chars:
            flush()
            current = [segment]
        elif pause and len(current_text) >= settings.chunk_min_chars:
            flush()
            current = [segment]
        elif duration >= settings.chunk_max_seconds and gap >= 0.25:
            flush()
            current = [segment]
        else:
            current.append(segment)

    flush()
    return chunks


def _merge_tiny_chunks(chunks: list[Chunk], settings: Settings) -> list[Chunk]:
    """Fold very short fragments into a neighbour when the result still fits."""
    if len(chunks) <= 1:
        return chunks
    result = list(chunks)
    for _ in range(3):
        merged_any = False
        index = 0
        while index < len(result):
            chunk = result[index]
            if len(chunk.text) >= settings.chunk_min_chars or len(result) == 1:
                index += 1
                continue
            candidates: list[tuple[int, int]] = []
            if index > 0:
                candidates.append((index - 1, len(result[index - 1].text) + 1 + len(chunk.text)))
            if index + 1 < len(result):
                candidates.append((index + 1, len(result[index + 1].text) + 1 + len(chunk.text)))
            candidates = [item for item in candidates if item[1] <= settings.chunk_max_chars]
            if not candidates:
                index += 1
                continue
            target, _ = min(candidates, key=lambda item: item[1])
            first, second = sorted((index, target))
            left, right = result[first], result[second]
            result[first] = Chunk(
                start=min(left.start, right.start),
                end=max(left.end, right.end),
                text=normalize_text(left.text + " " + right.text),
            )
            del result[second]
            merged_any = True
            index = max(0, first - 1)
        if not merged_any:
            break
    return result


def split_long_text(
    text: str,
    start: float,
    end: float,
    *,
    limit: int,
    overlap: int,
) -> list[Chunk]:
    """Split one oversized chunk into ~limit-character pieces with overlap.

    Timestamps are interpolated from character offsets. The splitter prefers
    word boundaries so the overlap stays readable.
    """
    text = normalize_text(text)
    if len(text) <= limit:
        return [Chunk(start=start, end=end, text=text)] if text else []

    duration = max(0.0, end - start)
    pieces: list[Chunk] = []
    position = 0
    length = len(text)

    while position < length:
        end_position = min(length, position + limit)
        if end_position < length:
            cut = text.rfind(" ", position + limit // 2, end_position)
            if cut > position:
                end_position = cut

        raw_piece = text[position:end_position]
        piece = raw_piece.strip()
        if piece:
            leading = len(raw_piece) - len(raw_piece.lstrip())
            trailing = len(raw_piece) - len(raw_piece.rstrip())
            piece_start = position + leading
            piece_end = end_position - trailing
            piece_start_time = start + duration * (piece_start / length)
            piece_end_time = start + duration * (piece_end / length)
            pieces.append(
                Chunk(
                    start=min(piece_start_time, piece_end_time),
                    end=max(piece_start_time, piece_end_time),
                    text=piece,
                )
            )

        if end_position >= length:
            break

        next_position = max(position + 1, end_position - overlap)
        scan = next_position
        while scan < length and text[scan - 1] != " ":
            scan += 1
        if scan < length:
            next_position = scan
        position = next_position

    return pieces


def build_chunks(
    segments: list[dict[str, Any]],
    vad_regions: list[dict[str, float]],
    settings: Settings,
) -> list[Chunk]:
    """VAD-aware grouping, then the required 1024/256 split for >2048 chunks."""
    grouped = _group_segments(segments, vad_regions, settings)
    grouped = _merge_tiny_chunks(grouped, settings)

    result: list[Chunk] = []
    for chunk in grouped:
        if len(chunk.text) <= settings.chunk_max_chars:
            result.append(chunk)
        else:
            result.extend(
                split_long_text(
                    chunk.text,
                    chunk.start,
                    chunk.end,
                    limit=settings.chunk_split_chars,
                    overlap=settings.chunk_overlap_chars,
                )
            )

    # Defensive final check: a hard-split path should never produce oversized
    # text, but keep the invariant explicit for callers and tests.
    final: list[Chunk] = []
    for chunk in result:
        if len(chunk.text) <= settings.chunk_max_chars:
            final.append(chunk)
        else:
            final.extend(
                split_long_text(
                    chunk.text,
                    chunk.start,
                    chunk.end,
                    limit=settings.chunk_split_chars,
                    overlap=settings.chunk_overlap_chars,
                )
            )
    return final
