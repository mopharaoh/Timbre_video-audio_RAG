from __future__ import annotations

from app.bm25 import BM25Index, tokenize
from app.chunking import build_chunks, normalize_text, split_long_text
from app.config import Settings


def settings(**overrides) -> Settings:
    values = {
        "chunk_max_chars": 2048,
        "chunk_split_chars": 1024,
        "chunk_overlap_chars": 256,
        "chunk_min_chars": 10,
        "chunk_pause_cut_sec": 0.55,
        "chunk_max_seconds": 120.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_normalize_text_collapses_whitespace_and_marks() -> None:
    assert normalize_text("  hello\u200f   world \n\n") == "hello world"


def test_grouping_cuts_at_real_vad_pause() -> None:
    segments = [
        {"start": 0.0, "end": 1.0, "text": "a" * 20},
        {"start": 3.0, "end": 4.0, "text": "b" * 20},
    ]
    regions = [{"start": 0.0, "end": 1.1}, {"start": 3.0, "end": 4.0}]

    chunks = build_chunks(segments, regions, settings())

    assert len(chunks) == 2
    assert chunks[0].text == "a" * 20
    assert chunks[1].text == "b" * 20
    assert chunks[0].start == 0.0
    assert chunks[1].end == 4.0


def test_grouping_keeps_segments_when_vad_hears_speech_across_gap() -> None:
    segments = [
        {"start": 0.0, "end": 1.0, "text": "a" * 20},
        {"start": 3.0, "end": 4.0, "text": "b" * 20},
    ]
    regions = [{"start": 1.4, "end": 2.6}]

    chunks = build_chunks(segments, regions, settings())

    assert len(chunks) == 1
    assert chunks[0].start == 0.0
    assert chunks[0].end == 4.0
    assert "a" * 20 in chunks[0].text and "b" * 20 in chunks[0].text


def test_long_chunk_is_split_into_1024_with_overlap() -> None:
    text = " ".join(f"w{index:04d}" for index in range(500))
    segments = [{"start": 0.0, "end": 100.0, "text": text}]

    chunks = build_chunks(segments, [], settings())

    assert len(chunks) >= 3
    assert all(len(chunk.text) <= 1024 for chunk in chunks)
    assert all(0.0 <= chunk.start <= chunk.end <= 100.0 for chunk in chunks)
    assert all(
        chunks[index].start <= chunks[index + 1].start
        for index in range(len(chunks) - 1)
    )

    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words & second_words, "expected the required 256-character overlap"


def test_split_long_text_short_text_is_unchanged() -> None:
    pieces = split_long_text("short text", 1.0, 2.0, limit=1024, overlap=256)
    assert len(pieces) == 1
    assert pieces[0].text == "short text"
    assert pieces[0].start == 1.0
    assert pieces[0].end == 2.0


def test_chunk_at_the_limit_is_kept_whole() -> None:
    text = "a" * 2048
    chunks = build_chunks([{"start": 0.0, "end": 10.0, "text": text}], [], settings())
    assert len(chunks) == 1
    assert len(chunks[0].text) == 2048


def test_split_long_text_without_spaces_keeps_the_tail() -> None:
    text = "".join(f"{index:04d}" for index in range(750))  # 3,000 chars, no spaces
    pieces = split_long_text(text, 0.0, 30.0, limit=1024, overlap=256)

    assert [piece.text for piece in pieces] == [
        text[:1024],
        text[768:1792],
        text[1536:2560],
        text[2304:],
    ]
    assert pieces[-1].end == 30.0


def test_tokenize_normalizes_arabic_and_removes_stopwords() -> None:
    tokens = tokenize("أنا في الميزانية، الخطة الجديدة")
    assert "في" not in tokens
    assert "انا" not in tokens
    assert "الميزانيه" in tokens
    assert "الخطه" in tokens


def test_bm25_ranks_matching_chunk_first() -> None:
    chunks = [
        {"id": "a", "text": "The quarterly budget review is on Thursday."},
        {"id": "b", "text": "The marketing plan covers social media."},
        {"id": "c", "text": "We talked about the new office."},
    ]
    index = BM25Index(chunks)

    results = index.search("budget review", 3)

    assert results
    assert results[0]["id"] == "a"
    assert results[0]["bm25_score"] > 0
