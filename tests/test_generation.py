from app.generation import (
    build_user_prompt,
    normalize_citations,
    question_language,
    sanitize_stream,
)

SOURCES = [
    {"start": 0.0, "end": 33.8, "text": "The budget is $20,000."},
    {"start": 34.77, "end": 61.6, "text": "Meet again on Sunday at 10."},
]


def test_source_refs_become_real_timestamps() -> None:
    answer = "The budget is $20,000 [1]. Meet on Sunday [2]."
    assert normalize_citations(answer, SOURCES) == (
        "The budget is $20,000 [00:00]. Meet on Sunday [00:34]."
    )


def test_invalid_timestamp_is_clamped_to_a_real_source() -> None:
    assert normalize_citations("Meet on Sunday [01:35].", SOURCES) == (
        "Meet on Sunday [00:34]."
    )


def test_timestamp_inside_a_source_is_kept() -> None:
    assert normalize_citations("The plan is approved [00:47].", SOURCES) == (
        "The plan is approved [00:47]."
    )


def test_stream_holds_a_citation_split_across_tokens() -> None:
    chunks = ["Meet on Sunday [0", "1:35", "]."]
    assert "".join(sanitize_stream(chunks, SOURCES)) == "Meet on Sunday [00:34]."


def test_stream_passes_plain_brackets_through() -> None:
    chunks = ["A [note] ", "and [2]."]
    assert "".join(sanitize_stream(chunks, SOURCES)) == "A [note] and [00:34]."


def test_question_language_follows_the_script() -> None:
    assert question_language("مين هيتولى تصوير الفيديو؟") == "Arabic"
    assert question_language("Who handles video production?") == "English"
    assert question_language("مين handles video production?") == "English"


def test_prompt_asks_for_the_question_language_and_excerpt_numbers() -> None:
    prompt = build_user_prompt("Who handles video production?", SOURCES, {"duration": 62.0})
    assert "Write the answer in English" in prompt
    assert "timestamp printed beside the transcript line" in prompt
    assert "[1] 00:00" in prompt


def test_prompt_includes_segment_timestamps() -> None:
    media = {
        "duration": 62.0,
        "segments": [
            {"start": 16.2, "end": 24.8, "text": "Ahmed will handle the video production."},
        ],
    }
    prompt = build_user_prompt("Who handles video production?", SOURCES, media)
    assert "00:16 Ahmed will handle the video production." in prompt
