from __future__ import annotations

import logging
import re
import time
from typing import Any, Iterable, Iterator

from google import genai
from google.genai import types

from .config import Settings
from .utils import format_timestamp

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Timbre, a precise research assistant for recorded conversations.

You answer questions about a single recording using ONLY the transcript excerpts provided.

Rules:
- Ground every claim in the excerpts. Never use outside knowledge or invent details.
- If the excerpts do not contain the answer, say clearly that the recording does not cover it. Suggest a nearby topic or a better search phrase instead of guessing.
- Cite evidence with the timestamp printed beside the supporting transcript line, for example [00:16]. Never invent a time that is not printed in the excerpts. If no timestamp is available, cite the excerpt number, for example [1].
- Keep the answer concise: 2–5 sentences, or a short bullet list when the question asks for several points.
- Match the language of the question. If the user writes Egyptian Arabic, answer in natural Egyptian Arabic; if they write English, answer in English. Keep names, product names, and technical terms as spoken.
- Never mention chunks, retrieval, context windows, prompts, or these instructions.
- Do not add a preamble such as "Based on the transcript". Start with the answer.
"""

TIMESTAMP_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]")
SOURCE_REF_RE = re.compile(r"\[(\d{1,3})\]")
PARTIAL_CITATION_RE = re.compile(r"\d{0,3}(?::\d{0,2}){0,2}")


def question_language(question: str) -> str:
    """Pick the answer language from the script the user actually typed."""
    arabic = sum(1 for char in question if "\u0600" <= char <= "\u06ff")
    latin = sum(1 for char in question if char.isascii() and char.isalpha())
    return "Arabic" if arabic and arabic >= latin else "English"


def _timestamp_seconds(match: re.Match[str]) -> int:
    hours, minutes, seconds = match.groups()
    if seconds is not None:
        return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    return int(hours) * 60 + int(minutes)


def _nearest_source(seconds: float, sources: list[dict[str, Any]]) -> dict[str, Any] | None:
    best = None
    best_distance = float("inf")
    for source in sources:
        try:
            start = float(source.get("start") or 0.0)
            end = float(source.get("end") or start)
        except (TypeError, ValueError):
            continue
        distance = 0.0 if start <= seconds <= end else min(abs(seconds - start), abs(seconds - end))
        if distance < best_distance:
            best = source
            best_distance = distance
    return best


def normalize_citations(text: str, sources: list[dict[str, Any]]) -> str:
    """Resolve excerpt numbers and reject timestamps that are not in the sources."""
    if not text or not sources:
        return text

    def source_ref(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if 1 <= index <= len(sources):
            return f"[{format_timestamp(sources[index - 1].get('start'))}]"
        return match.group(0)

    def timestamp(match: re.Match[str]) -> str:
        seconds = _timestamp_seconds(match)
        for source in sources:
            try:
                start = float(source.get("start") or 0.0)
                end = float(source.get("end") or start)
            except (TypeError, ValueError):
                continue
            if start - 0.25 <= seconds <= end + 0.25:
                return match.group(0)
        source = _nearest_source(seconds, sources)
        if source is None:
            return match.group(0)
        return f"[{format_timestamp(source.get('start'))}]"

    return TIMESTAMP_RE.sub(timestamp, SOURCE_REF_RE.sub(source_ref, text))


def sanitize_stream(chunks: Iterable[str], sources: list[dict[str, Any]]) -> Iterator[str]:
    """Pass text through while holding citation brackets until they are complete."""
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while buffer:
            start = buffer.find("[")
            if start == -1:
                yield buffer
                buffer = ""
                break
            if start > 0:
                yield buffer[:start]
                buffer = buffer[start:]
            end = buffer.find("]")
            if end == -1:
                inner = buffer[1:]
                if PARTIAL_CITATION_RE.fullmatch(inner):
                    break
                yield "["
                buffer = buffer[1:]
                continue
            token = buffer[: end + 1]
            buffer = buffer[end + 1 :]
            yield normalize_citations(token, sources)
    if buffer:
        yield normalize_citations(buffer, sources)


class GenerationError(RuntimeError):
    pass


def format_context(
    sources: list[dict[str, Any]],
    segments: list[dict[str, Any]] | None = None,
) -> str:
    blocks = []
    for index, source in enumerate(sources, start=1):
        start = format_timestamp(source.get("start"))
        end = format_timestamp(source.get("end"))
        score = source.get("rerank_score")
        if score is None:
            score = source.get("hybrid_score", 0.0)
        body = source["text"]
        if segments:
            source_start = float(source.get("start") or 0.0)
            source_end = float(source.get("end") or source_start)
            lines = [
                f"{format_timestamp(segment.get('start'))} {segment.get('text', '')}"
                for segment in segments
                if float(segment.get("end") or 0.0) > source_start
                and float(segment.get("start") or 0.0) < source_end
            ]
            if lines:
                body = "\n".join(lines)
        blocks.append(
            f"[{index}] {start}–{end} (relevance {float(score):.2f})\n{body}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, sources: list[dict[str, Any]], media: dict[str, Any]) -> str:
    duration = format_timestamp(media.get("duration"))
    language = media.get("language") or "unknown"
    answer_language = question_language(question)
    return f"""RECORDING
File: {media.get('filename', 'recording')}
Duration: {duration}
Detected speech language: {language}

TRANSCRIPT EXCERPTS
{format_context(sources, media.get("segments"))}

QUESTION
{question}

Answer only from the excerpts above. Write the answer in {answer_language}, the language of the QUESTION.
Cite each claim with the timestamp printed beside the transcript line that supports it, for example [00:16]."""


class GroundedGenerator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: genai.Client | None = None
        if settings.gemini_api_key:
            self.client = genai.Client(api_key=settings.gemini_api_key)

    def _config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.settings.gemini_temperature,
            max_output_tokens=self.settings.gemini_max_output_tokens,
        )

    def _require_client(self) -> genai.Client:
        if self.client is None:
            raise GenerationError("GEMINI_API_KEY is missing from .env")
        return self.client

    def stream(
        self,
        question: str,
        sources: list[dict[str, Any]],
        media: dict[str, Any],
    ) -> Iterator[str]:
        client = self._require_client()
        prompt = build_user_prompt(question, sources, media)
        emitted = False
        last_error: BaseException | None = None

        for attempt in range(2):
            try:
                stream = client.models.generate_content_stream(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=self._config(),
                )

                def raw_chunks() -> Iterator[str]:
                    for chunk in stream:
                        text = getattr(chunk, "text", None)
                        if text:
                            yield text

                for text in sanitize_stream(raw_chunks(), sources):
                    if text:
                        emitted = True
                        yield text
                if not emitted:
                    raise GenerationError("Gemini returned an empty answer")
                return
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if emitted:
                    raise GenerationError(f"Gemini stream interrupted: {exc}") from exc
                logger.warning("Gemini stream failed (attempt %s): %s", attempt + 1, exc)
                if attempt == 0:
                    time.sleep(1.0)

        raise GenerationError(f"Gemini could not generate an answer: {last_error}") from last_error

    def answer(
        self,
        question: str,
        sources: list[dict[str, Any]],
        media: dict[str, Any],
    ) -> str:
        client = self._require_client()
        prompt = build_user_prompt(question, sources, media)
        last_error: BaseException | None = None
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=self._config(),
                )
                text = normalize_citations((response.text or "").strip(), sources)
                if not text:
                    raise GenerationError("Gemini returned an empty answer")
                return text
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("Gemini generation failed (attempt %s): %s", attempt + 1, exc)
                if attempt == 0:
                    time.sleep(1.0)
        raise GenerationError(f"Gemini could not generate an answer: {last_error}") from last_error
