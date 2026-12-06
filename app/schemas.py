from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    media_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=4000)


class ChatSource(BaseModel):
    rank: int
    chunk_id: str
    start: float
    end: float
    text: str
    hybrid_score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


class ChatResponse(BaseModel):
    message_id: int | None = None
    answer: str
    sources: list[dict[str, Any]]
    top: dict[str, Any] | None = None
    timings: dict[str, float]
    rerank_used: bool
