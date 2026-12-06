from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from .bm25 import BM25Store
from .config import Settings
from .db import Database
from .embeddings import CohereEmbedder
from .qdrant_store import VectorStore
from .rerank import CohereReranker

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    pass


@dataclass
class RetrievalOutcome:
    question: str
    candidates: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    rerank_used: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def top(self) -> dict[str, Any] | None:
        return self.sources[0] if self.sources else None


class Retriever:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: CohereEmbedder,
        reranker: CohereReranker,
        vectors: VectorStore,
        bm25: BM25Store,
    ):
        self.settings = settings
        self.db = db
        self.embedder = embedder
        self.reranker = reranker
        self.vectors = vectors
        self.bm25 = bm25

    def retrieve(
        self,
        media_id: str,
        question: str,
        *,
        top_n: int | None = None,
    ) -> RetrievalOutcome:
        question = question.strip()
        if not question:
            raise RetrievalError("Ask a question first.")

        chunks = self.db.get_chunks(media_id)
        if not chunks:
            raise RetrievalError("This recording has no indexed transcript yet.")

        outcome = RetrievalOutcome(question=question)
        bm25_results: list[dict[str, Any]] = []
        dense_results: list[dict[str, Any]] = []

        started = time.perf_counter()
        try:
            bm25_results = self.bm25.search(
                media_id, chunks, question, self.settings.bm25_k
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("BM25 search failed: %s", exc)
            outcome.warnings.append("Keyword search was unavailable")
        outcome.timings["bm25_ms"] = round((time.perf_counter() - started) * 1000, 1)

        started = time.perf_counter()
        try:
            query_vector = self.embedder.embed_query(question)
            outcome.timings["embed_ms"] = round((time.perf_counter() - started) * 1000, 1)
            started = time.perf_counter()
            dense_results = self.vectors.search(
                media_id, query_vector, self.settings.dense_k
            )
            outcome.timings["dense_ms"] = round((time.perf_counter() - started) * 1000, 1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dense search failed: %s", exc)
            outcome.warnings.append("Semantic search was unavailable")

        merged: dict[str, dict[str, Any]] = {}
        rrf_k = max(1, self.settings.rrf_k)
        for rank, item in enumerate(bm25_results, start=1):
            chunk_id = item["id"]
            entry = merged.setdefault(chunk_id, dict(item))
            entry["bm25_rank"] = rank
            entry["bm25_score"] = float(item.get("bm25_score", 0.0))
            entry["hybrid_score"] = entry.get("hybrid_score", 0.0) + 1.0 / (rrf_k + rank)

        for rank, item in enumerate(dense_results, start=1):
            chunk_id = item.get("chunk_id")
            if not chunk_id:
                continue
            entry = merged.setdefault(
                chunk_id,
                {
                    "id": chunk_id,
                    "chunk_id": chunk_id,
                    "start": float(item.get("start", 0.0)),
                    "end": float(item.get("end", 0.0)),
                    "text": item.get("text", ""),
                    "idx": int(item.get("idx", 0)),
                },
            )
            entry["dense_rank"] = rank
            entry["dense_score"] = float(item.get("dense_score", 0.0))
            entry["hybrid_score"] = entry.get("hybrid_score", 0.0) + 1.0 / (rrf_k + rank)

        candidates = sorted(
            merged.values(),
            key=lambda item: float(item.get("hybrid_score", 0.0)),
            reverse=True,
        )
        outcome.candidates = candidates
        if not candidates:
            outcome.timings["total_ms"] = round(
                sum(outcome.timings.values()), 1
            )
            return outcome

        to_rerank = candidates[: max(1, self.settings.rerank_candidates)]
        started = time.perf_counter()
        ranked, used_rerank = self.reranker.rerank(
            question,
            to_rerank,
            top_n or self.settings.rerank_top_n,
        )
        outcome.timings["rerank_ms"] = round((time.perf_counter() - started) * 1000, 1)
        outcome.rerank_used = used_rerank

        sources: list[dict[str, Any]] = []
        for rank, item in enumerate(ranked[: (top_n or self.settings.rerank_top_n)], start=1):
            sources.append(
                {
                    "rank": rank,
                    "chunk_id": item.get("chunk_id") or item.get("id"),
                    "start": float(item.get("start", 0.0)),
                    "end": float(item.get("end", 0.0)),
                    "text": item.get("text", ""),
                    "hybrid_score": round(float(item.get("hybrid_score", 0.0)), 6),
                    "dense_score": item.get("dense_score"),
                    "bm25_score": item.get("bm25_score"),
                    "rerank_score": item.get("rerank_score"),
                }
            )
        outcome.sources = sources
        outcome.timings["total_ms"] = round(sum(outcome.timings.values()), 1)
        logger.info(
            "Retrieved %s candidates for %s in %.0f ms (rerank=%s)",
            len(candidates),
            media_id,
            outcome.timings["total_ms"],
            used_rerank,
        )
        return outcome
