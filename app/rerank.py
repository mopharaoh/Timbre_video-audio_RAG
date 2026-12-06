from __future__ import annotations

import logging
from typing import Any

import cohere

from .config import Settings

logger = logging.getLogger(__name__)


class CohereReranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: cohere.ClientV2 | None = None
        if settings.cohere_api_key:
            self.client = cohere.ClientV2(api_key=settings.cohere_api_key, max_retries=2)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_n: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return (ranked candidates, rerank_was_used)."""
        if not candidates:
            return [], False

        if self.client is not None:
            documents = [str(candidate.get("text", ""))[:4000] for candidate in candidates]
            for attempt in range(2):
                try:
                    response = self.client.rerank(
                        model=self.settings.cohere_rerank_model,
                        query=query,
                        documents=documents,
                        top_n=min(top_n, len(documents)),
                        max_tokens_per_doc=1024,
                    )
                    ranked: list[dict[str, Any]] = []
                    for item in response.results:
                        candidate = dict(candidates[item.index])
                        candidate["rerank_score"] = float(item.relevance_score)
                        ranked.append(candidate)
                    if ranked:
                        return ranked, True
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Cohere rerank failed (attempt %s): %s", attempt + 1, exc)
                    if attempt == 0:
                        import time

                        time.sleep(1.0)

        logger.warning("Falling back to hybrid-score ordering for reranking")
        fallback = sorted(
            candidates,
            key=lambda item: float(item.get("hybrid_score", 0.0)),
            reverse=True,
        )
        for candidate in fallback:
            candidate["rerank_score"] = None
        return fallback[:top_n], False
