from __future__ import annotations

import logging
import time
from typing import Any

import cohere

from .config import Settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    pass


class CohereEmbedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client: cohere.ClientV2 | None = None
        if settings.cohere_api_key:
            self.client = cohere.ClientV2(api_key=settings.cohere_api_key, max_retries=2)
        self.model = settings.cohere_embed_model
        self._switched_to_fallback = False

    def _require_client(self) -> cohere.ClientV2:
        if self.client is None:
            raise EmbeddingError("COHERE_API_KEY is missing from .env")
        return self.client

    @property
    def dimension(self) -> int:
        return self.settings.cohere_embed_dim

    def _model_missing(self, exc: BaseException) -> bool:
        message = str(exc).lower()
        status = getattr(exc, "status_code", None)
        return status == 404 or (
            "model" in message
            and any(
                phrase in message
                for phrase in ("not found", "not available", "invalid", "unsupported")
            )
        )

    def _call(self, batch: list[str], input_type: str) -> list[list[float]]:
        client = self._require_client()
        last_error: BaseException | None = None
        for attempt in range(4):
            try:
                response = client.embed(
                    model=self.model,
                    input_type=input_type,
                    texts=batch,
                    embedding_types=["float"],
                    output_dimension=self.dimension,
                    truncate="END",
                )
                vectors = response.embeddings.float
                if vectors is None:
                    raise EmbeddingError("Cohere returned no float embeddings")
                if len(vectors) != len(batch):
                    raise EmbeddingError("Cohere returned a different number of embeddings")
                for vector in vectors:
                    if len(vector) != self.dimension:
                        raise EmbeddingError(
                            f"Cohere returned {len(vector)} dimensions, expected {self.dimension}"
                        )
                return [list(vector) for vector in vectors]
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if (
                    not self._switched_to_fallback
                    and self.model == self.settings.cohere_embed_model
                    and self._model_missing(exc)
                ):
                    logger.warning(
                        "Embedding model %s unavailable (%s); switching to %s",
                        self.model,
                        exc,
                        self.settings.cohere_embed_fallback,
                    )
                    self.model = self.settings.cohere_embed_fallback
                    self._switched_to_fallback = True
                    continue
                if attempt == 3:
                    break
                delay = 1.5 * (2**attempt)
                logger.warning("Cohere embed failed (attempt %s): %s", attempt + 1, exc)
                time.sleep(delay)
        raise EmbeddingError(f"Cohere embeddings failed: {last_error}") from last_error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = max(1, self.settings.cohere_embed_batch_size)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._call(batch, "search_document"))
            if start + batch_size < len(texts):
                time.sleep(0.15)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self._call([text], "search_query")
        return vectors[0]

    def info(self) -> dict[str, Any]:
        return {"model": self.model, "dimension": self.dimension}
