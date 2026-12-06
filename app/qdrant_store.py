from __future__ import annotations

import logging
import threading
import uuid
from typing import Any

from qdrant_client import QdrantClient, models

from .config import Settings

logger = logging.getLogger(__name__)
POINT_NAMESPACE = uuid.UUID("6f1d7f9a-3f2e-4c2a-9e1e-3a9b6c5d7e11")


class VectorStore:
    """Thin, thread-safe wrapper around Qdrant (embedded or server)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.collection = settings.qdrant_collection
        self._lock = threading.RLock()
        self._is_local = not bool(settings.qdrant_url)
        if self._is_local:
            settings.qdrant_dir.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(settings.qdrant_dir))
        else:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
            )

    def ensure_collection(self, size: int) -> None:
        with self._lock:
            if not self.client.collection_exists(self.collection):
                vectors_config = models.VectorParams(
                    size=size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                )
                try:
                    self.client.create_collection(
                        collection_name=self.collection,
                        vectors_config=vectors_config,
                    )
                except Exception:
                    # Some embedded Qdrant versions reject on_disk for local
                    # storage; persistence is still on disk in that mode.
                    self.client.create_collection(
                        collection_name=self.collection,
                        vectors_config=models.VectorParams(
                            size=size,
                            distance=models.Distance.COSINE,
                        ),
                    )
                logger.info("Created Qdrant collection %s (%s dims)", self.collection, size)
            else:
                info = self.client.get_collection(self.collection)
                current = info.config.params.vectors.size  # type: ignore[union-attr]
                if int(current) != int(size):
                    raise RuntimeError(
                        f"Qdrant collection '{self.collection}' uses {current} dimensions "
                        f"but the embedding model produces {size}. Change "
                        "COHERE_EMBED_DIM or delete data/qdrant and re-ingest."
                    )
            if not self._is_local:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection,
                        field_name="media_id",
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass

    def upsert_chunks(
        self,
        media_id: str,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(uuid.uuid5(POINT_NAMESPACE, chunk["id"]))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "chunk_id": chunk["id"],
                        "media_id": media_id,
                        "idx": int(chunk["idx"]),
                        "start": float(chunk["start"]),
                        "end": float(chunk["end"]),
                        "text": chunk["text"],
                    },
                )
            )
        with self._lock:
            for start in range(0, len(points), 64):
                self.client.upsert(
                    collection_name=self.collection,
                    points=points[start : start + 64],
                    wait=True,
                )

    def search(
        self,
        media_id: str,
        vector: list[float],
        limit: int,
    ) -> list[dict[str, Any]]:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="media_id",
                    match=models.MatchValue(value=media_id),
                )
            ]
        )
        with self._lock:
            response = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        results = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["dense_score"] = float(point.score)
            results.append(payload)
        return results

    def delete_media(self, media_id: str) -> None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="media_id",
                    match=models.MatchValue(value=media_id),
                )
            ]
        )
        with self._lock:
            try:
                self.client.delete(
                    collection_name=self.collection,
                    points_selector=models.FilterSelector(filter=query_filter),
                    wait=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not delete Qdrant points for %s: %s", media_id, exc)

    def count(self, media_id: str) -> int:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="media_id",
                    match=models.MatchValue(value=media_id),
                )
            ]
        )
        with self._lock:
            result = self.client.count(
                collection_name=self.collection,
                count_filter=query_filter,
                exact=True,
            )
        return int(result.count)

    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
            except Exception:
                pass
