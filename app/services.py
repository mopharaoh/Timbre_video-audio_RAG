from __future__ import annotations

import logging
from pathlib import Path

from .asr import WhisperEngine
from .bm25 import BM25Store
from .config import Settings
from .db import Database
from .embeddings import CohereEmbedder
from .generation import GroundedGenerator
from .pipeline import IngestPipeline, IngestWorker
from .qdrant_store import VectorStore
from .rerank import CohereReranker
from .retrieval import Retriever

logger = logging.getLogger(__name__)


class Services:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.database_path)
        self.embedder = CohereEmbedder(settings)
        self.reranker = CohereReranker(settings)
        self.vectors = VectorStore(settings)
        self.bm25 = BM25Store()
        self.engine = WhisperEngine(settings)
        self.generator = GroundedGenerator(settings)
        self.retriever = Retriever(
            settings,
            self.db,
            self.embedder,
            self.reranker,
            self.vectors,
            self.bm25,
        )
        self.pipeline = IngestPipeline(
            settings,
            self.db,
            self.embedder,
            self.vectors,
            self.bm25,
            self.engine,
        )
        self.worker = IngestWorker(self.pipeline)

    def startup(self) -> None:
        self.settings.ensure_dirs()
        self.db.init()
        self.vectors.ensure_collection(self.settings.cohere_embed_dim)
        queued = self.db.recover_interrupted()
        self.worker.start()
        for media_id in queued:
            self.worker.submit(media_id)
        logger.info("Timbre started with %s queued job(s)", len(queued))

    def shutdown(self) -> None:
        self.worker.stop()
        self.vectors.close()

    def asr_ready(self) -> bool:
        primary = self.settings.asr_model_path
        fallback = self.settings.asr_fallback_path
        return bool(
            (primary and (primary / "model.bin").exists())
            or (fallback and (fallback / "model.bin").exists())
        )

    def health(self) -> dict:
        return {
            "status": "ok",
            "cohere": bool(self.settings.cohere_api_key),
            "gemini": bool(self.settings.gemini_api_key),
            "qdrant": True,
            "asr_ready": self.asr_ready(),
            "asr_model": self.engine.label or self.engine.configured_label,
            "embedding_model": self.embedder.model,
            "gemini_model": self.settings.gemini_model,
        }

    @staticmethod
    def model_file(path: Path | None) -> bool:
        return bool(path and (path / "model.bin").exists())
