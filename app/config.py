from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
STATIC_DIR = ROOT / "app" / "static"


class Settings(BaseSettings):
    """Application settings, loaded from .env and the environment.

    Only the two API keys are required. Everything else has a sensible default
    for the target 8 GB, CPU-only laptop.
    """

    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Credentials -----------------------------------------------------
    cohere_api_key: str = ""
    gemini_api_key: str = ""

    # --- Cohere ----------------------------------------------------------
    cohere_embed_model: str = "embed-v4.0"
    cohere_embed_fallback: str = "embed-multilingual-v3.0"
    cohere_embed_dim: int = 1024
    cohere_embed_batch_size: int = 64
    cohere_rerank_model: str = "rerank-v3.5"

    # --- Gemini ----------------------------------------------------------
    gemini_model: str = "gemini-2.5-flash"
    gemini_temperature: float = 0.2
    gemini_max_output_tokens: int = 1200

    # --- Speech recognition ---------------------------------------------
    # Relative paths are resolved against the project root. A value can also
    # be a Hugging Face repo id, which faster-whisper will download.
    asr_model: str = "data/models/whisper-large-v3-turbo-egyptian-ct2-int8"
    asr_fallback_model: str = "data/models/faster-whisper-small"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_cpu_threads: int = 6
    asr_beam_size: int = 5
    asr_language: str = ""  # empty = auto-detect (best for code-switching)
    asr_unload_after_job: bool = False
    asr_download_root: str = "data/models/hf"

    # --- VAD / chunking ---------------------------------------------------
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 500
    vad_speech_pad_ms: int = 200
    vad_min_speech_ms: int = 250
    chunk_max_chars: int = 2048
    chunk_split_chars: int = 1024
    chunk_overlap_chars: int = 256
    chunk_min_chars: int = 280
    chunk_pause_cut_sec: float = 0.55
    chunk_max_seconds: float = 120.0

    # --- Retrieval --------------------------------------------------------
    dense_k: int = 30
    bm25_k: int = 30
    rrf_k: int = 60
    rerank_candidates: int = 24
    rerank_top_n: int = 5

    # --- Storage ----------------------------------------------------------
    qdrant_path: str = "data/qdrant"
    qdrant_url: str = ""  # optional server, e.g. http://127.0.0.1:6333
    qdrant_api_key: str = ""
    qdrant_collection: str = "transcript_chunks"
    max_upload_mb: int = 2048
    media_dir: str = "data/media"
    db_path: str = "data/timbre.db"

    # --- Tools ------------------------------------------------------------
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    host: str = "127.0.0.1"
    port: int = 8000

    # --- Helpers ----------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return DATA_DIR

    @property
    def media_root(self) -> Path:
        return resolve_path(self.media_dir)

    @property
    def database_path(self) -> Path:
        return resolve_path(self.db_path)

    @property
    def qdrant_dir(self) -> Path:
        return resolve_path(self.qdrant_path)

    @property
    def asr_model_path(self) -> Path | None:
        """Return a local path if ASR_MODEL names one, else None."""
        candidate = resolve_path(self.asr_model)
        return candidate if candidate.exists() else None

    @property
    def asr_fallback_path(self) -> Path | None:
        candidate = resolve_path(self.asr_fallback_model)
        return candidate if candidate.exists() else None

    @property
    def asr_download_dir(self) -> Path:
        return resolve_path(self.asr_download_root)

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.media_root,
            self.qdrant_dir,
            self.asr_download_dir,
            self.database_path.parent,
            STATIC_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
