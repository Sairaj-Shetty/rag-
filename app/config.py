"""Central configuration for DocuMind AI.

One Pydantic Settings object, loaded from environment variables or a local
``.env`` file (see ``.env.example``). Everything has a safe default so the app
runs with zero configuration.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunable knobs of the application."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Application ------------------------------------------------------
    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    debug: bool = False

    # --- Storage paths (relative to the project root) ----------------------
    data_dir: Path = Path("data")          # holds the ChromaDB vector database
    models_dir: Path = Path("models")      # optional local model weights

    # --- Upload / PDF limits ------------------------------------------------
    max_upload_mb: int = 20
    max_pdf_pages: int = 200
    # A PDF whose whole text layer is shorter than this is treated as scanned.
    scanned_min_total_chars: int = 200

    # --- Chunking ------------------------------------------------------------
    chunk_size: int = 1000                 # target characters per chunk
    chunk_overlap: int = 150               # characters repeated between neighbours
    min_chunk_chars: int = 60              # drop tiny fragments (headings, page numbers)

    # --- Embeddings ------------------------------------------------------------
    # "sentence_transformers" = the real local model (production default).
    # "hash" = deterministic lexical embedder used only by offline tests/CI.
    embedding_backend: str = "sentence_transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model_path: Path | None = None   # local dir -> skips the Hub download
    embedding_device: str = "auto"             # auto | cpu | cuda
    embedding_batch_size: int = 32
    embedding_dim: int = 384                   # only used by the hash test backend

    # --- Retrieval ---------------------------------------------------------------
    top_k: int = 4
    # Cosine similarity below this = weak evidence. Phase 2 uses it to answer
    # "this information is not in the document" instead of inventing facts.
    min_similarity: float = 0.20

    # --- Sessions / cleanup ---------------------------------------------------------
    session_ttl_minutes: int = 720             # 0 disables the background sweeper
    cleanup_orphans_on_startup: bool = True
    sweeper_interval_seconds: int = 60

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    def ensure_dirs(self) -> None:
        """Create the storage directories if they do not exist."""
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (loaded once)."""
    return Settings()
