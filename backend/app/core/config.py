"""
Knowlex Application Configuration.

Centralized settings using pydantic-settings for environment variable management.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    APP_NAME: str = "Knowlex"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    API_V1_PREFIX: str = "/api/v1"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://knowlex:knowlex_dev_pass@localhost:5432/knowlex"
    DATABASE_URL_SYNC: str = "postgresql://knowlex:knowlex_dev_pass@localhost:5432/knowlex"

    # File Storage
    UPLOAD_DIR: str = "data/raw"
    PROCESSED_DIR: str = "data/processed"

    # Parsing
    PRIMARY_PARSER: str = "docling"
    FALLBACK_PARSER: str = "pymupdf"
    MAX_UPLOAD_SIZE_MB: int = 50

    # Qdrant Vector DB
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "knowlex_chunks"

    # Chunking & Embeddings
    EMBEDDING_PROVIDER: str = "fastembed"  # fastembed | openai | ollama
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    RAG_TOP_K: int = 5

    # Phase 4: Advanced RAG (Hybrid Search, Reranking, Query Transform, Context Mgmt)
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"
    RERANK_CANDIDATE_K: int = 20
    RRF_K: int = 60
    MAX_CONTEXT_TOKENS: int = 3000
    DEFAULT_RETRIEVAL_MODE: str = "hybrid"  # vector | bm25 | hybrid | hybrid_rerank | advanced

    # LLM Generation
    LLM_PROVIDER: str = "auto"  # auto | groq | openai | gemini | ollama | extractive
    LLM_MODEL: str = "gpt-4o-mini"
    GROQ_API_KEY: str | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    OPENAI_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        path = Path(self.UPLOAD_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def processed_path(self) -> Path:
        path = Path(self.PROCESSED_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
