"""
Embedding Generation Layer.

Supports:
- FastEmbed (local ONNX models, default: BAAI/bge-small-en-v1.5, 384-dim, no PyTorch required)
- OpenAI Embeddings (text-embedding-3-small / text-embedding-3-large)
- Ollama Embeddings (local Ollama server)
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger("rag.embeddings")


class BaseEmbedder(ABC):
    """Interface for text embedding providers."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class FastEmbedEmbedder(BaseEmbedder):
    """Local ONNX-based embedder via fastembed."""

    _instances: dict[str, object] = {}

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._dim: int | None = None

    def _get_model(self):
        if self.model_name not in self._instances:
            from fastembed import TextEmbedding

            cache_dir = get_settings().processed_path / "fastembed_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Loading FastEmbed model: %s (cache=%s)", self.model_name, cache_dir)
            self._instances[self.model_name] = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(cache_dir),
                threads=2,
            )
        return self._instances[self.model_name]

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_query("dimension probe")
            self._dim = len(vec)
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        # Small micro-batches (16) keep ONNXRuntime RAM low on 7-8 GB laptops
        vectors = [vec.tolist() for vec in model.embed(texts, batch_size=16)]
        gc.collect()
        return vectors


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI REST embeddings client."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key = api_key
        self.model = model
        self._dim = 3072 if "large" in model else 1536

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]


class OllamaEmbedder(BaseEmbedder):
    """Local Ollama embeddings client."""

    def __init__(self, base_url: str, model: str = "nomic-embed-text"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("dimension probe"))
        return self._dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            resp = httpx.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=60.0,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors


def get_embedder() -> BaseEmbedder:
    """Instantiate the configured embedding provider."""
    settings = get_settings()
    provider = settings.EMBEDDING_PROVIDER.lower()

    if provider == "fastembed":
        return FastEmbedEmbedder(model_name=settings.EMBEDDING_MODEL)
    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbedder(api_key=settings.OPENAI_API_KEY, model=settings.EMBEDDING_MODEL)
    if provider == "ollama":
        return OllamaEmbedder(base_url=settings.OLLAMA_BASE_URL, model=settings.EMBEDDING_MODEL)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {provider!r}")
