"""
Cross-Encoder Reranker using FastEmbed (BAAI/bge-reranker-base on CPU).

Scores (query, document) pairs jointly for significantly higher precision
after fast first-stage Hybrid (Vector + BM25) retrieval.
"""

from __future__ import annotations

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag.vector_store import RetrievedChunk

logger = get_logger("rag.reranker")


class CrossEncoderReranker:
    """Lazy-loaded FastEmbed TextCrossEncoder wrapper."""

    _instances: dict[str, object] = {}

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL

    def _get_model(self):
        if self.model_name not in self._instances:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            cache_dir = get_settings().processed_path / "fastembed_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Loading CrossEncoder reranker: %s", self.model_name)
            self._instances[self.model_name] = TextCrossEncoder(
                model_name=self.model_name,
                cache_dir=str(cache_dir),
            )
        return self._instances[self.model_name]

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks using the cross-encoder model."""
        if not chunks:
            return []

        try:
            model = self._get_model()
            docs = [f"{c.section_path}: {c.text}" if c.section_path else c.text for c in chunks]
            scores = list(model.rerank(query, docs))
        except Exception as exc:
            logger.warning("Cross-encoder reranking failed (%s); keeping fused order.", exc)
            return chunks[:top_k] if top_k else chunks

        scored_pairs = sorted(
            zip(scores, chunks, strict=False),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        if top_k is not None:
            scored_pairs = scored_pairs[:top_k]

        reranked: list[RetrievedChunk] = []
        for score, c in scored_pairs:
            reranked.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    score=round(float(score), 6),
                    paper_id=c.paper_id,
                    paper_title=c.paper_title,
                    authors=c.authors,
                    year=c.year,
                    section_heading=c.section_heading,
                    section_path=c.section_path,
                    section_number=c.section_number,
                    content_type=c.content_type,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    text=c.text,
                )
            )
        return reranked
