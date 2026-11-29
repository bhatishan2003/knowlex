"""
Qdrant Vector Store wrapper for Knowlex.

Manages collection initialization, chunk upserts, filtered vector search,
and per-paper deletion.
"""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag.chunker import DocumentChunk

logger = get_logger("rag.vector_store")


@dataclass
class RetrievedChunk:
    """A chunk returned from Qdrant vector search with similarity score."""

    chunk_id: str
    score: float
    paper_id: str
    paper_title: str
    authors: list[str]
    year: int | None
    section_heading: str
    section_path: str
    section_number: str | None
    content_type: str
    page_start: int | None
    page_end: int | None
    text: str


class QdrantVectorStore:
    """Wrapper around QdrantClient for document chunk storage and retrieval."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
    ):
        settings = get_settings()
        self.url = url or settings.QDRANT_URL
        self.api_key = api_key if api_key is not None else settings.QDRANT_API_KEY
        self.collection_name = collection_name or settings.QDRANT_COLLECTION
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.url, api_key=self.api_key, timeout=5.0)
        return self._client

    def ensure_collection(self, vector_size: int) -> None:
        """Create the Qdrant collection and payload indexes if they do not exist."""
        collections = self.client.get_collections().collections
        existing_names = {c.name for c in collections}

        if self.collection_name not in existing_names:
            logger.info(
                "Creating Qdrant collection %r (dim=%d, cosine)",
                self.collection_name,
                vector_size,
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            for field_name, schema_type in (
                ("paper_id", PayloadSchemaType.KEYWORD),
                ("year", PayloadSchemaType.INTEGER),
                ("content_type", PayloadSchemaType.KEYWORD),
            ):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        batch_size: int = 64,
    ) -> int:
        """Upsert chunk vectors and metadata payloads into Qdrant."""
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")

        self.ensure_collection(len(vectors[0]))

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "paper_id": chunk.paper_id,
                    "paper_title": chunk.paper_title,
                    "authors": chunk.authors,
                    "year": chunk.year,
                    "section_heading": chunk.section_heading,
                    "section_path": chunk.section_path,
                    "section_number": chunk.section_number,
                    "content_type": chunk.content_type,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

        logger.info("Upserted %d chunks into Qdrant collection %r", len(points), self.collection_name)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        paper_ids: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[RetrievedChunk]:
        """Search Qdrant for the most relevant chunks with optional metadata filters."""
        collections = self.client.get_collections().collections
        if self.collection_name not in {c.name for c in collections}:
            return []

        must_conditions = []
        if paper_ids:
            must_conditions.append(
                FieldCondition(key="paper_id", match=MatchAny(any=paper_ids))
            )
        if year_min is not None or year_max is not None:
            must_conditions.append(
                FieldCondition(key="year", range=Range(gte=year_min, lte=year_max))
            )

        query_filter = Filter(must=must_conditions) if must_conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for hit in response.points:
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(hit.id),
                    score=float(hit.score),
                    paper_id=str(payload.get("paper_id", "")),
                    paper_title=str(payload.get("paper_title", "")),
                    authors=list(payload.get("authors") or []),
                    year=payload.get("year"),
                    section_heading=str(payload.get("section_heading", "")),
                    section_path=str(payload.get("section_path", "")),
                    section_number=payload.get("section_number"),
                    content_type=str(payload.get("content_type", "text")),
                    page_start=payload.get("page_start"),
                    page_end=payload.get("page_end"),
                    text=str(payload.get("text", "")),
                )
            )
        return results

    def delete_paper_chunks(self, paper_id: str) -> None:
        """Delete all vectors belonging to a specific paper_id."""
        collections = self.client.get_collections().collections
        if self.collection_name not in {c.name for c in collections}:
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="paper_id", match=MatchValue(value=paper_id))]
            ),
        )
        logger.info("Deleted Qdrant chunks for paper_id=%r", paper_id)

    def scroll_chunks(
        self,
        paper_ids: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        limit: int = 2000,
    ) -> list[RetrievedChunk]:
        """Scroll stored chunks from Qdrant for BM25 keyword indexing."""
        collections = self.client.get_collections().collections
        if self.collection_name not in {c.name for c in collections}:
            return []

        must_conditions = []
        if paper_ids:
            must_conditions.append(
                FieldCondition(key="paper_id", match=MatchAny(any=paper_ids))
            )
        if year_min is not None or year_max is not None:
            must_conditions.append(
                FieldCondition(key="year", range=Range(gte=year_min, lte=year_max))
            )
        scroll_filter = Filter(must=must_conditions) if must_conditions else None

        points, _next_offset = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=scroll_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        chunks: list[RetrievedChunk] = []
        for hit in points:
            payload = hit.payload or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(hit.id),
                    score=0.0,
                    paper_id=str(payload.get("paper_id", "")),
                    paper_title=str(payload.get("paper_title", "")),
                    authors=list(payload.get("authors") or []),
                    year=payload.get("year"),
                    section_heading=str(payload.get("section_heading", "")),
                    section_path=str(payload.get("section_path", "")),
                    section_number=payload.get("section_number"),
                    content_type=str(payload.get("content_type", "text")),
                    page_start=payload.get("page_start"),
                    page_end=payload.get("page_end"),
                    text=str(payload.get("text", "")),
                )
            )
        return chunks

    def get_stats(self) -> dict:
        """Return collection status and vector count."""
        collections = self.client.get_collections().collections
        if self.collection_name not in {c.name for c in collections}:
            return {
                "collection": self.collection_name,
                "exists": False,
                "points_count": 0,
            }
        info = self.client.get_collection(self.collection_name)
        return {
            "collection": self.collection_name,
            "exists": True,
            "points_count": info.points_count or 0,
            "status": str(info.status),
        }
