"""
End-to-End RAG Pipeline:
User Question -> Query Processing -> Embedding Generation -> Vector Search
-> Retrieve Relevant Chunks -> Construct Prompt -> LLM API -> Generated Answer + Citations
"""

from __future__ import annotations

import asyncio
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.paper import Paper
from app.rag.chunker import chunk_paper
from app.rag.embeddings import get_embedder
from app.rag.llm import generate_answer
from app.rag.vector_store import QdrantVectorStore, RetrievedChunk

logger = get_logger("rag.pipeline")


def process_query(question: str) -> str:
    """Normalize and clean the user question before embedding."""
    cleaned = re.sub(r"\s+", " ", question).strip()
    return cleaned


async def index_paper(paper_id: str, db: AsyncSession) -> dict:
    """Chunk, embed, and index a single parsed paper into Qdrant."""
    settings = get_settings()
    result = await db.execute(
        select(Paper)
        .where(Paper.paper_id == paper_id)
        .options(selectinload(Paper.sections))
    )
    paper = result.scalar_one_or_none()
    if not paper:
        return {"paper_id": paper_id, "status": "not_found", "chunks_indexed": 0}

    if paper.status != "parsed":
        return {
            "paper_id": paper_id,
            "status": "skipped",
            "chunks_indexed": 0,
            "message": f"Paper status is {paper.status!r}; must be 'parsed'.",
        }

    chunks = chunk_paper(
        paper,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    if not chunks:
        return {"paper_id": paper_id, "status": "empty", "chunks_indexed": 0}

    embedder = get_embedder()
    vectors = await asyncio.to_thread(embedder.embed_texts, [c.text for c in chunks])

    store = QdrantVectorStore()
    await asyncio.to_thread(store.delete_paper_chunks, paper.paper_id)
    count = await asyncio.to_thread(store.upsert_chunks, chunks, vectors)

    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "status": "indexed",
        "chunks_indexed": count,
    }


async def index_all_papers(db: AsyncSession) -> dict:
    """Index all parsed papers currently stored in PostgreSQL into Qdrant."""
    result = await db.execute(
        select(Paper.paper_id).where(Paper.status == "parsed")
    )
    paper_ids = list(result.scalars().all())

    results = []
    total_chunks = 0
    for pid in paper_ids:
        res = await index_paper(pid, db)
        results.append(res)
        total_chunks += res.get("chunks_indexed", 0)

    return {
        "papers_processed": len(paper_ids),
        "total_chunks_indexed": total_chunks,
        "results": results,
    }


async def ask_question(
    question: str,
    top_k: int | None = None,
    paper_ids: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
) -> dict:
    """
    Execute the full RAG pipeline for a user question.

    1. Query Processing
    2. Embedding Generation
    3. Qdrant Vector Search
    4. Retrieve Relevant Chunks
    5. Construct Prompt
    6. LLM API
    7. Return Generated Answer + Citations
    """
    settings = get_settings()
    k = top_k or settings.RAG_TOP_K

    processed_query = process_query(question)
    embedder = get_embedder()
    query_vector = await asyncio.to_thread(embedder.embed_query, processed_query)

    store = QdrantVectorStore()
    chunks: list[RetrievedChunk] = await asyncio.to_thread(
        store.search,
        query_vector=query_vector,
        top_k=k,
        paper_ids=paper_ids,
        year_min=year_min,
        year_max=year_max,
    )

    answer, model_used = await generate_answer(processed_query, chunks)

    citations = [
        {
            "citation_index": idx,
            "paper_id": c.paper_id,
            "paper_title": c.paper_title,
            "authors": c.authors,
            "year": c.year,
            "section_heading": c.section_heading,
            "section_path": c.section_path,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "score": round(c.score, 4),
            "excerpt": c.text[:300] + ("..." if len(c.text) > 300 else ""),
        }
        for idx, c in enumerate(chunks, start=1)
    ]

    return {
        "question": question,
        "processed_query": processed_query,
        "answer": answer,
        "model_used": model_used,
        "citations": citations,
    }
