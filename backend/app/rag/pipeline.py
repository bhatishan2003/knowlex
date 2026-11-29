"""
Phase 4 Advanced RAG Pipeline:
User Question -> Query Transformation (Rewrite, Multi-Query Expansion, HyDE)
-> Hybrid Search (Qdrant Vector Search + BM25 Keyword Search + RRF Fusion)
-> Cross-Encoder Reranking (BAAI/bge-reranker-base)
-> Context Management (Dedup, Token Budget, Compression)
-> Prompt Construction -> LLM API -> Generated Answer + Citations
"""

from __future__ import annotations

import asyncio
import gc

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.paper import Paper
from app.rag.bm25_retriever import BM25Retriever, rrf_fuse
from app.rag.chunker import chunk_paper
from app.rag.context_manager import manage_context
from app.rag.embeddings import get_embedder
from app.rag.llm import generate_answer
from app.rag.query_transform import expand_query, generate_hyde_document, rewrite_query
from app.rag.reranker import CrossEncoderReranker
from app.rag.vector_store import QdrantVectorStore, RetrievedChunk

logger = get_logger("rag.pipeline")


def process_query(question: str) -> str:
    """Normalize and rewrite the user question before retrieval."""
    return rewrite_query(question)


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
    del chunks, vectors
    gc.collect()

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


async def retrieve_chunks(
    question: str,
    top_k: int | None = None,
    paper_ids: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    retrieval_mode: str = "hybrid_rerank",
    use_query_expansion: bool | None = None,
    use_hyde: bool | None = None,
    max_context_tokens: int | None = None,
) -> tuple[list[RetrievedChunk], dict]:
    """
    Execute configurable Phase 4 retrieval:
    - vector: Semantic search only
    - bm25: Lexical BM25 search only
    - hybrid: Vector + BM25 combined via RRF
    - hybrid_rerank: Hybrid + Cross-Encoder reranking
    - advanced: Multi-query expansion + HyDE + Hybrid + Reranking + Context Mgmt
    """
    settings = get_settings()
    k = top_k or settings.RAG_TOP_K
    candidate_k = max(k * 3, settings.RERANK_CANDIDATE_K)
    token_budget = max_context_tokens or settings.MAX_CONTEXT_TOKENS

    rewritten = rewrite_query(question)
    do_expand = (retrieval_mode == "advanced") if use_query_expansion is None else use_query_expansion
    do_hyde = (retrieval_mode == "advanced") if use_hyde is None else use_hyde

    sub_queries = await expand_query(rewritten) if do_expand else [rewritten]
    hyde_doc = await generate_hyde_document(rewritten) if (do_hyde and retrieval_mode != "bm25") else None

    store = QdrantVectorStore()
    embedder = get_embedder() if retrieval_mode != "bm25" else None

    ranked_lists: list[list[RetrievedChunk]] = []

    # 1. Semantic Vector Search (for original + sub-queries + optional HyDE)
    if retrieval_mode in ("vector", "hybrid", "hybrid_rerank", "advanced") and embedder is not None:
        texts_to_embed = list(sub_queries)
        if hyde_doc:
            texts_to_embed.append(hyde_doc)
        vectors = await asyncio.to_thread(embedder.embed_texts, texts_to_embed)

        for vec in vectors:
            vec_hits = await asyncio.to_thread(
                store.search,
                query_vector=vec,
                top_k=candidate_k,
                paper_ids=paper_ids,
                year_min=year_min,
                year_max=year_max,
            )
            if vec_hits:
                ranked_lists.append(vec_hits)

    # 2. BM25 Keyword Search
    if retrieval_mode in ("bm25", "hybrid", "hybrid_rerank", "advanced"):
        all_chunks = await asyncio.to_thread(
            store.scroll_chunks,
            paper_ids=paper_ids,
            year_min=year_min,
            year_max=year_max,
        )
        if all_chunks:
            bm25 = BM25Retriever(all_chunks)
            for q in sub_queries:
                bm25_hits = bm25.search(
                    q,
                    top_k=candidate_k,
                    paper_ids=paper_ids,
                    year_min=year_min,
                    year_max=year_max,
                )
                if bm25_hits:
                    ranked_lists.append(bm25_hits)

    # 3. Fuse via RRF if multiple lists, else take single list
    if len(ranked_lists) > 1:
        candidates = rrf_fuse(ranked_lists, rrf_k=settings.RRF_K, top_k=candidate_k)
    elif ranked_lists:
        candidates = ranked_lists[0][:candidate_k]
    else:
        candidates = []

    # 4. Cross-Encoder Reranking
    if retrieval_mode in ("hybrid_rerank", "advanced") and candidates:
        reranker = CrossEncoderReranker()
        candidates = await asyncio.to_thread(reranker.rerank, rewritten, candidates, k * 2)

    # 5. Context Management (deduplication, token budget, compression)
    final_chunks, context_stats = manage_context(
        candidates,
        query=rewritten,
        max_tokens=token_budget,
        top_k=k,
        enable_compression=True,
    )

    meta = {
        "processed_query": rewritten,
        "sub_queries": sub_queries,
        "hyde_used": bool(hyde_doc),
        "retrieval_mode": retrieval_mode,
        "context_stats": context_stats,
    }
    return final_chunks, meta


async def ask_question(
    question: str,
    top_k: int | None = None,
    paper_ids: list[str] | None = None,
    year_min: int | None = None,
    year_max: int | None = None,
    retrieval_mode: str | None = None,
    use_query_expansion: bool | None = None,
    use_hyde: bool | None = None,
    max_context_tokens: int | None = None,
) -> dict:
    """Execute the full Phase 4 RAG pipeline and return answer + citations."""
    settings = get_settings()
    mode = retrieval_mode or settings.DEFAULT_RETRIEVAL_MODE

    chunks, meta = await retrieve_chunks(
        question=question,
        top_k=top_k,
        paper_ids=paper_ids,
        year_min=year_min,
        year_max=year_max,
        retrieval_mode=mode,
        use_query_expansion=use_query_expansion,
        use_hyde=use_hyde,
        max_context_tokens=max_context_tokens,
    )

    answer, model_used = await generate_answer(meta["processed_query"], chunks)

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
        "processed_query": meta["processed_query"],
        "answer": answer,
        "model_used": model_used,
        "retrieval_mode": meta["retrieval_mode"],
        "sub_queries": meta["sub_queries"],
        "hyde_used": meta["hyde_used"],
        "context_stats": meta["context_stats"],
        "citations": citations,
    }
