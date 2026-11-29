"""
API v1 Router — RAG Indexing & Question Answering Endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.rag import evaluation, pipeline
from app.rag.vector_store import QdrantVectorStore
from app.schemas.rag import (
    IndexAllResponse,
    IndexPaperResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievalEvalRequest,
    RetrievalEvalResponse,
)

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post(
    "/index",
    response_model=IndexAllResponse,
    summary="Index all parsed papers into Qdrant",
    description=(
        "Chunks, embeds, and indexes every paper with status='parsed' in PostgreSQL "
        "into the Qdrant vector database."
    ),
)
async def index_all_papers(db: AsyncSession = Depends(get_db)) -> IndexAllResponse:
    result = await pipeline.index_all_papers(db)
    return IndexAllResponse(**result)


@router.post(
    "/index/{paper_id}",
    response_model=IndexPaperResponse,
    summary="Index a single paper into Qdrant",
)
async def index_single_paper(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> IndexPaperResponse:
    result = await pipeline.index_paper(paper_id, db)
    if result["status"] == "not_found":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return IndexPaperResponse(**result)


@router.post(
    "/ask",
    response_model=RAGQueryResponse,
    summary="Ask a research question (RAG)",
    description=(
        "Runs the full RAG pipeline: Query Processing -> Embedding Generation -> "
        "Qdrant Vector Search -> Prompt Construction -> LLM Answer + Citations."
    ),
)
async def ask_question(payload: RAGQueryRequest) -> RAGQueryResponse:
    result = await pipeline.ask_question(
        question=payload.question,
        top_k=payload.top_k,
        paper_ids=payload.paper_ids,
        year_min=payload.year_min,
        year_max=payload.year_max,
        retrieval_mode=payload.retrieval_mode,
        use_query_expansion=payload.use_query_expansion,
        use_hyde=payload.use_hyde,
        max_context_tokens=payload.max_context_tokens,
    )
    return RAGQueryResponse(**result)


@router.post(
    "/evaluate",
    response_model=RetrievalEvalResponse,
    summary="Evaluate retrieval across 5 progressive RAG configurations",
    description=(
        "Measures Recall@K, Precision@K, MRR, and nDCG@K across: "
        "(1) Vector search, (2) BM25, (3) Hybrid search, "
        "(4) Hybrid + reranking, and (5) Hybrid + reranking + query expansion."
    ),
)
async def evaluate_retrieval(payload: RetrievalEvalRequest) -> RetrievalEvalResponse:
    experiments = await evaluation.run_retrieval_experiments(
        queries=payload.queries,
        k=payload.k,
        paper_ids=payload.paper_ids,
    )
    return RetrievalEvalResponse(
        k=payload.k,
        num_queries=len(payload.queries),
        experiments=experiments,
    )


@router.get(
    "/stats",
    summary="Get Qdrant vector store statistics",
)
async def rag_stats() -> dict:
    store = QdrantVectorStore()
    return store.get_stats()
