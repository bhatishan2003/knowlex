"""
Pydantic schemas for RAG indexing, querying, citations, and retrieval evaluation.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field

RetrievalMode = Literal["vector", "bm25", "hybrid", "hybrid_rerank", "advanced"]


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Research question to ask")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of final chunks")
    paper_ids: Optional[list[str]] = Field(None, description="Optional filter by paper_ids")
    year_min: Optional[int] = Field(None, description="Optional minimum publication year")
    year_max: Optional[int] = Field(None, description="Optional maximum publication year")
    retrieval_mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="vector | bm25 | hybrid | hybrid_rerank | advanced",
    )
    use_query_expansion: Optional[bool] = Field(
        default=None,
        description="Override query expansion / multi-query retrieval",
    )
    use_hyde: Optional[bool] = Field(
        default=None,
        description="Override Hypothetical Document Embeddings (HyDE)",
    )
    max_context_tokens: Optional[int] = Field(
        default=None,
        ge=200,
        le=16000,
        description="Token budget for assembled context",
    )


class Citation(BaseModel):
    citation_index: int
    paper_id: str
    paper_title: str
    authors: list[str] = []
    year: Optional[int] = None
    section_heading: str
    section_path: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    score: float
    excerpt: str


class RAGQueryResponse(BaseModel):
    question: str
    processed_query: str
    answer: str
    model_used: str
    retrieval_mode: str = "hybrid_rerank"
    sub_queries: list[str] = []
    hyde_used: bool = False
    context_stats: dict = Field(default_factory=dict)
    citations: list[Citation] = []


class IndexPaperResponse(BaseModel):
    paper_id: str
    title: Optional[str] = None
    status: str
    chunks_indexed: int
    message: Optional[str] = None


class IndexAllResponse(BaseModel):
    papers_processed: int
    total_chunks_indexed: int
    results: list[IndexPaperResponse]


class ArxivIngestRequest(BaseModel):
    query: str = Field(
        default="cat:cs.CL OR cat:cs.LG",
        description="arXiv search query (e.g. 'large language models', 'cat:cs.CL')",
    )
    max_results: int = Field(default=5, ge=1, le=50, description="Number of papers to fetch")


class EvalQueryItem(BaseModel):
    query: str = Field(..., min_length=2)
    relevant_paper_ids: list[str] = Field(default_factory=list)
    relevant_keywords: list[str] = Field(default_factory=list)


class RetrievalEvalRequest(BaseModel):
    queries: list[EvalQueryItem] = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=20)
    paper_ids: Optional[list[str]] = None


class ExperimentMetrics(BaseModel):
    experiment: str
    configuration: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    avg_latency_ms: float


class RetrievalEvalResponse(BaseModel):
    k: int
    num_queries: int
    experiments: list[ExperimentMetrics]
