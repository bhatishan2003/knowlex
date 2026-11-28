"""
Pydantic schemas for RAG indexing, querying, and citations.
"""

from typing import Optional
from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Research question to ask")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of chunks to retrieve")
    paper_ids: Optional[list[str]] = Field(None, description="Optional filter by paper_ids")
    year_min: Optional[int] = Field(None, description="Optional minimum publication year")
    year_max: Optional[int] = Field(None, description="Optional maximum publication year")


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
