"""
Pydantic schemas for request/response validation.
"""

from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


# ---------------------------------------------------------------------------
# Section schemas
# ---------------------------------------------------------------------------

class SectionBase(BaseModel):
    heading: str
    level: int
    section_number: Optional[str] = None
    order_index: int
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    content: Optional[str] = None
    content_type: str = "text"
    content_metadata: Optional[dict] = None


class SectionCreate(SectionBase):
    parent_id: Optional[UUID] = None


class SectionResponse(SectionBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: UUID
    parent_id: Optional[UUID] = None
    created_at: datetime


class SectionTree(SectionResponse):
    """Recursive section with children for hierarchical view."""
    children: list["SectionTree"] = []


# ---------------------------------------------------------------------------
# Reference schemas
# ---------------------------------------------------------------------------

class ReferenceBase(BaseModel):
    ref_index: Optional[int] = None
    raw_text: str
    title: Optional[str] = None
    authors: Optional[list[str]] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    venue: Optional[str] = None


class ReferenceCreate(ReferenceBase):
    pass


class ReferenceResponse(ReferenceBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: UUID
    created_at: datetime


# ---------------------------------------------------------------------------
# Paper schemas
# ---------------------------------------------------------------------------

class PaperBase(BaseModel):
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    keywords: Optional[list[str]] = None
    year: Optional[int] = None
    topics: Optional[list[str]] = None
    doi: Optional[str] = None
    source: Optional[str] = None


class PaperCreate(PaperBase):
    """Used internally when creating a paper record after upload."""
    paper_id: str
    file_path: str
    file_name: str
    file_hash: str
    file_size_bytes: Optional[int] = None


class PaperUpdate(BaseModel):
    title: Optional[str] = None
    authors: Optional[list[str]] = None
    abstract: Optional[str] = None
    keywords: Optional[list[str]] = None
    year: Optional[int] = None
    topics: Optional[list[str]] = None
    doi: Optional[str] = None
    source: Optional[str] = None


class PaperSummary(BaseModel):
    """Lightweight paper listing."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: str
    title: str
    authors: list[str]
    year: Optional[int] = None
    status: str
    page_count: Optional[int] = None
    created_at: datetime


class PaperResponse(PaperBase):
    """Full paper detail."""
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: str
    file_path: str
    file_name: str
    file_hash: str
    file_size_bytes: Optional[int] = None
    page_count: Optional[int] = None
    status: str
    error_message: Optional[str] = None
    parser_used: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class PaperDetail(PaperResponse):
    """Paper with its full structured content."""
    sections: list[SectionResponse] = []
    references: list[ReferenceResponse] = []


class PaperStructure(BaseModel):
    """Hierarchical document structure view."""
    paper_id: str
    title: str
    sections: list[SectionTree] = []


# ---------------------------------------------------------------------------
# Upload response schemas
# ---------------------------------------------------------------------------

class UploadResult(BaseModel):
    paper_id: str
    title: str
    status: str
    message: str


class BatchUploadResponse(BaseModel):
    total: int
    successful: int
    failed: int
    duplicates: int
    results: list[UploadResult]


# Rebuild forward references for recursive model
SectionTree.model_rebuild()
