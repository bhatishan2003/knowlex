"""
Pydantic schemas for request/response validation.
"""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Section schemas
# ---------------------------------------------------------------------------


class SectionBase(BaseModel):
    heading: str
    level: int
    section_number: str | None = None
    order_index: int
    page_start: int | None = None
    page_end: int | None = None
    content: str | None = None
    content_type: str = "text"
    content_metadata: dict | None = None


class SectionCreate(SectionBase):
    parent_id: UUID | None = None


class SectionResponse(SectionBase):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: UUID
    parent_id: UUID | None = None
    created_at: datetime


class SectionTree(SectionResponse):
    """Recursive section with children for hierarchical view."""

    children: list["SectionTree"] = []


# ---------------------------------------------------------------------------
# Reference schemas
# ---------------------------------------------------------------------------


class ReferenceBase(BaseModel):
    ref_index: int | None = None
    raw_text: str
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    doi: str | None = None
    venue: str | None = None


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
    abstract: str | None = None
    keywords: list[str] | None = None
    year: int | None = None
    topics: list[str] | None = None
    doi: str | None = None
    source: str | None = None


class PaperCreate(PaperBase):
    """Used internally when creating a paper record after upload."""

    paper_id: str
    file_path: str
    file_name: str
    file_hash: str
    file_size_bytes: int | None = None


class PaperUpdate(BaseModel):
    title: str | None = None
    authors: list[str] | None = None
    abstract: str | None = None
    keywords: list[str] | None = None
    year: int | None = None
    topics: list[str] | None = None
    doi: str | None = None
    source: str | None = None


class PaperSummary(BaseModel):
    """Lightweight paper listing."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: str
    title: str
    authors: list[str]
    year: int | None = None
    status: str
    page_count: int | None = None
    created_at: datetime


class PaperResponse(PaperBase):
    """Full paper detail."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    paper_id: str
    file_path: str
    file_name: str
    file_hash: str
    file_size_bytes: int | None = None
    page_count: int | None = None
    status: str
    error_message: str | None = None
    parser_used: str | None = None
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
