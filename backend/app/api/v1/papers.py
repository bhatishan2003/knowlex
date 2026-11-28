"""
API v1 Router — Paper Management Endpoints.

Provides endpoints for uploading, listing, retrieving, updating,
deleting, and re-parsing research papers.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.schemas.paper import (
    BatchUploadResponse,
    PaperDetail,
    PaperResponse,
    PaperStructure,
    PaperSummary,
    PaperUpdate,
    UploadResult,
)
from app.schemas.rag import ArxivIngestRequest
from app.services import arxiv_service, paper_service

router = APIRouter(prefix="/papers", tags=["Papers"])


# ---------------------------------------------------------------------------
# Upload endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/upload",
    response_model=UploadResult,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a single research paper",
    description=(
        "Upload a single PDF file. The system validates the file, checks for "
        "duplicates, saves it to disk, parses the content (using Docling → PyMuPDF "
        "fallback), and stores the extracted metadata and structure."
    ),
)
async def upload_paper(
    file: UploadFile = File(..., description="PDF file to upload"),
    db: AsyncSession = Depends(get_db),
) -> UploadResult:
    result = await paper_service.upload_and_ingest_paper(file, db)

    if result.status == "rejected":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.message,
        )

    if result.status == "duplicate":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=result.message,
        )

    return result


@router.post(
    "/upload/batch",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload multiple research papers",
    description=(
        "Upload multiple PDF files in a single request. Each file is independently "
        "validated, deduplicated, and parsed. The response summarizes successes, "
        "failures, and duplicates."
    ),
)
async def upload_papers_batch(
    files: list[UploadFile] = File(..., description="PDF files to upload"),
    db: AsyncSession = Depends(get_db),
) -> BatchUploadResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided.",
        )
    return await paper_service.batch_upload_papers(files, db)


@router.post(
    "/ingest/arxiv",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bulk-fetch and ingest papers from arXiv",
    description=(
        "Query the public arXiv API (e.g. 'cat:cs.CL OR cat:cs.LG' or 'large language models'), "
        "download matching PDFs, and ingest them with duplicate detection, parsing, and RAG indexing."
    ),
)
async def ingest_from_arxiv(
    payload: ArxivIngestRequest,
    db: AsyncSession = Depends(get_db),
) -> BatchUploadResponse:
    return await arxiv_service.fetch_and_ingest_arxiv(
        query=payload.query,
        max_results=payload.max_results,
        db=db,
    )


# ---------------------------------------------------------------------------
# CRUD endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/",
    response_model=dict,
    summary="List all papers",
    description="List papers with pagination, optional status filtering, and title search.",
)
async def list_papers(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(50, ge=1, le=200, description="Max records to return"),
    status_filter: str | None = Query(
        None, alias="status", description="Filter by status: uploaded, parsing, parsed, failed"
    ),
    search: str | None = Query(None, description="Search papers by title"),
    db: AsyncSession = Depends(get_db),
) -> dict:
    papers, total = await paper_service.list_papers(db, skip, limit, status_filter, search)
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "papers": [PaperSummary.model_validate(p) for p in papers],
    }


@router.get(
    "/{paper_id}",
    response_model=PaperResponse,
    summary="Get paper metadata",
    description="Retrieve full metadata for a single paper by its paper_id.",
)
async def get_paper(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> PaperResponse:
    paper = await paper_service.get_paper(paper_id, db)
    if not paper:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return PaperResponse.model_validate(paper)


@router.get(
    "/{paper_id}/detail",
    response_model=PaperDetail,
    summary="Get paper with full content",
    description=(
        "Retrieve a paper with its full parsed content including all sections "
        "and references."
    ),
)
async def get_paper_detail(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> PaperDetail:
    paper = await paper_service.get_paper_detail(paper_id, db)
    if not paper:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return PaperDetail.model_validate(paper)


@router.get(
    "/{paper_id}/structure",
    response_model=PaperStructure,
    summary="Get paper document structure",
    description=(
        "Get the hierarchical document structure (section tree) showing how the "
        "paper is organized. Useful for understanding the paper's outline."
    ),
)
async def get_paper_structure(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> PaperStructure:
    structure = await paper_service.get_paper_structure(paper_id, db)
    if not structure:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return structure


@router.patch(
    "/{paper_id}",
    response_model=PaperResponse,
    summary="Update paper metadata",
    description="Partially update paper metadata fields (title, authors, year, etc.).",
)
async def update_paper(
    paper_id: str,
    updates: PaperUpdate,
    db: AsyncSession = Depends(get_db),
) -> PaperResponse:
    paper = await paper_service.update_paper(paper_id, updates, db)
    if not paper:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )
    return PaperResponse.model_validate(paper)


@router.delete(
    "/{paper_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a paper",
    description="Delete a paper, its parsed content, and the associated PDF file.",
)
async def delete_paper(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> None:
    deleted = await paper_service.delete_paper(paper_id, db)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' not found.",
        )


@router.post(
    "/{paper_id}/reparse",
    response_model=UploadResult,
    summary="Re-parse a paper",
    description=(
        "Re-parse an already uploaded paper using the specified parser (or the "
        "default primary parser). Useful after parser upgrades."
    ),
)
async def reparse_paper(
    paper_id: str,
    parser: str | None = Query(
        None, description="Parser to use: 'docling' or 'pymupdf'. Defaults to primary."
    ),
    db: AsyncSession = Depends(get_db),
) -> UploadResult:
    result = await paper_service.reparse_paper(paper_id, db, parser)
    if result.status == "not_found":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.message,
        )
    if result.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.message,
        )
    return result
