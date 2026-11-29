"""
Paper Ingestion Service.

Orchestrates the full pipeline: upload → validate → store → parse → persist metadata.
Handles duplicate detection, parser fallback, and error recovery.
"""

from __future__ import annotations

import gc
import shutil
import uuid
from pathlib import Path
from uuid import UUID

import aiofiles
from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.paper import Paper, Reference, Section
from app.parsers.base import ParsedPaper, ParsedReference, ParsedSection, ParsingError
from app.parsers.factory import get_fallback_parser, get_primary_parser
from app.schemas.paper import (
    BatchUploadResponse,
    PaperStructure,
    PaperUpdate,
    SectionTree,
    UploadResult,
)
from app.utils.file_utils import (
    compute_bytes_hash,
    generate_paper_id,
    sanitize_filename,
    validate_pdf,
    validate_pdf_header,
)

logger = get_logger("services.paper_service")
settings = get_settings()


# ---------------------------------------------------------------------------
# Upload & Ingestion
# ---------------------------------------------------------------------------


async def upload_and_ingest_paper(
    file: UploadFile,
    db: AsyncSession,
) -> UploadResult:
    """
    Full pipeline for a single paper:
    1. Validate file format
    2. Read contents & compute hash
    3. Check for duplicates
    4. Save to disk
    5. Create DB record
    6. Parse the PDF (primary → fallback)
    7. Store extracted sections & references

    Returns an UploadResult with status info.
    """
    file_name = file.filename or "unknown.pdf"

    # Step 1: Validate extension & content type
    is_valid, error = validate_pdf(file_name, file.content_type)
    if not is_valid:
        return UploadResult(
            paper_id="",
            title="",
            status="rejected",
            message=error,
        )

    # Step 2: Read file contents
    try:
        contents = await file.read()
    except Exception as e:
        return UploadResult(
            paper_id="",
            title="",
            status="failed",
            message=f"Failed to read uploaded file: {e}",
        )

    # Validate PDF header bytes
    is_valid, error = validate_pdf_header(contents)
    if not is_valid:
        return UploadResult(
            paper_id="",
            title="",
            status="rejected",
            message=error,
        )

    # Check file size
    if len(contents) > settings.max_upload_size_bytes:
        return UploadResult(
            paper_id="",
            title="",
            status="rejected",
            message=f"File exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
        )

    # Step 3: Duplicate detection via SHA-256 hash
    file_hash = compute_bytes_hash(contents)
    existing = await db.execute(select(Paper).where(Paper.file_hash == file_hash))
    duplicate = existing.scalar_one_or_none()
    if duplicate:
        return UploadResult(
            paper_id=duplicate.paper_id,
            title=duplicate.title,
            status="duplicate",
            message=f"This paper already exists as '{duplicate.paper_id}'.",
        )

    # Step 4: Save file to disk
    paper_id = generate_paper_id()
    safe_name = sanitize_filename(file_name)
    dest_dir = settings.upload_path / paper_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / safe_name

    async with aiofiles.open(dest_path, "wb") as f:
        await f.write(contents)

    logger.info("Saved PDF: %s → %s", file_name, dest_path)

    # Step 5: Create initial DB record (status = "uploaded")
    paper = Paper(
        paper_id=paper_id,
        title=safe_name,  # Placeholder until parsing extracts the real title
        authors=[],
        file_path=str(dest_path),
        file_name=safe_name,
        file_hash=file_hash,
        file_size_bytes=len(contents),
        status="uploaded",
    )
    db.add(paper)
    await db.flush()  # Get the ID but don't commit yet

    # Step 6: Parse the PDF
    parsed: ParsedPaper | None = None
    parser_name = ""

    try:
        paper.status = "parsing"
        await db.flush()

        primary = get_primary_parser()
        try:
            parsed = primary.parse(dest_path)
            parser_name = primary.name
            logger.info("Primary parser (%s) succeeded for %s", primary.name, paper_id)
        except ParsingError as e:
            logger.warning("Primary parser failed: %s — trying fallback", e)
            fallback = get_fallback_parser()
            parsed = fallback.parse(dest_path)
            parser_name = fallback.name
            logger.info("Fallback parser (%s) succeeded for %s", fallback.name, paper_id)

    except ParsingError as e:
        logger.error("All parsers failed for %s: %s", paper_id, e)
        paper.status = "failed"
        paper.error_message = str(e)
        await db.flush()
        return UploadResult(
            paper_id=paper_id,
            title=safe_name,
            status="failed",
            message=f"Parsing failed: {e}",
        )
    except Exception as e:
        logger.error("Unexpected parsing error for %s: %s", paper_id, e)
        paper.status = "failed"
        paper.error_message = str(e)
        await db.flush()
        return UploadResult(
            paper_id=paper_id,
            title=safe_name,
            status="failed",
            message=f"Unexpected error during parsing: {e}",
        )

    # Step 7: Persist parsed metadata
    if parsed:
        paper.title = parsed.title or safe_name
        paper.authors = parsed.authors or []
        paper.abstract = parsed.abstract or None
        paper.keywords = parsed.keywords or []
        paper.year = parsed.year
        paper.doi = parsed.doi
        paper.page_count = parsed.page_count or None
        paper.parser_used = parser_name
        paper.status = "parsed"

        # Store sections
        _persist_sections(db, paper.id, parsed.sections)

        # Store references
        _persist_references(db, paper.id, parsed.references)

    await db.flush()

    # Best-effort Qdrant indexing
    try:
        from app.rag.pipeline import index_paper

        await index_paper(paper_id, db)
    except Exception as e:
        logger.warning("Qdrant indexing skipped for %s: %s", paper_id, e)
    finally:
        gc.collect()

    return UploadResult(
        paper_id=paper_id,
        title=paper.title,
        status="parsed",
        message="Paper uploaded and parsed successfully.",
    )


async def batch_upload_papers(
    files: list[UploadFile],
    db: AsyncSession,
) -> BatchUploadResponse:
    """Upload and ingest multiple papers, returning a summary."""
    results: list[UploadResult] = []
    successful = 0
    failed = 0
    duplicates = 0

    for file in files:
        result = await upload_and_ingest_paper(file, db)
        results.append(result)

        if result.status == "parsed":
            successful += 1
        elif result.status == "duplicate":
            duplicates += 1
        else:
            failed += 1

    return BatchUploadResponse(
        total=len(files),
        successful=successful,
        failed=failed,
        duplicates=duplicates,
        results=results,
    )


# ---------------------------------------------------------------------------
# Re-parse an existing paper
# ---------------------------------------------------------------------------


async def reparse_paper(
    paper_id: str,
    db: AsyncSession,
    parser_name: str | None = None,
) -> UploadResult:
    """Re-parse an already-uploaded paper (e.g., after a parser upgrade)."""
    result = await db.execute(select(Paper).where(Paper.paper_id == paper_id))
    paper = result.scalar_one_or_none()
    if not paper:
        return UploadResult(
            paper_id=paper_id,
            title="",
            status="not_found",
            message=f"Paper '{paper_id}' not found.",
        )

    file_path = Path(paper.file_path)
    if not file_path.exists():
        return UploadResult(
            paper_id=paper_id,
            title=paper.title,
            status="failed",
            message="PDF file not found on disk.",
        )

    # Choose parser
    if parser_name == "pymupdf":
        from app.parsers.pymupdf_parser import PyMuPDFParser

        parser = PyMuPDFParser()
    elif parser_name == "docling":
        from app.parsers.docling_parser import DoclingParser

        parser = DoclingParser()
    else:
        parser = get_primary_parser()

    try:
        paper.status = "parsing"
        await db.flush()

        parsed = parser.parse(file_path)
    except ParsingError as e:
        paper.status = "failed"
        paper.error_message = str(e)
        await db.flush()
        return UploadResult(
            paper_id=paper_id,
            title=paper.title,
            status="failed",
            message=str(e),
        )

    # Clear existing sections & references
    await db.execute(Section.__table__.delete().where(Section.paper_id == paper.id))
    await db.execute(Reference.__table__.delete().where(Reference.paper_id == paper.id))

    # Update paper metadata
    paper.title = parsed.title or paper.title
    paper.authors = parsed.authors or []
    paper.abstract = parsed.abstract
    paper.keywords = parsed.keywords or []
    paper.year = parsed.year
    paper.doi = parsed.doi
    paper.page_count = parsed.page_count
    paper.parser_used = parser.name
    paper.status = "parsed"
    paper.error_message = None

    _persist_sections(db, paper.id, parsed.sections)
    _persist_references(db, paper.id, parsed.references)

    await db.flush()

    # Re-index in Qdrant
    try:
        from app.rag.pipeline import index_paper

        await index_paper(paper_id, db)
    except Exception as e:
        logger.warning("Qdrant re-indexing skipped for %s: %s", paper_id, e)

    return UploadResult(
        paper_id=paper_id,
        title=paper.title,
        status="parsed",
        message=f"Paper re-parsed successfully with {parser.name}.",
    )


# ---------------------------------------------------------------------------
# Query operations
# ---------------------------------------------------------------------------


async def get_paper(paper_id: str, db: AsyncSession) -> Paper | None:
    """Fetch a paper by its paper_id."""
    result = await db.execute(select(Paper).where(Paper.paper_id == paper_id))
    return result.scalar_one_or_none()


async def get_paper_detail(paper_id: str, db: AsyncSession) -> Paper | None:
    """Fetch a paper with all its sections and references."""
    result = await db.execute(
        select(Paper)
        .where(Paper.paper_id == paper_id)
        .options(
            selectinload(Paper.sections),
            selectinload(Paper.references),
        )
    )
    return result.scalar_one_or_none()


async def list_papers(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 50,
    status: str | None = None,
    search: str | None = None,
) -> tuple[list[Paper], int]:
    """
    List papers with pagination, optional status filter, and title search.
    Returns (papers, total_count).
    """
    query = select(Paper)
    count_query = select(func.count(Paper.id))

    if status:
        query = query.where(Paper.status == status)
        count_query = count_query.where(Paper.status == status)

    if search:
        query = query.where(Paper.title.ilike(f"%{search}%"))
        count_query = count_query.where(Paper.title.ilike(f"%{search}%"))

    query = query.order_by(Paper.created_at.desc()).offset(skip).limit(limit)

    result = await db.execute(query)
    papers = list(result.scalars().all())

    count_result = await db.execute(count_query)
    total = count_result.scalar_one()

    return papers, total


async def update_paper(
    paper_id: str,
    updates: PaperUpdate,
    db: AsyncSession,
) -> Paper | None:
    """Update paper metadata fields."""
    result = await db.execute(select(Paper).where(Paper.paper_id == paper_id))
    paper = result.scalar_one_or_none()
    if not paper:
        return None

    update_data = updates.model_dump(exclude_unset=True)
    for field_name, value in update_data.items():
        setattr(paper, field_name, value)

    await db.flush()
    return paper


async def delete_paper(paper_id: str, db: AsyncSession) -> bool:
    """Delete a paper and its associated file."""
    result = await db.execute(select(Paper).where(Paper.paper_id == paper_id))
    paper = result.scalar_one_or_none()
    if not paper:
        return False

    # Delete file from disk
    file_path = Path(paper.file_path)
    if file_path.exists():
        # Remove the paper directory
        paper_dir = file_path.parent
        try:
            shutil.rmtree(paper_dir)
        except Exception as e:
            logger.warning("Failed to delete file directory %s: %s", paper_dir, e)

    # Delete Qdrant vectors
    try:
        from app.rag.vector_store import QdrantVectorStore

        QdrantVectorStore().delete_paper_chunks(paper_id)
    except Exception as e:
        logger.warning("Failed to delete Qdrant vectors for %s: %s", paper_id, e)

    await db.delete(paper)
    await db.flush()
    return True


async def get_paper_structure(paper_id: str, db: AsyncSession) -> PaperStructure | None:
    """Get the hierarchical section tree for a paper."""
    paper = await get_paper_detail(paper_id, db)
    if not paper:
        return None

    # Build tree from flat sections
    section_tree = _build_section_tree(paper.sections)

    return PaperStructure(
        paper_id=paper.paper_id,
        title=paper.title,
        sections=section_tree,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _persist_sections(
    db: AsyncSession,
    paper_uuid: UUID,
    parsed_sections: list[ParsedSection],
    parent_id: UUID | None = None,
) -> None:
    """
    Persist parsed sections into the database while preserving hierarchy.

    Supports both nested `children` and flat lists ordered by `order_index`
    with `level` values (1, 2, 3, ...), linking each section to its nearest
    preceding ancestor of lower level.
    """
    # Stack of (level, section_uuid) for flat-list hierarchy reconstruction
    level_stack: list[tuple[int, UUID]] = []

    for ps in parsed_sections:
        section_id = uuid.uuid4()

        resolved_parent_id = parent_id
        if resolved_parent_id is None:
            # Pop any sections at the same or deeper level
            while level_stack and level_stack[-1][0] >= ps.level:
                level_stack.pop()
            if level_stack:
                resolved_parent_id = level_stack[-1][1]

        section = Section(
            id=section_id,
            paper_id=paper_uuid,
            parent_id=resolved_parent_id,
            heading=ps.heading,
            level=ps.level,
            section_number=ps.section_number,
            order_index=ps.order_index,
            page_start=ps.page_start,
            page_end=ps.page_end,
            content=ps.content,
            content_type=ps.content_type,
            content_metadata=ps.content_metadata,
        )
        db.add(section)

        if parent_id is None:
            level_stack.append((ps.level, section_id))

        if ps.children:
            _persist_sections(db, paper_uuid, ps.children, section_id)


def _persist_references(
    db: AsyncSession,
    paper_uuid: UUID,
    parsed_refs: list[ParsedReference],
) -> None:
    """Persist parsed references into the database."""
    for pr in parsed_refs:
        ref = Reference(
            paper_id=paper_uuid,
            ref_index=pr.ref_index,
            raw_text=pr.raw_text,
            title=pr.title,
            authors=pr.authors if pr.authors else None,
            year=pr.year,
            doi=pr.doi,
            venue=pr.venue,
        )
        db.add(ref)


def _build_section_tree(sections: list[Section]) -> list[SectionTree]:
    """
    Convert a flat list of Section ORM objects into a nested SectionTree.
    Uses parent_id relationships for tree construction.
    """
    # Build a mapping of id -> SectionTree
    nodes: dict[UUID, SectionTree] = {}
    roots: list[SectionTree] = []

    # Sort by order_index
    sorted_sections = sorted(sections, key=lambda s: s.order_index)

    for s in sorted_sections:
        node = SectionTree(
            id=s.id,
            paper_id=s.paper_id,
            parent_id=s.parent_id,
            heading=s.heading,
            level=s.level,
            section_number=s.section_number,
            order_index=s.order_index,
            page_start=s.page_start,
            page_end=s.page_end,
            content=s.content,
            content_type=s.content_type,
            content_metadata=s.content_metadata,
            created_at=s.created_at,
            children=[],
        )
        nodes[s.id] = node

    for s in sorted_sections:
        node = nodes[s.id]
        if s.parent_id and s.parent_id in nodes:
            nodes[s.parent_id].children.append(node)
        else:
            roots.append(node)

    return roots
