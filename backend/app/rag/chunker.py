"""
Structure-Aware Document Chunker.

Splits parsed research papers into overlapping chunks while preserving:
- Hierarchical section path (e.g. "3. Model Architecture > 3.2 Attention")
- Section number, heading, and content type (text, table, equation)
- Exact page numbers from per-paragraph provenance metadata
- Paper metadata (paper_id, title, authors, year) for citations
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from app.models.paper import Paper, Section


@dataclass
class DocumentChunk:
    """A single chunk ready for embedding and Qdrant indexing."""

    chunk_id: str
    paper_id: str
    paper_title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    section_heading: str = ""
    section_path: str = ""
    section_number: str | None = None
    content_type: str = "text"
    page_start: int | None = None
    page_end: int | None = None
    chunk_index: int = 0
    text: str = ""


def _deterministic_chunk_id(paper_id: str, section_order: int, chunk_idx: int) -> str:
    """Generate a deterministic UUID5 string for idempotent Qdrant upserts."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"knowlex:{paper_id}:{section_order}:{chunk_idx}"))


def _build_section_paths(sections: list[Section]) -> dict[uuid.UUID, str]:
    """Map each Section.id to its full breadcrumb path (e.g. '3. Model Architecture > 3.2 Attention')."""
    by_id = {s.id: s for s in sections}
    paths: dict[uuid.UUID, str] = {}

    for sec in sections:
        chain: list[str] = []
        curr: Section | None = sec
        seen: set[uuid.UUID] = set()
        while curr is not None and curr.id not in seen:
            seen.add(curr.id)
            if curr.heading:
                chain.append(curr.heading)
            curr = by_id.get(curr.parent_id) if curr.parent_id else None
        paths[sec.id] = " > ".join(reversed(chain)) if chain else sec.heading

    return paths


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks of roughly `chunk_size` chars with `chunk_overlap` overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_min = max(1, chunk_size - chunk_overlap)

    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking on paragraph, sentence, or whitespace boundary
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + step_min // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def chunk_paper(
    paper: Paper,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """
    Convert a Paper (with loaded `sections`) into structure-aware DocumentChunks.

    Also indexes the paper's abstract as a dedicated chunk if present.
    """
    chunks: list[DocumentChunk] = []
    global_idx = 0

    # 1. Index abstract as chunk 0 if present
    if paper.abstract and paper.abstract.strip():
        for piece in _split_text_with_overlap(paper.abstract, chunk_size, chunk_overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=_deterministic_chunk_id(paper.paper_id, -1, global_idx),
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    authors=list(paper.authors or []),
                    year=paper.year,
                    section_heading="Abstract",
                    section_path="Abstract",
                    section_number=None,
                    content_type="text",
                    page_start=1,
                    page_end=1,
                    chunk_index=global_idx,
                    text=piece,
                )
            )
            global_idx += 1

    sections = sorted(paper.sections or [], key=lambda s: s.order_index)
    section_paths = _build_section_paths(sections)

    # 2. Index each section, preserving per-paragraph page provenance when available
    for sec in sections:
        sec_path = section_paths.get(sec.id, sec.heading)
        meta = sec.content_metadata or {}
        paragraphs = meta.get("paragraphs") if isinstance(meta, dict) else None

        if paragraphs and isinstance(paragraphs, list):
            # Group adjacent paragraphs up to chunk_size while tracking exact page span
            buf_texts: list[str] = []
            buf_pages: list[int] = []
            buf_len = 0

            def _flush_buffer(sec=sec, sec_path=sec_path) -> None:
                nonlocal global_idx, buf_texts, buf_pages, buf_len
                if not buf_texts:
                    return
                joined = "\n\n".join(buf_texts)
                p_start = min(buf_pages) if buf_pages else sec.page_start
                p_end = max(buf_pages) if buf_pages else sec.page_end
                for piece in _split_text_with_overlap(joined, chunk_size, chunk_overlap):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=_deterministic_chunk_id(
                                paper.paper_id, sec.order_index, global_idx
                            ),
                            paper_id=paper.paper_id,
                            paper_title=paper.title,
                            authors=list(paper.authors or []),
                            year=paper.year,
                            section_heading=sec.heading,
                            section_path=sec_path,
                            section_number=sec.section_number,
                            content_type=sec.content_type,
                            page_start=p_start,
                            page_end=p_end,
                            chunk_index=global_idx,
                            text=piece,
                        )
                    )
                    global_idx += 1
                buf_texts = []
                buf_pages = []
                buf_len = 0

            for para in paragraphs:
                p_text = (para.get("text") or "").strip()
                p_page = para.get("page")
                if not p_text:
                    continue
                if buf_len + len(p_text) > chunk_size and buf_texts:
                    _flush_buffer()
                buf_texts.append(p_text)
                if isinstance(p_page, int):
                    buf_pages.append(p_page)
                buf_len += len(p_text) + 2

            _flush_buffer()
        else:
            # Fallback to section.content (e.g. tables, equations, or legacy sections)
            content = (sec.content or "").strip()
            if not content:
                continue
            for piece in _split_text_with_overlap(content, chunk_size, chunk_overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=_deterministic_chunk_id(
                            paper.paper_id, sec.order_index, global_idx
                        ),
                        paper_id=paper.paper_id,
                        paper_title=paper.title,
                        authors=list(paper.authors or []),
                        year=paper.year,
                        section_heading=sec.heading,
                        section_path=sec_path,
                        section_number=sec.section_number,
                        content_type=sec.content_type,
                        page_start=sec.page_start,
                        page_end=sec.page_end,
                        chunk_index=global_idx,
                        text=piece,
                    )
                )
                global_idx += 1

    return chunks
