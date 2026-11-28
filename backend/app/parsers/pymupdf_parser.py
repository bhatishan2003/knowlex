"""
PyMuPDF (fitz)-based PDF parser (FALLBACK).

Provides a lighter-weight extraction when Docling is unavailable or fails.
Uses heuristics on font sizes and positions to identify headings and structure.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz

from app.core.logging import get_logger
from app.parsers.base import (
    BaseParser,
    ParsedPaper,
    ParsedReference,
    ParsedSection,
    ParsingError,
)

logger = get_logger("parsers.pymupdf_parser")


class PyMuPDFParser(BaseParser):
    """Fallback parser using PyMuPDF for PDF text extraction."""

    @property
    def name(self) -> str:
        return "pymupdf"

    def parse(self, file_path: Path) -> ParsedPaper:
        """Parse a PDF using PyMuPDF."""
        logger.info("Parsing with PyMuPDF: %s", file_path.name)

        # Validate PDF header before opening
        try:
            with open(file_path, "rb") as f:
                header = f.read(5)
            if header != b"%PDF-":
                raise ParsingError(
                    f"File is not a valid PDF (header: {header!r})",
                    parser_name=self.name,
                )
        except ParsingError:
            raise
        except FileNotFoundError:
            raise ParsingError(f"File not found: {file_path}", parser_name=self.name)

        try:
            doc = fitz.open(str(file_path))
        except Exception as e:
            raise ParsingError(f"Failed to open PDF: {e}", parser_name=self.name)

        try:
            return self._build_parsed_paper(doc)
        except Exception as e:
            raise ParsingError(f"PyMuPDF extraction failed: {e}", parser_name=self.name)
        finally:
            doc.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_parsed_paper(self, doc: fitz.Document) -> ParsedPaper:
        paper = ParsedPaper(page_count=len(doc))

        # Collect all text blocks with their font info for heading detection
        all_blocks = self._collect_blocks(doc)

        # Extract metadata from first page
        self._extract_metadata(doc, all_blocks, paper)

        # Build sections from heading detection
        paper.sections = self._build_sections(all_blocks)

        # Extract references section
        paper.references = self._extract_references(all_blocks)

        # Raw text
        paper.raw_text = "\n\n".join(
            doc[page_num].get_text("text") for page_num in range(len(doc))
        )

        logger.info(
            "PyMuPDF extracted: title=%r, authors=%d, sections=%d, refs=%d, pages=%d",
            paper.title,
            len(paper.authors),
            len(paper.sections),
            len(paper.references),
            paper.page_count,
        )
        return paper

    def _collect_blocks(self, doc: fitz.Document) -> list[dict]:
        """
        Collect text blocks from every page with font-size and position metadata.
        Each block: {text, page, font_size, y0, x0, is_bold, block_type}
        """
        blocks = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:  # Skip image blocks
                    continue

                block_texts = []
                max_font_size = 0.0
                is_bold = False
                y0 = block.get("bbox", [0, 0, 0, 0])[1]
                x0 = block.get("bbox", [0, 0, 0, 0])[0]

                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            block_texts.append(text)
                            size = span.get("size", 0)
                            if size > max_font_size:
                                max_font_size = size
                            font_name = span.get("font", "").lower()
                            if "bold" in font_name or "black" in font_name:
                                is_bold = True

                full_text = " ".join(block_texts).strip()
                if full_text:
                    blocks.append({
                        "text": full_text,
                        "page": page_num + 1,  # 1-indexed
                        "font_size": max_font_size,
                        "y0": y0,
                        "x0": x0,
                        "is_bold": is_bold,
                    })

        return blocks

    def _extract_metadata(
        self, doc: fitz.Document, blocks: list[dict], paper: ParsedPaper
    ) -> None:
        """Extract title, authors, abstract from the first page blocks."""
        if not blocks:
            return

        # PDF metadata
        meta = doc.metadata or {}
        if meta.get("title"):
            paper.title = meta["title"].strip()
        if meta.get("author"):
            paper.authors = [a.strip() for a in meta["author"].split(",") if a.strip()]
        if meta.get("keywords"):
            paper.keywords = [k.strip() for k in meta["keywords"].split(",") if k.strip()]

        # Heuristic: title is usually the largest font on page 1
        first_page_blocks = [b for b in blocks if b["page"] == 1]
        if first_page_blocks:
            sorted_by_size = sorted(first_page_blocks, key=lambda b: b["font_size"], reverse=True)
            if not paper.title and sorted_by_size:
                paper.title = sorted_by_size[0]["text"]

            # Look for "Abstract" section on first page
            for i, block in enumerate(first_page_blocks):
                if re.match(r"^abstract\b", block["text"], re.IGNORECASE):
                    # Next block(s) are the abstract text
                    abstract_parts = []
                    for j in range(i + 1, len(first_page_blocks)):
                        next_text = first_page_blocks[j]["text"]
                        # Stop at the next heading-like block
                        if self._is_heading_candidate(first_page_blocks[j], first_page_blocks):
                            break
                        abstract_parts.append(next_text)
                    paper.abstract = " ".join(abstract_parts)
                    break

        # Try to extract year from metadata or text
        if meta.get("creationDate"):
            year_match = re.search(r"(20\d{2}|19\d{2})", meta["creationDate"])
            if year_match:
                paper.year = int(year_match.group(1))

    def _is_heading_candidate(self, block: dict, all_blocks: list[dict]) -> bool:
        """Heuristic: determine if a block looks like a section heading."""
        text = block["text"]

        # Short, bold text
        if block["is_bold"] and len(text) < 150:
            return True

        # Numbered heading pattern: "1. Introduction", "3.2 Attention"
        if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", text):
            return True

        # All-caps short text
        if text == text.upper() and 3 < len(text) < 100:
            return True

        # Larger font than body text
        if all_blocks:
            body_sizes = [b["font_size"] for b in all_blocks if len(b["text"]) > 100]
            if body_sizes:
                avg_body = sum(body_sizes) / len(body_sizes)
                if block["font_size"] > avg_body * 1.15:
                    return True

        return False

    def _build_sections(self, blocks: list[dict]) -> list[ParsedSection]:
        """Build structured sections from text blocks using heading detection."""
        sections: list[ParsedSection] = []
        current_section: ParsedSection | None = None
        order = 0

        # Determine average body font size for heading detection
        body_sizes = [b["font_size"] for b in blocks if len(b["text"]) > 100]
        avg_body_size = sum(body_sizes) / len(body_sizes) if body_sizes else 10.0

        for block in blocks:
            text = block["text"]
            page = block["page"]

            if self._is_heading_candidate(block, blocks):
                # Determine heading level
                level = self._determine_level(text, block["font_size"], avg_body_size)

                current_section = ParsedSection(
                    heading=text.strip(),
                    level=level,
                    section_number=self._extract_section_number(text),
                    order_index=order,
                    page_start=page,
                    page_end=page,
                    content="",
                    content_type="text",
                )
                sections.append(current_section)
                order += 1
            else:
                # Regular content — append to current section
                if current_section:
                    if current_section.content:
                        current_section.content += "\n\n" + text
                    else:
                        current_section.content = text
                    if current_section.content_metadata is None:
                        current_section.content_metadata = {"paragraphs": []}
                    current_section.content_metadata.setdefault("paragraphs", []).append(
                        {"text": text, "page": page}
                    )
                    current_section.page_end = page
                else:
                    # Pre-heading content
                    current_section = ParsedSection(
                        heading="(Preamble)",
                        level=0,
                        order_index=order,
                        page_start=page,
                        page_end=page,
                        content=text,
                        content_type="text",
                        content_metadata={"paragraphs": [{"text": text, "page": page}]},
                    )
                    sections.append(current_section)
                    order += 1

        return sections

    def _determine_level(self, text: str, font_size: float, avg_body_size: float) -> int:
        """Determine heading level based on font size and numbering."""
        # Check for numbered sections
        match = re.match(r"^(\d+(?:\.\d+)*)", text)
        if match:
            parts = match.group(1).split(".")
            return len(parts)

        # Font-size based heuristic
        if font_size > avg_body_size * 1.5:
            return 1
        if font_size > avg_body_size * 1.2:
            return 2
        return 3

    def _extract_section_number(self, heading: str) -> str | None:
        """Extract leading section number."""
        match = re.match(r"^(\d+(?:\.\d+)*)\.?\s", heading)
        return match.group(1) if match else None

    def _extract_references(self, blocks: list[dict]) -> list[ParsedReference]:
        """Extract references section by finding the 'References' heading."""
        refs: list[ParsedReference] = []
        in_refs = False
        ref_idx = 0

        for block in blocks:
            text = block["text"]

            if re.match(r"^references?\s*$", text, re.IGNORECASE):
                in_refs = True
                continue

            if in_refs:
                # Stop at next major heading
                if (
                    block["is_bold"]
                    and len(text) < 60
                    and not re.match(r"^\[?\d+\]", text)
                ):
                    heading_check = text.lower().strip()
                    if heading_check not in ("references", "bibliography"):
                        break

                stripped = text.strip()
                if stripped and len(stripped) > 15:
                    ref_idx += 1
                    ref = ParsedReference(
                        ref_index=ref_idx,
                        raw_text=stripped,
                    )
                    # Extract year
                    year_match = re.search(r"\b(19|20)\d{2}\b", stripped)
                    if year_match:
                        ref.year = int(year_match.group(0))
                    # Extract DOI
                    doi_match = re.search(r"(10\.\d{4,}/[^\s,]+)", stripped)
                    if doi_match:
                        ref.doi = doi_match.group(1).rstrip(".")
                    refs.append(ref)

        return refs
