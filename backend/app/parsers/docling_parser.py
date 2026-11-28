"""
Docling-based PDF parser (PRIMARY).

Uses IBM's Docling library for deep layout analysis and structured extraction
of research papers, including tables, equations, and hierarchical sections.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.core.logging import get_logger
from app.parsers.base import (
    BaseParser,
    ParsedPaper,
    ParsedReference,
    ParsedSection,
    ParsingError,
)

logger = get_logger("parsers.docling_parser")


class DoclingParser(BaseParser):
    """Primary parser using the Docling library."""

    _converter = None  # Lazy singleton — model loading is expensive

    @property
    def name(self) -> str:
        return "docling"

    @classmethod
    def _get_converter(cls):
        """Lazily initialise the Docling DocumentConverter (singleton)."""
        if cls._converter is None:
            try:
                from docling.document_converter import DocumentConverter

                cls._converter = DocumentConverter()
                logger.info("Docling DocumentConverter initialized successfully.")
            except ImportError:
                raise ParsingError(
                    "Docling is not installed. Install it with: pip install docling",
                    parser_name="docling",
                )
            except Exception as e:
                raise ParsingError(
                    f"Failed to initialize Docling: {e}",
                    parser_name="docling",
                )
        return cls._converter

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, file_path: Path) -> ParsedPaper:
        """Parse a PDF using Docling and return a ParsedPaper."""
        logger.info("Parsing with Docling: %s", file_path.name)

        try:
            converter = self._get_converter()
            result = converter.convert(str(file_path))
            doc = result.document
        except ParsingError:
            raise
        except Exception as e:
            raise ParsingError(f"Docling conversion failed: {e}", parser_name=self.name)

        return self._build_parsed_paper(doc, file_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_parsed_paper(self, doc, file_path: Path) -> ParsedPaper:
        """Transform a Docling document object into our canonical ParsedPaper."""
        # Export full markdown for raw text
        try:
            raw_md = doc.export_to_markdown()
        except Exception:
            raw_md = ""

        paper = ParsedPaper(raw_text=raw_md)

        # --- Metadata extraction ---
        self._extract_metadata(doc, paper)

        # --- Page count ---
        try:
            if hasattr(doc, "pages") and doc.pages:
                paper.page_count = len(doc.pages)
        except Exception:
            pass

        # --- Hierarchical sections ---
        paper.sections = self._extract_sections(doc)

        # --- References ---
        paper.references = self._extract_references(doc, raw_md)

        # Fallback: if we got no title from metadata, try the first heading
        if not paper.title and paper.sections:
            paper.title = paper.sections[0].heading

        logger.info(
            "Docling extracted: title=%r, authors=%d, sections=%d, refs=%d, pages=%d",
            paper.title,
            len(paper.authors),
            len(paper.sections),
            len(paper.references),
            paper.page_count,
        )
        return paper

    # ----- metadata -----

    def _extract_metadata(self, doc, paper: ParsedPaper) -> None:
        """Pull metadata fields from the Docling document."""
        # Title
        try:
            if hasattr(doc, "title") and doc.title:
                paper.title = str(doc.title).strip()
        except Exception:
            pass

        # Authors
        try:
            if hasattr(doc, "authors") and doc.authors:
                paper.authors = [str(a).strip() for a in doc.authors if str(a).strip()]
        except Exception:
            pass

        # Description / Abstract
        try:
            if hasattr(doc, "description") and doc.description:
                paper.abstract = str(doc.description).strip()
        except Exception:
            pass

        # Keywords
        try:
            if hasattr(doc, "keywords") and doc.keywords:
                paper.keywords = [str(k).strip() for k in doc.keywords if str(k).strip()]
        except Exception:
            pass

        # Year from date
        try:
            if hasattr(doc, "date") and doc.date:
                match = re.search(r"(\d{4})", str(doc.date))
                if match:
                    paper.year = int(match.group(1))
        except Exception:
            pass

    # ----- sections -----

    def _extract_sections(self, doc) -> list[ParsedSection]:
        """
        Walk the Docling document body to build a flat-then-hierarchical
        section list preserving reading order and page numbers.
        """
        sections: list[ParsedSection] = []
        order = 0

        try:
            # Docling exposes doc.body or doc.children or we iterate items
            items = self._get_document_items(doc)
            if not items:
                # Fallback: parse from markdown
                return self._sections_from_markdown(doc)

            current_sections: dict[int, ParsedSection] = {}  # level -> current section

            for item in items:
                item_type = self._get_item_type(item)
                text = self._get_item_text(item)
                page = self._get_item_page(item)

                if not text and item_type == "text":
                    continue

                if item_type in ("heading", "title", "subtitle"):
                    level = self._get_heading_level(item, item_type)
                    section = ParsedSection(
                        heading=text,
                        level=level,
                        section_number=self._extract_section_number(text),
                        order_index=order,
                        page_start=page,
                        page_end=page,
                        content="",
                        content_type="text",
                    )
                    current_sections[level] = section
                    # Clear deeper levels
                    for deeper in list(current_sections.keys()):
                        if deeper > level:
                            del current_sections[deeper]
                    sections.append(section)
                    order += 1

                elif item_type == "table":
                    section = ParsedSection(
                        heading=f"Table (page {page or '?'})",
                        level=max((s.level for s in sections), default=0) + 1 if sections else 2,
                        order_index=order,
                        page_start=page,
                        page_end=page,
                        content=text,
                        content_type="table",
                        content_metadata=self._extract_table_metadata(item),
                    )
                    sections.append(section)
                    order += 1

                elif item_type == "equation":
                    section = ParsedSection(
                        heading=f"Equation (page {page or '?'})",
                        level=max((s.level for s in sections), default=0) + 1 if sections else 2,
                        order_index=order,
                        page_start=page,
                        page_end=page,
                        content=text,
                        content_type="equation",
                    )
                    sections.append(section)
                    order += 1

                else:
                    # Regular text paragraph — append to current deepest section
                    if current_sections:
                        deepest_level = max(current_sections.keys())
                        sec = current_sections[deepest_level]
                        if sec.content:
                            sec.content += "\n\n" + text
                        else:
                            sec.content = text
                        if sec.content_metadata is None:
                            sec.content_metadata = {"paragraphs": []}
                        sec.content_metadata.setdefault("paragraphs", []).append(
                            {"text": text, "page": page}
                        )
                        if page and sec.page_end:
                            sec.page_end = max(sec.page_end, page)
                        elif page:
                            sec.page_end = page
                    else:
                        # Text before any heading — create an implicit section
                        section = ParsedSection(
                            heading="(Preamble)",
                            level=0,
                            order_index=order,
                            page_start=page,
                            page_end=page,
                            content=text,
                            content_type="text",
                            content_metadata={"paragraphs": [{"text": text, "page": page}]},
                        )
                        sections.append(section)
                        current_sections[0] = section
                        order += 1

        except Exception as e:
            logger.warning("Section extraction via items failed: %s — falling back to markdown", e)
            return self._sections_from_markdown(doc)

        return sections

    def _get_document_items(self, doc) -> list:
        """Get iterable items from a Docling document, trying multiple access patterns."""
        # Try different Docling API versions
        for attr in ("body", "children", "main_text", "content"):
            items = getattr(doc, attr, None)
            if items:
                return list(items) if not isinstance(items, list) else items

        # Try iterate_items method
        if hasattr(doc, "iterate_items"):
            try:
                return list(doc.iterate_items())
            except Exception:
                pass

        return []

    def _get_item_type(self, item) -> str:
        """Determine the type/label of a document item."""
        for attr in ("label", "type", "obj_type", "content_type"):
            val = getattr(item, attr, None)
            if val:
                val_str = str(val).lower()
                if "head" in val_str or "title" in val_str:
                    return "heading"
                if "table" in val_str:
                    return "table"
                if "equation" in val_str or "formula" in val_str:
                    return "equation"
                if "caption" in val_str:
                    return "figure_caption"
                return "text"
        return "text"

    def _get_item_text(self, item) -> str:
        """Extract text content from a document item."""
        for attr in ("text", "content", "value"):
            val = getattr(item, attr, None)
            if val and isinstance(val, str):
                return val.strip()
        # For items that are just strings
        if isinstance(item, str):
            return item.strip()
        return str(item).strip() if item else ""

    def _get_item_page(self, item) -> int | None:
        """Get the page number from an item's provenance."""
        try:
            if hasattr(item, "prov") and item.prov:
                provs = item.prov if isinstance(item.prov, list) else [item.prov]
                for p in provs:
                    if hasattr(p, "page_no"):
                        return int(p.page_no)
                    if hasattr(p, "page"):
                        return int(p.page)
        except Exception:
            pass
        try:
            if hasattr(item, "page"):
                return int(item.page)
        except Exception:
            pass
        return None

    def _get_heading_level(self, item, item_type: str) -> int:
        """Determine heading depth."""
        # Try level attribute
        if hasattr(item, "level"):
            try:
                return int(item.level)
            except (ValueError, TypeError):
                pass
        # Try label for section-header-N pattern
        label = str(getattr(item, "label", ""))
        match = re.search(r"(\d+)", label)
        if match:
            return int(match.group(1))
        # Title = level 1, subtitle = level 2
        if item_type == "title":
            return 1
        return 1

    def _extract_section_number(self, heading: str) -> str | None:
        """Extract a leading section number like '1' or '3.2' from a heading."""
        match = re.match(r"^(\d+(?:\.\d+)*)\.?\s", heading)
        return match.group(1) if match else None

    def _extract_table_metadata(self, item) -> dict | None:
        """Extract structured table data if available."""
        try:
            if hasattr(item, "data"):
                data = item.data
                if hasattr(data, "to_dict"):
                    return {"table_data": data.to_dict()}
                return {"table_data": str(data)}
            if hasattr(item, "export_to_html"):
                return {"table_html": item.export_to_html()}
        except Exception:
            pass
        return None

    # ----- Markdown fallback -----

    def _sections_from_markdown(self, doc) -> list[ParsedSection]:
        """
        Fallback: parse sections from the Markdown export.
        This always works but loses page-number provenance.
        """
        try:
            md = doc.export_to_markdown()
        except Exception:
            return []

        sections: list[ParsedSection] = []
        order = 0
        current: ParsedSection | None = None

        for line in md.split("\n"):
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                current = ParsedSection(
                    heading=heading_text,
                    level=level,
                    section_number=self._extract_section_number(heading_text),
                    order_index=order,
                    content="",
                    content_type="text",
                )
                sections.append(current)
                order += 1
            elif current is not None:
                if line.strip():
                    if current.content:
                        current.content += "\n" + line
                    else:
                        current.content = line

        return sections

    # ----- references -----

    def _extract_references(self, doc, raw_md: str) -> list[ParsedReference]:
        """Extract bibliography references from the Docling document."""
        refs: list[ParsedReference] = []

        # Try the Docling references attribute
        try:
            if hasattr(doc, "references") and doc.references:
                for idx, ref in enumerate(doc.references):
                    text = str(ref.text if hasattr(ref, "text") else ref)
                    parsed_ref = self._parse_reference_text(text, idx + 1)
                    refs.append(parsed_ref)
                if refs:
                    return refs
        except Exception:
            pass

        # Fallback: extract from the references section in markdown
        refs = self._references_from_markdown(raw_md)
        return refs

    def _references_from_markdown(self, md: str) -> list[ParsedReference]:
        """Parse references from the markdown text by finding the References section."""
        refs: list[ParsedReference] = []
        in_refs = False
        ref_idx = 0

        for line in md.split("\n"):
            if re.match(r"^#{1,3}\s+references", line, re.IGNORECASE):
                in_refs = True
                continue
            if in_refs:
                # Another top-level heading means end of references
                if re.match(r"^#{1,2}\s+", line) and not re.match(
                    r"^#{1,3}\s+references", line, re.IGNORECASE
                ):
                    break
                stripped = line.strip()
                if stripped and len(stripped) > 10:
                    # Remove leading [N] or N.
                    cleaned = re.sub(r"^\[?\d+\]?\s*\.?\s*", "", stripped)
                    if cleaned:
                        ref_idx += 1
                        refs.append(self._parse_reference_text(cleaned, ref_idx))

        return refs

    def _parse_reference_text(self, text: str, index: int) -> ParsedReference:
        """Best-effort parsing of a single reference string."""
        ref = ParsedReference(ref_index=index, raw_text=text)

        # Try to extract year
        year_match = re.search(r"\b(19|20)\d{2}\b", text)
        if year_match:
            ref.year = int(year_match.group(0))

        # Try to extract DOI
        doi_match = re.search(r"(10\.\d{4,}/[^\s,]+)", text)
        if doi_match:
            ref.doi = doi_match.group(1).rstrip(".")

        return ref
