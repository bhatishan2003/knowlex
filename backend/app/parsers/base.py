"""
Abstract base class for document parsers.

All parsers must implement this interface so the ingestion service
can swap between Docling and PyMuPDF transparently.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParsedReference:
    """A single bibliographic reference extracted from the paper."""

    ref_index: int | None = None
    raw_text: str = ""
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str | None = None


@dataclass
class ParsedSection:
    """
    A document section preserving hierarchy.

    Attributes:
        heading:         The section heading text.
        level:           Depth in the heading hierarchy (1 = top-level).
        section_number:  Numbering string, e.g. "3.2".
        order_index:     Global index for maintaining reading order.
        page_start:      First page the section content appears on.
        page_end:        Last page the section content appears on.
        content:         Full text of the section body.
        content_type:    One of "text", "table", "equation", "figure_caption".
        content_metadata: Extra structured data (table HTML, LaTeX, etc.).
        children:        Nested sub-sections.
    """

    heading: str = ""
    level: int = 1
    section_number: str | None = None
    order_index: int = 0
    page_start: int | None = None
    page_end: int | None = None
    content: str = ""
    content_type: str = "text"
    content_metadata: dict | None = None
    children: list["ParsedSection"] = field(default_factory=list)


@dataclass
class ParsedPaper:
    """Complete parsed output from a research paper."""

    title: str = ""
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    page_count: int = 0
    sections: list[ParsedSection] = field(default_factory=list)
    references: list[ParsedReference] = field(default_factory=list)
    raw_text: str = ""


class BaseParser(ABC):
    """Interface that all document parsers must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable parser name."""
        ...

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedPaper:
        """
        Parse a PDF file and return structured output.

        Args:
            file_path: Path to the PDF file on disk.

        Returns:
            A ParsedPaper containing all extracted content.

        Raises:
            ParsingError: If the document cannot be parsed.
        """
        ...


class ParsingError(Exception):
    """Raised when a parser fails to process a document."""

    def __init__(self, message: str, parser_name: str = "unknown"):
        self.parser_name = parser_name
        super().__init__(f"[{parser_name}] {message}")
