"""
Unit tests for the PyMuPDF parser.
"""

from pathlib import Path

import pytest

from app.parsers.pymupdf_parser import PyMuPDFParser
from app.parsers.base import ParsedPaper, ParsingError


class TestPyMuPDFParser:
    """Tests for the PyMuPDF fallback parser."""

    def setup_method(self):
        self.parser = PyMuPDFParser()

    def test_parser_name(self):
        assert self.parser.name == "pymupdf"

    def test_parse_valid_pdf(self, sample_pdf_path: Path):
        """Test parsing a minimal valid PDF."""
        result = self.parser.parse(sample_pdf_path)
        assert isinstance(result, ParsedPaper)
        assert result.page_count >= 1

    def test_parse_nonexistent_file(self, tmp_path: Path):
        """Test that parsing a non-existent file raises ParsingError."""
        fake_path = tmp_path / "nonexistent.pdf"
        with pytest.raises(ParsingError):
            self.parser.parse(fake_path)

    def test_parse_invalid_file(self, non_pdf_file: Path):
        """Test that parsing a non-PDF file raises ParsingError."""
        with pytest.raises(ParsingError):
            self.parser.parse(non_pdf_file)

    def test_parsed_paper_has_raw_text(self, sample_pdf_path: Path):
        """Test that raw text is extracted."""
        result = self.parser.parse(sample_pdf_path)
        # Our minimal test PDF should have some text
        assert isinstance(result.raw_text, str)

    def test_sections_are_list(self, sample_pdf_path: Path):
        """Test that sections is always a list."""
        result = self.parser.parse(sample_pdf_path)
        assert isinstance(result.sections, list)

    def test_references_are_list(self, sample_pdf_path: Path):
        """Test that references is always a list."""
        result = self.parser.parse(sample_pdf_path)
        assert isinstance(result.references, list)
