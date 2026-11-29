"""
Unit tests for the DoclingParser (with mocked DocumentConverter).
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.parsers.base import ParsedPaper
from app.parsers.docling_parser import DoclingParser


def _make_item(label: str, text: str, page_no: int | None = None, level: int | None = None):
    prov = [SimpleNamespace(page_no=page_no)] if page_no is not None else []
    item = SimpleNamespace(label=label, text=text, prov=prov)
    if level is not None:
        item.level = level
    return item


class TestDoclingParser:
    def test_parser_name(self):
        parser = DoclingParser()
        assert parser.name == "docling"

    def test_build_parsed_paper_preserves_hierarchy_and_metadata(self):
        items = [
            _make_item("section_header", "1. Introduction", page_no=1, level=1),
            _make_item("text", "Transformers replace recurrence with attention.", page_no=1),
            _make_item("section_header", "3. Model Architecture", page_no=2, level=1),
            _make_item("section_header", "3.2 Attention", page_no=3, level=2),
            _make_item(
                "text", "An attention function maps a query and key-value pairs.", page_no=3
            ),
            _make_item("table", "| Layer | Complexity |\n| Self-Attention | O(n^2 d) |", page_no=4),
            _make_item("formula", "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V", page_no=4),
        ]

        mock_doc = SimpleNamespace(
            title="Attention Is All You Need",
            authors=["Ashish Vaswani", "Noam Shazeer"],
            description="We propose a new simple network architecture, the Transformer.",
            keywords=["Transformers", "Attention"],
            date="2017-06-12",
            pages=[1, 2, 3, 4, 5],
            body=items,
            references=[
                SimpleNamespace(
                    text="Dzmitry Bahdanau et al. Neural machine translation. 2014. 10.48550/arXiv.1409.0473."
                )
            ],
            export_to_markdown=lambda: "# Attention Is All You Need\n...",
        )

        parser = DoclingParser()
        parsed = parser._build_parsed_paper(mock_doc, Path("attention.pdf"))

        assert isinstance(parsed, ParsedPaper)
        assert parsed.title == "Attention Is All You Need"
        assert parsed.authors == ["Ashish Vaswani", "Noam Shazeer"]
        assert parsed.year == 2017
        assert parsed.keywords == ["Transformers", "Attention"]
        assert parsed.page_count == 5

        # Sections: Intro, Model Architecture, Attention, Table, Equation
        assert len(parsed.sections) == 5
        assert parsed.sections[0].heading == "1. Introduction"
        assert parsed.sections[0].section_number == "1"
        assert parsed.sections[0].page_start == 1
        assert "Transformers replace recurrence" in parsed.sections[0].content
        assert parsed.sections[0].content_metadata["paragraphs"][0]["page"] == 1

        assert parsed.sections[2].heading == "3.2 Attention"
        assert parsed.sections[2].level == 2
        assert parsed.sections[2].section_number == "3.2"
        assert parsed.sections[2].page_start == 3

        assert parsed.sections[3].content_type == "table"
        assert parsed.sections[4].content_type == "equation"

        # References
        assert len(parsed.references) == 1
        assert parsed.references[0].year == 2014
        assert parsed.references[0].doi == "10.48550/arXiv.1409.0473"

    def test_parse_uses_converter_singleton(self, tmp_path: Path, monkeypatch):
        pdf = tmp_path / "dummy.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%%EOF")

        mock_doc = SimpleNamespace(
            title="Mock Title",
            authors=[],
            description="",
            keywords=[],
            date=None,
            pages=[1],
            body=[],
            references=[],
            export_to_markdown=lambda: "# 1. Intro\nHello world",
        )
        mock_converter = MagicMock()
        mock_converter.convert.return_value = SimpleNamespace(document=mock_doc)

        monkeypatch.setattr(
            DoclingParser, "_get_converter", classmethod(lambda cls: mock_converter)
        )

        parser = DoclingParser()
        result = parser.parse(pdf)

        assert result.title == "Mock Title"
        assert len(result.sections) == 1
        assert result.sections[0].heading == "1. Intro"
