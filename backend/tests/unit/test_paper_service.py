"""
Unit tests for paper_service (hierarchy reconstruction, upload pipeline, fallback, dedup).
"""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.models.paper import Paper, Section
from app.parsers.base import ParsedPaper, ParsedReference, ParsedSection, ParsingError
from app.services import paper_service
from fastapi import UploadFile


class TestSectionHierarchy:
    """Verify flat ParsedSection lists become properly nested trees."""

    def test_persist_and_build_section_tree(self):
        paper_uuid = uuid4()
        now = datetime.now(timezone.utc)

        parsed_sections = [
            ParsedSection(
                heading="1. Introduction",
                level=1,
                section_number="1",
                order_index=0,
                page_start=1,
                page_end=1,
                content="Intro text.",
                content_metadata={"paragraphs": [{"text": "Intro text.", "page": 1}]},
            ),
            ParsedSection(
                heading="3. Model Architecture",
                level=1,
                section_number="3",
                order_index=1,
                page_start=2,
                page_end=5,
                content="",
            ),
            ParsedSection(
                heading="3.1 Encoder and Decoder Stacks",
                level=2,
                section_number="3.1",
                order_index=2,
                page_start=2,
                page_end=3,
                content="Encoder details.",
            ),
            ParsedSection(
                heading="3.2 Attention",
                level=2,
                section_number="3.2",
                order_index=3,
                page_start=3,
                page_end=4,
                content="Attention overview.",
            ),
            ParsedSection(
                heading="3.2.1 Scaled Dot-Product Attention",
                level=3,
                section_number="3.2.1",
                order_index=4,
                page_start=4,
                page_end=4,
                content="Q, K, V.",
            ),
            ParsedSection(
                heading="4. Experiments",
                level=1,
                section_number="4",
                order_index=5,
                page_start=5,
                page_end=7,
                content="Results.",
            ),
        ]

        added_objects: list[Section] = []
        mock_db = MagicMock()
        mock_db.add.side_effect = lambda obj: added_objects.append(obj)

        paper_service._persist_sections(mock_db, paper_uuid, parsed_sections)

        assert len(added_objects) == 6
        for sec in added_objects:
            sec.created_at = now

        tree = paper_service._build_section_tree(added_objects)

        # Top level: 1. Introduction, 3. Model Architecture, 4. Experiments
        assert len(tree) == 3
        assert [s.heading for s in tree] == [
            "1. Introduction",
            "3. Model Architecture",
            "4. Experiments",
        ]

        # Under 3. Model Architecture: 3.1 and 3.2
        arch = tree[1]
        assert len(arch.children) == 2
        assert [c.heading for c in arch.children] == [
            "3.1 Encoder and Decoder Stacks",
            "3.2 Attention",
        ]

        # Under 3.2 Attention: 3.2.1
        attn = arch.children[1]
        assert len(attn.children) == 1
        assert attn.children[0].heading == "3.2.1 Scaled Dot-Product Attention"
        assert attn.children[0].page_start == 4


class TestUploadAndIngest:
    """Tests for upload_and_ingest_paper and batch_upload_papers."""

    @staticmethod
    def _make_upload_file(
        filename: str, content: bytes, content_type: str = "application/pdf"
    ) -> UploadFile:
        return UploadFile(
            file=BytesIO(content),
            filename=filename,
            headers={"content-type": content_type},
        )

    @staticmethod
    def _mock_db(existing_paper=None):
        db = AsyncMock()
        result = MagicMock()
        result.scalar_one_or_none.return_value = existing_paper
        db.execute.return_value = result
        db.add = MagicMock()
        db.flush = AsyncMock()
        return db

    async def test_rejects_non_pdf_extension(self):
        file = self._make_upload_file("notes.txt", b"hello", "text/plain")
        db = self._mock_db()

        res = await paper_service.upload_and_ingest_paper(file, db)

        assert res.status == "rejected"
        assert "Invalid file extension" in res.message

    async def test_rejects_invalid_pdf_header(self):
        file = self._make_upload_file("fake.pdf", b"NOT_A_PDF_HEADER", "application/pdf")
        db = self._mock_db()

        res = await paper_service.upload_and_ingest_paper(file, db)

        assert res.status == "rejected"
        assert "missing %PDF- header" in res.message

    async def test_detects_duplicate_paper(self, sample_pdf_path: Path):
        pdf_bytes = sample_pdf_path.read_bytes()
        existing = Paper(paper_id="paper_existing1", title="Attention Is All You Need")
        db = self._mock_db(existing_paper=existing)
        file = self._make_upload_file("attention.pdf", pdf_bytes)

        res = await paper_service.upload_and_ingest_paper(file, db)

        assert res.status == "duplicate"
        assert res.paper_id == "paper_existing1"

    async def test_primary_parser_fallback_to_pymupdf(self, sample_pdf_path: Path, tmp_path: Path):
        pdf_bytes = sample_pdf_path.read_bytes()
        db = self._mock_db(existing_paper=None)
        file = self._make_upload_file("paper.pdf", pdf_bytes)

        failing_primary = MagicMock()
        failing_primary.name = "docling"
        failing_primary.parse.side_effect = ParsingError("Docling not installed", "docling")

        mock_parsed = ParsedPaper(
            title="Fallback Title",
            authors=["Author A"],
            abstract="An abstract.",
            keywords=["NLP"],
            year=2024,
            page_count=1,
            sections=[
                ParsedSection(
                    heading="1. Intro",
                    level=1,
                    section_number="1",
                    order_index=0,
                    page_start=1,
                    page_end=1,
                    content="Hello.",
                )
            ],
            references=[ParsedReference(ref_index=1, raw_text="Ref 1", year=2020)],
        )
        working_fallback = MagicMock()
        working_fallback.name = "pymupdf"
        working_fallback.parse.return_value = mock_parsed

        with (
            patch.object(paper_service.settings, "UPLOAD_DIR", str(tmp_path)),
            patch("app.services.paper_service.get_primary_parser", return_value=failing_primary),
            patch("app.services.paper_service.get_fallback_parser", return_value=working_fallback),
        ):
            res = await paper_service.upload_and_ingest_paper(file, db)

        assert res.status == "parsed"
        assert res.title == "Fallback Title"
        assert res.paper_id.startswith("paper_")
        working_fallback.parse.assert_called_once()

    async def test_batch_upload_counts(self, sample_pdf_path: Path, tmp_path: Path):
        pdf_bytes = sample_pdf_path.read_bytes()
        file_ok = self._make_upload_file("ok.pdf", pdf_bytes)
        file_bad = self._make_upload_file("bad.txt", b"text", "text/plain")
        file_dup = self._make_upload_file("dup.pdf", pdf_bytes)

        db = AsyncMock()
        # First call: no dup; third call: dup found
        res_no_dup = MagicMock()
        res_no_dup.scalar_one_or_none.return_value = None
        res_dup = MagicMock()
        res_dup.scalar_one_or_none.return_value = Paper(
            paper_id="paper_dup001", title="Duplicate Paper"
        )
        db.execute.side_effect = [res_no_dup, res_dup]
        db.add = MagicMock()
        db.flush = AsyncMock()

        mock_parser = MagicMock()
        mock_parser.name = "docling"
        mock_parser.parse.return_value = ParsedPaper(title="Parsed Paper", page_count=1)

        with (
            patch.object(paper_service.settings, "UPLOAD_DIR", str(tmp_path)),
            patch("app.services.paper_service.get_primary_parser", return_value=mock_parser),
            patch(
                "app.rag.pipeline.index_paper",
                new=AsyncMock(return_value={"status": "indexed", "chunks_indexed": 1}),
            ),
        ):
            batch = await paper_service.batch_upload_papers([file_ok, file_bad, file_dup], db)

        assert batch.total == 3
        assert batch.successful == 1
        assert batch.failed == 1
        assert batch.duplicates == 1
