"""
Unit tests for Pydantic schemas.
"""

from app.schemas.paper import (
    PaperCreate,
    PaperSummary,
    PaperUpdate,
    SectionCreate,
    UploadResult,
    BatchUploadResponse,
)


class TestUploadResult:
    def test_creation(self):
        result = UploadResult(
            paper_id="paper_abc123",
            title="Test Paper",
            status="parsed",
            message="Success",
        )
        assert result.paper_id == "paper_abc123"
        assert result.status == "parsed"


class TestBatchUploadResponse:
    def test_creation(self):
        response = BatchUploadResponse(
            total=3,
            successful=2,
            failed=0,
            duplicates=1,
            results=[
                UploadResult(paper_id="p1", title="A", status="parsed", message="ok"),
                UploadResult(paper_id="p2", title="B", status="parsed", message="ok"),
                UploadResult(paper_id="p3", title="C", status="duplicate", message="dup"),
            ],
        )
        assert response.total == 3
        assert response.successful == 2
        assert response.duplicates == 1


class TestPaperUpdate:
    def test_partial_update(self):
        update = PaperUpdate(title="New Title")
        data = update.model_dump(exclude_unset=True)
        assert "title" in data
        assert "authors" not in data

    def test_empty_update(self):
        update = PaperUpdate()
        data = update.model_dump(exclude_unset=True)
        assert data == {}


class TestSectionCreate:
    def test_defaults(self):
        section = SectionCreate(heading="Introduction", level=1, order_index=0)
        assert section.content_type == "text"
        assert section.parent_id is None
