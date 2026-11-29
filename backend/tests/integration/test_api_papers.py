"""
Integration tests for FastAPI paper management endpoints.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from app.db.session import get_db
from app.main import app
from app.models.paper import Paper
from app.schemas.paper import BatchUploadResponse, PaperStructure, SectionTree, UploadResult


@pytest.fixture
def client_with_mock_db():
    """Provide an AsyncClient with get_db overridden to an AsyncMock."""

    async def _override_get_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _override_get_db
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    yield client
    app.dependency_overrides.clear()


class TestHealthEndpoints:
    async def test_root(self, client_with_mock_db: httpx.AsyncClient):
        async with client_with_mock_db as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        assert resp.json()["status"] == "running"

    async def test_health(self, client_with_mock_db: httpx.AsyncClient):
        async with client_with_mock_db as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["primary_parser"] == "docling"


class TestPaperEndpoints:
    async def test_upload_paper_success(self, client_with_mock_db: httpx.AsyncClient):
        mock_result = UploadResult(
            paper_id="paper_123456789abc",
            title="Attention Is All You Need",
            status="parsed",
            message="Paper uploaded and parsed successfully.",
        )
        with patch(
            "app.services.paper_service.upload_and_ingest_paper",
            new=AsyncMock(return_value=mock_result),
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/papers/upload",
                    files={"file": ("attention.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")},
                )
        assert resp.status_code == 201
        assert resp.json()["paper_id"] == "paper_123456789abc"

    async def test_upload_paper_duplicate_returns_409(self, client_with_mock_db: httpx.AsyncClient):
        mock_result = UploadResult(
            paper_id="paper_existing",
            title="Existing Paper",
            status="duplicate",
            message="This paper already exists as 'paper_existing'.",
        )
        with patch(
            "app.services.paper_service.upload_and_ingest_paper",
            new=AsyncMock(return_value=mock_result),
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/papers/upload",
                    files={"file": ("dup.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")},
                )
        assert resp.status_code == 409

    async def test_batch_upload_papers(self, client_with_mock_db: httpx.AsyncClient):
        mock_batch = BatchUploadResponse(
            total=2,
            successful=2,
            failed=0,
            duplicates=0,
            results=[
                UploadResult(paper_id="p1", title="Paper 1", status="parsed", message="ok"),
                UploadResult(paper_id="p2", title="Paper 2", status="parsed", message="ok"),
            ],
        )
        with patch(
            "app.services.paper_service.batch_upload_papers",
            new=AsyncMock(return_value=mock_batch),
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/papers/upload/batch",
                    files=[
                        ("files", ("p1.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")),
                        ("files", ("p2.pdf", b"%PDF-1.4\n%%EOF", "application/pdf")),
                    ],
                )
        assert resp.status_code == 201
        assert resp.json()["successful"] == 2

    async def test_list_papers(self, client_with_mock_db: httpx.AsyncClient):
        now = datetime.now(timezone.utc)
        p = Paper(
            id=uuid4(),
            paper_id="paper_001",
            title="Attention Is All You Need",
            authors=["Author A"],
            year=2017,
            status="parsed",
            page_count=15,
            created_at=now,
        )
        with patch(
            "app.services.paper_service.list_papers",
            new=AsyncMock(return_value=([p], 1)),
        ):
            async with client_with_mock_db as client:
                resp = await client.get("/api/v1/papers/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["papers"][0]["paper_id"] == "paper_001"

    async def test_get_paper_not_found(self, client_with_mock_db: httpx.AsyncClient):
        with patch("app.services.paper_service.get_paper", new=AsyncMock(return_value=None)):
            async with client_with_mock_db as client:
                resp = await client.get("/api/v1/papers/paper_missing")
        assert resp.status_code == 404

    async def test_get_paper_structure(self, client_with_mock_db: httpx.AsyncClient):
        now = datetime.now(timezone.utc)
        pid = uuid4()
        sec = SectionTree(
            id=uuid4(),
            paper_id=pid,
            parent_id=None,
            heading="1. Introduction",
            level=1,
            section_number="1",
            order_index=0,
            page_start=1,
            page_end=2,
            content="Intro",
            content_type="text",
            content_metadata=None,
            created_at=now,
            children=[],
        )
        structure = PaperStructure(
            paper_id="paper_001",
            title="Attention Is All You Need",
            sections=[sec],
        )
        with patch(
            "app.services.paper_service.get_paper_structure",
            new=AsyncMock(return_value=structure),
        ):
            async with client_with_mock_db as client:
                resp = await client.get("/api/v1/papers/paper_001/structure")
        assert resp.status_code == 200
        assert resp.json()["sections"][0]["heading"] == "1. Introduction"

    async def test_delete_paper_success_and_404(self, client_with_mock_db: httpx.AsyncClient):
        async with client_with_mock_db as client:
            with patch("app.services.paper_service.delete_paper", new=AsyncMock(return_value=True)):
                resp = await client.delete("/api/v1/papers/paper_001")
            assert resp.status_code == 204

            with patch(
                "app.services.paper_service.delete_paper", new=AsyncMock(return_value=False)
            ):
                resp = await client.delete("/api/v1/papers/paper_missing")
            assert resp.status_code == 404
