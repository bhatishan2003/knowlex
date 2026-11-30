"""
Integration tests for Phase 5 (Research Intelligence) & Phase 6 (Literature Discovery) endpoints.
"""

from unittest.mock import AsyncMock, patch

import httpx
import pytest
from app.db.session import get_db
from app.main import app
from app.schemas.intelligence import (
    ArchitectureDiagramResponse,
    ComparisonResponse,
    ComparisonRow,
    GapAnalysisResponse,
    LitReviewResponse,
    LitReviewSections,
    MathExplainResponse,
    PaperAnalysis,
    PaperAnalysisResponse,
    TimelineResponse,
    TrendAnalysisResponse,
)


@pytest.fixture
def client_with_mock_db():
    async def _override_get_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _override_get_db
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    yield client
    app.dependency_overrides.clear()


class TestPhase5Endpoints:
    async def test_analyze_paper_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_res = PaperAnalysisResponse(
            paper_id="p1",
            title="Attention Is All You Need",
            model_used="groq:test",
            analysis=PaperAnalysis(architecture="Encoder-Decoder"),
        )
        with patch(
            "app.services.intelligence_service.analyze_paper", new=AsyncMock(return_value=mock_res)
        ):
            async with client_with_mock_db as client:
                resp = await client.post("/api/v1/intelligence/analyze/p1")
        assert resp.status_code == 200
        assert resp.json()["analysis"]["architecture"] == "Encoder-Decoder"

    async def test_compare_papers_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_res = ComparisonResponse(
            paper_titles={"p1": "Transformer", "p2": "BERT"},
            comparison_table=[
                ComparisonRow(property="Architecture", values={"p1": "Enc-Dec", "p2": "Enc"})
            ],
            experimental_caveats="Different datasets.",
            synthesis="BERT drops decoder.",
            model_used="groq:test",
        )
        with patch(
            "app.services.intelligence_service.compare_papers", new=AsyncMock(return_value=mock_res)
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/intelligence/compare",
                    json={"paper_ids": ["p1", "p2"]},
                )
        assert resp.status_code == 200
        assert resp.json()["comparison_table"][0]["values"]["p2"] == "Enc"

    async def test_math_explain_and_architecture_endpoints(
        self, client_with_mock_db: httpx.AsyncClient
    ):
        mock_math = MathExplainResponse(
            paper_id="p1",
            paper_title="Transformer",
            formulas_extracted=["softmax(QK^T / sqrt(d_k))V"],
            explanation="Scales dot products.",
            model_used="groq:test",
        )
        mock_arch = ArchitectureDiagramResponse(
            paper_id="p1",
            paper_title="Transformer",
            mermaid_diagram="flowchart LR\n  A[Input] --> B[Attention]",
            components=["Input", "Attention"],
            summary="Encoder-decoder.",
            model_used="groq:test",
        )
        with (
            patch(
                "app.services.intelligence_service.explain_math",
                new=AsyncMock(return_value=mock_math),
            ),
            patch(
                "app.services.intelligence_service.visualize_architecture",
                new=AsyncMock(return_value=mock_arch),
            ),
        ):
            async with client_with_mock_db as client:
                r1 = await client.post("/api/v1/intelligence/math-explain", json={"paper_id": "p1"})
                r2 = await client.get("/api/v1/intelligence/architecture/p1")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert "flowchart LR" in r2.json()["mermaid_diagram"]


class TestPhase6Endpoints:
    async def test_discovery_endpoints(self, client_with_mock_db: httpx.AsyncClient):
        mock_rev = LitReviewResponse(
            topic="Attention",
            papers_included=1,
            sections=LitReviewSections(introduction="Intro"),
            citations=[],
            model_used="groq:test",
        )
        mock_tl = TimelineResponse(total=0, entries=[])
        mock_tr = TrendAnalysisResponse(papers_analyzed=0, model_used="none")
        mock_gap = GapAnalysisResponse(papers_analyzed=0, model_used="none")

        with (
            patch(
                "app.services.discovery_service.generate_literature_review",
                new=AsyncMock(return_value=mock_rev),
            ),
            patch(
                "app.services.discovery_service.get_research_timeline",
                new=AsyncMock(return_value=mock_tl),
            ),
            patch(
                "app.services.discovery_service.analyze_trends", new=AsyncMock(return_value=mock_tr)
            ),
            patch(
                "app.services.discovery_service.identify_research_gaps",
                new=AsyncMock(return_value=mock_gap),
            ),
        ):
            async with client_with_mock_db as client:
                r_rev = await client.post(
                    "/api/v1/discovery/literature-review", json={"topic": "Attention"}
                )
                r_tl = await client.get("/api/v1/discovery/timeline")
                r_tr = await client.get("/api/v1/discovery/trends")
                r_gap = await client.post("/api/v1/discovery/gaps", json={})

        assert r_rev.status_code == 200
        assert r_tl.status_code == 200
        assert r_tr.status_code == 200
        assert r_gap.status_code == 200
