"""
Integration tests for RAG and arXiv endpoints.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.db.session import get_db
from app.main import app
from app.schemas.paper import BatchUploadResponse, UploadResult


@pytest.fixture
def client_with_mock_db():
    async def _override_get_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _override_get_db
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    yield client
    app.dependency_overrides.clear()


class TestRAGEndpoints:
    async def test_ask_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_response = {
            "question": "What is self-attention?",
            "processed_query": "What is self-attention?",
            "answer": "Self-attention relates different positions of a single sequence [1].",
            "model_used": "extractive-fallback",
            "citations": [
                {
                    "citation_index": 1,
                    "paper_id": "paper_001",
                    "paper_title": "Attention Is All You Need",
                    "authors": ["Vaswani et al."],
                    "year": 2017,
                    "section_heading": "3.2 Attention",
                    "section_path": "3. Model Architecture > 3.2 Attention",
                    "page_start": 3,
                    "page_end": 3,
                    "score": 0.91,
                    "excerpt": "Self-attention...",
                }
            ],
        }
        with patch("app.rag.pipeline.ask_question", new=AsyncMock(return_value=mock_response)):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/rag/ask",
                    json={"question": "What is self-attention?", "top_k": 5},
                )
        assert resp.status_code == 200
        data = resp.json()
        assert data["citations"][0]["paper_id"] == "paper_001"

    async def test_index_all_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_index = {
            "papers_processed": 1,
            "total_chunks_indexed": 24,
            "results": [
                {
                    "paper_id": "paper_001",
                    "title": "Attention Is All You Need",
                    "status": "indexed",
                    "chunks_indexed": 24,
                }
            ],
        }
        with patch("app.rag.pipeline.index_all_papers", new=AsyncMock(return_value=mock_index)):
            async with client_with_mock_db as client:
                resp = await client.post("/api/v1/rag/index")
        assert resp.status_code == 200
        assert resp.json()["total_chunks_indexed"] == 24

    async def test_rag_stats_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_store = MagicMock()
        mock_store.get_stats.return_value = {
            "collection": "knowlex_chunks",
            "exists": True,
            "points_count": 24,
            "status": "green",
        }
        with patch("app.api.v1.rag.QdrantVectorStore", return_value=mock_store):
            async with client_with_mock_db as client:
                resp = await client.get("/api/v1/rag/stats")
        assert resp.status_code == 200
        assert resp.json()["points_count"] == 24

    async def test_arxiv_ingest_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        mock_batch = BatchUploadResponse(
            total=2,
            successful=2,
            failed=0,
            duplicates=0,
            results=[
                UploadResult(paper_id="p1", title="LLM Paper 1", status="parsed", message="ok"),
                UploadResult(paper_id="p2", title="LLM Paper 2", status="parsed", message="ok"),
            ],
        )
        with patch(
            "app.services.arxiv_service.fetch_and_ingest_arxiv",
            new=AsyncMock(return_value=mock_batch),
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/papers/ingest/arxiv",
                    json={"query": "cat:cs.CL", "max_results": 2},
                )
        assert resp.status_code == 201
        assert resp.json()["successful"] == 2

    async def test_evaluate_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        from app.schemas.rag import ExperimentMetrics

        mock_metrics = [
            ExperimentMetrics(
                experiment="Experiment 1",
                configuration="Vector search",
                recall_at_k=0.6,
                precision_at_k=0.4,
                mrr=0.5,
                ndcg_at_k=0.55,
                avg_latency_ms=12.5,
            )
        ]
        with patch(
            "app.rag.evaluation.run_retrieval_experiments",
            new=AsyncMock(return_value=mock_metrics),
        ):
            async with client_with_mock_db as client:
                resp = await client.post(
                    "/api/v1/rag/evaluate",
                    json={
                        "k": 5,
                        "queries": [
                            {
                                "query": "How does FlashAttention work?",
                                "relevant_keywords": ["FlashAttention"],
                            }
                        ],
                    },
                )
        assert resp.status_code == 200
        data = resp.json()
        assert data["num_queries"] == 1
        assert data["experiments"][0]["experiment"] == "Experiment 1"
