"""
Integration tests for Agentic Research Assistant API endpoints.
"""

from unittest.mock import AsyncMock, patch

import httpx
import pytest
from app.db.session import get_db
from app.main import app
from app.schemas.agent import AgentRunResponse, CheckpointPayload


@pytest.fixture
def client_with_mock_db():
    async def _override_get_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _override_get_db
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://test")
    yield client
    app.dependency_overrides.clear()


class TestAgentEndpoints:
    async def test_capabilities_endpoint(self, client_with_mock_db: httpx.AsyncClient):
        async with client_with_mock_db as client:
            resp = await client.get("/api/v1/agents/capabilities")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["agents"]) == 8
        assert "approve_papers" in data["checkpoints"]
        assert "approve_code" in data["checkpoints"]

    async def test_run_and_resume_endpoints(self, client_with_mock_db: httpx.AsyncClient):
        paused = AgentRunResponse(
            thread_id="res_abc123",
            goal="Investigate efficient attention",
            status="awaiting_approval",
            checkpoint=CheckpointPayload(
                checkpoint_type="approve_papers",
                title="Approve Selected Papers",
                instructions="Confirm papers.",
            ),
        )
        completed = AgentRunResponse(
            thread_id="res_abc123",
            goal="Investigate efficient attention",
            status="completed",
            final_report="# Comparative Report",
        )

        with (
            patch(
                "app.api.v1.agents.agent_graph.run_research_workflow",
                new=AsyncMock(return_value=paused),
            ),
            patch(
                "app.api.v1.agents.agent_graph.get_workflow_state",
                new=AsyncMock(return_value=paused),
            ),
            patch(
                "app.api.v1.agents.agent_graph.resume_research_workflow",
                new=AsyncMock(return_value=completed),
            ),
        ):
            async with client_with_mock_db as client:
                r1 = await client.post(
                    "/api/v1/agents/run",
                    json={"goal": "Investigate efficient attention", "auto_approve": False},
                )
                assert r1.status_code == 200
                assert r1.json()["status"] == "awaiting_approval"

                r_state = await client.get("/api/v1/agents/runs/res_abc123")
                assert r_state.status_code == 200
                assert r_state.json()["thread_id"] == "res_abc123"

                r2 = await client.post(
                    "/api/v1/agents/resume",
                    json={"thread_id": "res_abc123", "approved": True},
                )
                assert r2.status_code == 200
                assert r2.json()["status"] == "completed"
                assert r2.json()["final_report"] == "# Comparative Report"

    async def test_get_missing_thread_returns_404(self, client_with_mock_db: httpx.AsyncClient):
        with patch(
            "app.api.v1.agents.agent_graph.get_workflow_state",
            new=AsyncMock(return_value=None),
        ):
            async with client_with_mock_db as client:
                resp = await client.get("/api/v1/agents/runs/nonexistent")
        assert resp.status_code == 404
