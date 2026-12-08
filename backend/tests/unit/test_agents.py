"""
Unit tests for Agentic Research Assistant (LangGraph + Specialized Agents + HITL).
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents import graph as agent_graph
from app.agents import tools as agent_tools
from app.models.paper import Paper, Section
from app.rag.vector_store import RetrievedChunk
from app.schemas.agent import AgentResumeRequest, AgentRunRequest
from app.schemas.intelligence import (
    ComparisonResponse,
    ComparisonRow,
    GapAnalysisResponse,
    LitReviewResponse,
    LitReviewSections,
    MathExplainResponse,
    PaperAnalysis,
    PaperAnalysisResponse,
    ResearchGapItem,
)


def _mock_paper(pid: str, title: str, year: int = 2020) -> Paper:
    return Paper(
        paper_id=pid,
        title=title,
        authors=["Author A", "Author B"],
        abstract=f"{title} investigates efficient attention mechanisms for long sequences.",
        year=year,
        topics=["Attention", "Transformers"],
        keywords=["attention", "efficient"],
        file_path=f"data/raw/{pid}/paper.pdf",
        file_name="paper.pdf",
        file_hash=f"hash_{pid}",
        status="parsed",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        sections=[
            Section(
                heading="3. Method",
                level=2,
                order_index=0,
                content="Linear attention reduces complexity from O(N^2) to O(N).",
                content_type="text",
            )
        ],
    )


def _mock_db_with_papers(papers: list[Paper]) -> AsyncMock:
    db = AsyncMock()
    scalars_mock = MagicMock()
    scalars_mock.all.return_value = papers
    res_mock = MagicMock()
    res_mock.scalars.return_value = scalars_mock
    db.execute.return_value = res_mock
    return db


class TestSpecializedAgents:
    async def test_research_search_agent_ranks_papers(self):
        p1 = _mock_paper("p1", "Linear Attention Transformers", 2020)
        p2 = _mock_paper("p2", "Convolutional Image Classification", 2018)
        db = _mock_db_with_papers([p1, p2])

        chunk = RetrievedChunk(
            chunk_id="c1",
            paper_id="p1",
            paper_title="Linear Attention Transformers",
            authors=["Author A"],
            year=2020,
            section_heading="Method",
            section_number="3",
            section_path="3. Method",
            content_type="text",
            page_start=3,
            page_end=3,
            text="Linear attention achieves O(N) complexity.",
            score=0.92,
        )

        with patch(
            "app.agents.tools.retrieve_chunks",
            new=AsyncMock(return_value=([chunk], {"mode": "hybrid"})),
        ):
            res = await agent_tools.research_search_agent(
                goal="Investigate efficient attention mechanisms",
                db=db,
            )

        assert res["selected_paper_ids"][0] == "p1"
        assert len(res["retrieved_evidence"]) == 1
        assert res["candidate_papers"][0]["relevance_score"] > res["candidate_papers"][1]["relevance_score"]

    def test_execute_approved_code_runs_and_blocks_unsafe(self):
        out = agent_tools.execute_approved_code("import math\nprint('sqrt:', round(math.sqrt(16), 1))")
        assert "sqrt: 4.0" in out

        blocked = agent_tools.execute_approved_code("import os\nprint(os.listdir('.'))")
        assert "blocked" in blocked.lower()

    async def test_citation_agent_verifies_supported_claim(self):
        checks = await agent_tools.citation_agent(
            draft_report="Linear attention reduces complexity from O(N^2) to O(N) in long sequences.",
            paper_analyses=[
                {
                    "paper_id": "p1",
                    "title": "Linear Attention Transformers",
                    "analysis": {
                        "methodology": "Linear attention reduces complexity from O(N^2) to O(N) in long sequences."
                    },
                }
            ],
            retrieved_evidence=[],
        )
        assert len(checks) == 1
        assert checks[0]["verified"] is True
        assert checks[0]["cited_paper_id"] == "p1"


class TestLangGraphOrchestratorAndHITL:
    def _patch_agent_services(self):
        p1 = _mock_paper("p1", "FlashAttention", 2022)
        p2 = _mock_paper("p2", "Linformer", 2020)
        db = _mock_db_with_papers([p1, p2])

        analysis_1 = PaperAnalysisResponse(
            paper_id="p1",
            title="FlashAttention",
            model_used="test:mock",
            analysis=PaperAnalysis(architecture="IO-Aware Attention", methodology="Tiling"),
        )
        analysis_2 = PaperAnalysisResponse(
            paper_id="p2",
            title="Linformer",
            model_used="test:mock",
            analysis=PaperAnalysis(architecture="Low-Rank Attention", methodology="Projection"),
        )
        comp = ComparisonResponse(
            paper_titles={"p1": "FlashAttention", "p2": "Linformer"},
            comparison_table=[
                ComparisonRow(
                    property="Complexity",
                    values={"p1": "Exact O(N^2) IO-aware", "p2": "O(N) low-rank"},
                )
            ],
            synthesis="FlashAttention preserves exactness while Linformer approximates.",
            experimental_caveats="Evaluated at different sequence lengths.",
            model_used="test:mock",
        )
        lit = LitReviewResponse(
            topic="Efficient attention",
            papers_included=2,
            model_used="test:mock",
            sections=LitReviewSections(
                abstract="Efficient attention methods reduce memory and compute.",
                methodology_comparison="FlashAttention uses tiling whereas Linformer uses low-rank projection.",
            ),
        )
        gaps = GapAnalysisResponse(
            papers_analyzed=2,
            recurring_challenges=["Memory bandwidth bottleneck"],
            gaps=[
                ResearchGapItem(
                    gap_title="Unified long-context benchmark",
                    description="Lack of standardized 128k+ token evaluation.",
                    supporting_papers=["p1", "p2"],
                    proposed_direction="Evaluate on standardized long-range benchmarks.",
                )
            ],
            model_used="test:mock",
        )
        math_exp = MathExplainResponse(
            paper_id="p1",
            paper_title="FlashAttention",
            formulas_extracted=["S = QK^T / sqrt(d_k)"],
            explanation="Softmax tiling derivation.",
            model_used="test:mock",
        )

        return db, analysis_1, analysis_2, comp, lit, gaps, math_exp

    async def test_auto_approve_full_workflow(self):
        db, a1, a2, comp, lit, gaps, math_exp = self._patch_agent_services()

        async def _fake_analyze(pid, _db):
            return a1 if pid == "p1" else a2

        with (
            patch("app.agents.tools.retrieve_chunks", new=AsyncMock(return_value=([], {}))),
            patch("app.agents.tools.intelligence_service.analyze_paper", side_effect=_fake_analyze),
            patch(
                "app.agents.tools.intelligence_service.compare_papers",
                new=AsyncMock(return_value=comp),
            ),
            patch(
                "app.agents.tools.intelligence_service.explain_math",
                new=AsyncMock(return_value=math_exp),
            ),
            patch(
                "app.agents.tools.discovery_service.generate_literature_review",
                new=AsyncMock(return_value=lit),
            ),
            patch(
                "app.agents.tools.discovery_service.identify_research_gaps",
                new=AsyncMock(return_value=gaps),
            ),
            patch("app.agents.tools.call_llm_text", new=AsyncMock(return_value=(None, "extractive-fallback"))),
            patch("app.agents.graph.call_llm_text", new=AsyncMock(return_value=(None, "extractive-fallback"))),
        ):
            res = await agent_graph.run_research_workflow(
                payload=AgentRunRequest(
                    goal="Investigate efficient attention mechanisms and prepare a comparative research report",
                    auto_approve=True,
                    include_math=True,
                    include_code=True,
                    include_gaps=True,
                ),
                db=db,
            )

        assert res.status == "completed"
        assert res.selected_paper_ids == ["p1", "p2"]
        assert len(res.outline) >= 5
        assert res.comparison is not None
        assert len(res.research_gaps) == 1
        assert "scaled_dot_product_attention" in res.code_reproduction
        assert "Attention output:" in res.code_execution_output
        assert "Citation Verification" in res.final_report
        assert any(t.agent == "Citation Agent" for t in res.trace)

    async def test_hitl_checkpoints_pause_and_resume(self):
        db, a1, a2, comp, lit, gaps, _ = self._patch_agent_services()

        async def _fake_analyze(pid, _db):
            return a1 if pid == "p1" else a2

        with (
            patch("app.agents.tools.retrieve_chunks", new=AsyncMock(return_value=([], {}))),
            patch("app.agents.tools.intelligence_service.analyze_paper", side_effect=_fake_analyze),
            patch(
                "app.agents.tools.intelligence_service.compare_papers",
                new=AsyncMock(return_value=comp),
            ),
            patch(
                "app.agents.tools.discovery_service.generate_literature_review",
                new=AsyncMock(return_value=lit),
            ),
            patch(
                "app.agents.tools.discovery_service.identify_research_gaps",
                new=AsyncMock(return_value=gaps),
            ),
            patch("app.agents.tools.call_llm_text", new=AsyncMock(return_value=(None, "extractive-fallback"))),
            patch("app.agents.graph.call_llm_text", new=AsyncMock(return_value=(None, "extractive-fallback"))),
        ):
            # Step 1: Start -> pauses at approve_papers
            r1 = await agent_graph.run_research_workflow(
                payload=AgentRunRequest(
                    goal="Compare efficient attention",
                    auto_approve=False,
                    include_gaps=True,
                    include_code=True,
                ),
                db=db,
            )
            assert r1.status == "awaiting_approval"
            assert r1.checkpoint is not None
            assert r1.checkpoint.checkpoint_type == "approve_papers"

            # Step 2: Approve papers -> pauses at approve_outline
            r2 = await agent_graph.resume_research_workflow(
                payload=AgentResumeRequest(
                    thread_id=r1.thread_id,
                    approved=True,
                    selected_paper_ids=["p1", "p2"],
                ),
                db=db,
            )
            assert r2.status == "awaiting_approval"
            assert r2.checkpoint is not None
            assert r2.checkpoint.checkpoint_type == "approve_outline"

            # Step 3: Approve outline -> pauses at review_gaps
            r3 = await agent_graph.resume_research_workflow(
                payload=AgentResumeRequest(
                    thread_id=r1.thread_id,
                    approved=True,
                    edited_outline=["1. Intro", "2. Comparison", "3. Gaps"],
                ),
                db=db,
            )
            assert r3.status == "awaiting_approval"
            assert r3.checkpoint is not None
            assert r3.checkpoint.checkpoint_type == "review_gaps"

            # Step 4: Approve gaps -> pauses at approve_code
            r4 = await agent_graph.resume_research_workflow(
                payload=AgentResumeRequest(
                    thread_id=r1.thread_id,
                    approved=True,
                ),
                db=db,
            )
            assert r4.status == "awaiting_approval"
            assert r4.checkpoint is not None
            assert r4.checkpoint.checkpoint_type == "approve_code"

            # Step 5: Approve code -> completes!
            r5 = await agent_graph.resume_research_workflow(
                payload=AgentResumeRequest(
                    thread_id=r1.thread_id,
                    approved=True,
                ),
                db=db,
            )
            assert r5.status == "completed"
            assert "1. Intro" in r5.final_report
            assert "Attention output:" in r5.code_execution_output

    async def test_hitl_cancel_at_paper_approval(self):
        db, *_ = self._patch_agent_services()
        with patch("app.agents.tools.retrieve_chunks", new=AsyncMock(return_value=([], {}))):
            r1 = await agent_graph.run_research_workflow(
                payload=AgentRunRequest(goal="Compare efficient attention", auto_approve=False),
                db=db,
            )
            assert r1.status == "awaiting_approval"

            r2 = await agent_graph.resume_research_workflow(
                payload=AgentResumeRequest(
                    thread_id=r1.thread_id,
                    approved=False,
                    feedback="Wrong papers",
                ),
                db=db,
            )
            assert r2.status == "cancelled"
