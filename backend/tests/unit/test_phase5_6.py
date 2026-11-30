"""
Unit tests for Phase 5 (Research Intelligence) and Phase 6 (Literature Discovery).
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from app.models.paper import Paper, Section
from app.rag.vector_store import RetrievedChunk
from app.services import discovery_service, intelligence_service


def _mock_paper(pid: str = "paper_001", title: str = "Attention Is All You Need", year: int = 2017):
    return Paper(
        paper_id=pid,
        title=title,
        authors=["Ashish Vaswani", "Noam Shazeer"],
        abstract="We propose the Transformer, based solely on attention mechanisms.",
        year=year,
        topics=["Transformers", "Attention"],
        keywords=["attention", "transformer"],
        file_path=f"data/raw/{pid}/paper.pdf",
        file_name="paper.pdf",
        file_hash=f"hash_{pid}",
        status="parsed",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        sections=[
            Section(
                heading="3.2 Attention",
                level=2,
                order_index=0,
                content="Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V",
                content_type="equation",
            )
        ],
    )


class TestPhase5Intelligence:
    async def test_analyze_paper_with_llm_json(self):
        paper = _mock_paper()
        db = AsyncMock()
        res_mock = MagicMock()
        res_mock.scalar_one_or_none.return_value = paper
        db.execute.return_value = res_mock
        db.flush = AsyncMock()

        llm_json = (
            '{"research_problem": "Sequential recurrence limits parallelization", '
            '"motivation": "Faster training", "research_gap": "RNN bottlenecks", '
            '"contributions": "Transformer architecture", "methodology": "Self-attention", '
            '"architecture": "Encoder-Decoder", "training_objective": "Cross-entropy", '
            '"dataset": "WMT 2014", "evaluation": "BLEU", "results": "28.4 BLEU", '
            '"limitations": "Quadratic memory", "future_work": "Local attention"}'
        )

        with patch(
            "app.services.intelligence_service.call_llm_text",
            new=AsyncMock(return_value=(llm_json, "groq:openai/gpt-oss-120b")),
        ):
            out = await intelligence_service.analyze_paper("paper_001", db, force=True)

        assert out is not None
        assert out.analysis.architecture == "Encoder-Decoder"
        assert out.model_used == "groq:openai/gpt-oss-120b"
        assert paper.analysis is not None

    async def test_compare_papers_fallback_table(self):
        p1 = _mock_paper("p1", "Transformer", 2017)
        p1.analysis = {
            "research_problem": "Seq2seq",
            "motivation": "Speed",
            "research_gap": "RNN",
            "contributions": "Transformer",
            "methodology": "Self-attention",
            "architecture": "Encoder-decoder",
            "training_objective": "Translation",
            "dataset": "WMT14",
            "evaluation": "BLEU",
            "results": "28.4 BLEU",
            "limitations": "O(N^2)",
            "future_work": "Sparse",
        }
        p2 = _mock_paper("p2", "BERT", 2018)
        p2.analysis = {**p1.analysis, "architecture": "Encoder", "training_objective": "MLM"}

        async def _fake_analyze(pid, db, force=False):
            p = p1 if pid == "p1" else p2
            from app.schemas.intelligence import PaperAnalysis, PaperAnalysisResponse

            return PaperAnalysisResponse(
                paper_id=pid,
                title=p.title,
                model_used="cached",
                analysis=PaperAnalysis(**p.analysis),
            )

        with (
            patch("app.services.intelligence_service.analyze_paper", side_effect=_fake_analyze),
            patch(
                "app.services.intelligence_service.call_llm_text",
                new=AsyncMock(return_value=(None, "extractive-fallback")),
            ),
        ):
            comp = await intelligence_service.compare_papers(["p1", "p2"], AsyncMock())

        assert len(comp.comparison_table) >= 5
        assert "not directly comparable" in comp.experimental_caveats
        assert comp.comparison_table[0].values["p1"] == "Encoder-decoder"
        assert comp.comparison_table[0].values["p2"] == "Encoder"

    async def test_explain_math_extracts_equations(self):
        paper = _mock_paper()
        db = AsyncMock()
        res_mock = MagicMock()
        res_mock.scalar_one_or_none.return_value = paper
        db.execute.return_value = res_mock

        with patch(
            "app.services.intelligence_service.call_llm_text",
            new=AsyncMock(
                return_value=("Scaled by sqrt(d_k) to prevent softmax saturation.", "groq:test")
            ),
        ):
            res = await intelligence_service.explain_math("paper_001", db)

        assert res is not None
        assert len(res.formulas_extracted) == 1
        assert "softmax" in res.formulas_extracted[0]
        assert "sqrt(d_k)" in res.explanation

    async def test_visualize_architecture_returns_mermaid(self):
        from app.schemas.intelligence import PaperAnalysis, PaperAnalysisResponse

        fake_analysis = PaperAnalysisResponse(
            paper_id="p1",
            title="Transformer",
            model_used="cached",
            analysis=PaperAnalysis(architecture="Encoder-Decoder with Multi-Head Attention"),
        )
        llm_json = (
            '{"mermaid_diagram": "flowchart LR\\n  A[\\"Input\\"] --> B[\\"Multi-Head Attention\\"]", '
            '"components": ["Input", "Multi-Head Attention"], "summary": "Transformer block."}'
        )
        with (
            patch(
                "app.services.intelligence_service.analyze_paper",
                new=AsyncMock(return_value=fake_analysis),
            ),
            patch(
                "app.services.intelligence_service.call_llm_text",
                new=AsyncMock(return_value=(llm_json, "groq:test")),
            ),
        ):
            diag = await intelligence_service.visualize_architecture("p1", AsyncMock())

        assert diag is not None
        assert "flowchart LR" in diag.mermaid_diagram
        assert "Multi-Head Attention" in diag.components


class TestPhase6Discovery:
    async def test_generate_literature_review_7_sections(self):
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                score=0.9,
                paper_id="p1",
                paper_title="Attention Is All You Need",
                authors=["Vaswani et al."],
                year=2017,
                section_heading="1. Intro",
                section_path="1. Intro",
                section_number="1",
                content_type="text",
                page_start=1,
                page_end=1,
                text="Self-attention replaces recurrence.",
            )
        ]
        llm_json = (
            '{"introduction": "Intro [1].", "historical_development": "2017 Transformer [1].", '
            '"existing_approaches": "Attention [1].", "comparison_of_methodologies": "Comp.", '
            '"limitations_of_existing_research": "O(N^2).", "current_research_directions": "FlashAttention.", '
            '"conclusion": "Summary."}'
        )
        with (
            patch(
                "app.services.discovery_service.retrieve_chunks",
                new=AsyncMock(return_value=(chunks, {})),
            ),
            patch("app.services.discovery_service.analyze_paper", new=AsyncMock(return_value=None)),
            patch(
                "app.services.discovery_service.call_llm_text",
                new=AsyncMock(return_value=(llm_json, "groq:test")),
            ),
        ):
            review = await discovery_service.generate_literature_review("Attention", AsyncMock())

        assert review.papers_included == 1
        assert review.sections.introduction == "Intro [1]."
        assert review.sections.conclusion == "Summary."
        assert len(review.citations) == 1

    async def test_timeline_and_trends(self):
        p1 = _mock_paper("p1", "Transformer", 2017)
        p1.analysis = {
            "architecture": "Transformer Encoder-Decoder",
            "dataset": "WMT",
            "evaluation": "BLEU",
            "limitations": "Quadratic memory",
        }
        p2 = _mock_paper("p2", "BERT", 2018)
        p2.analysis = {
            "architecture": "Transformer Encoder",
            "dataset": "GLUE",
            "evaluation": "Accuracy",
            "limitations": "Pretraining cost",
        }

        db = AsyncMock()
        res_mock = MagicMock()
        res_mock.scalars.return_value.all.return_value = [p1, p2]
        db.execute.return_value = res_mock

        tl = await discovery_service.get_research_timeline(db, topic="bert")
        assert tl.total == 1
        assert tl.entries[0].paper_id == "p2"

        with patch(
            "app.services.discovery_service.call_llm_text",
            new=AsyncMock(return_value=("Transformers dominate.", "groq:test")),
        ):
            trends = await discovery_service.analyze_trends(db)
        assert trends.papers_analyzed == 2
        assert trends.top_architectures[0].name == "Transformer"

    async def test_identify_research_gaps(self):
        p1 = _mock_paper("p1", "Transformer", 2017)
        db = AsyncMock()
        res_mock = MagicMock()
        res_mock.scalars.return_value.all.return_value = [p1]
        db.execute.return_value = res_mock

        from app.schemas.intelligence import PaperAnalysis, PaperAnalysisResponse

        fake_a = PaperAnalysisResponse(
            paper_id="p1",
            title="Transformer",
            model_used="cached",
            analysis=PaperAnalysis(limitations="O(N^2) memory", future_work="Linear attention"),
        )
        gap_json = (
            '{"recurring_challenges": ["Quadratic memory"], '
            '"gaps": [{"gap_title": "Long-context efficiency", "description": "Memory bottleneck", '
            '"supporting_papers": ["p1"], "proposed_direction": "Combine FlashAttention + RAG"}]}'
        )
        with (
            patch(
                "app.services.discovery_service.analyze_paper", new=AsyncMock(return_value=fake_a)
            ),
            patch(
                "app.services.discovery_service.call_llm_text",
                new=AsyncMock(return_value=(gap_json, "groq:test")),
            ),
        ):
            out = await discovery_service.identify_research_gaps(db)

        assert out.papers_analyzed == 1
        assert len(out.gaps) == 1
        assert "uploaded paper collection" in out.disclaimer
