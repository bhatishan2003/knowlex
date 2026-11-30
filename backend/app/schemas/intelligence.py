"""
Pydantic schemas for Phase 5 (Research Intelligence) & Phase 6 (Literature Discovery).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Phase 5.1: Individual Paper Analyzer (12 dimensions)
# ---------------------------------------------------------------------------


class PaperAnalysis(BaseModel):
    research_problem: str = ""
    motivation: str = ""
    research_gap: str = ""
    contributions: str = ""
    methodology: str = ""
    architecture: str = ""
    training_objective: str = ""
    dataset: str = ""
    evaluation: str = ""
    results: str = ""
    limitations: str = ""
    future_work: str = ""


class PaperAnalysisResponse(BaseModel):
    paper_id: str
    title: str
    model_used: str
    analysis: PaperAnalysis
    updated_at: datetime | None = None


# ---------------------------------------------------------------------------
# Phase 5.2: Multi-Paper Comparison
# ---------------------------------------------------------------------------


class ComparePapersRequest(BaseModel):
    paper_ids: list[str] = Field(..., min_length=2, max_length=10)
    focus: str | None = Field(
        default=None,
        description="Optional comparison focus (e.g. 'architecture and attention mechanism')",
    )


class ComparisonRow(BaseModel):
    property: str
    values: dict[str, str] = Field(default_factory=dict, description="paper_id -> value")


class ComparisonResponse(BaseModel):
    paper_titles: dict[str, str] = Field(default_factory=dict, description="paper_id -> title")
    comparison_table: list[ComparisonRow] = []
    experimental_caveats: str = ""
    synthesis: str = ""
    model_used: str = ""


# ---------------------------------------------------------------------------
# Phase 5.3: Mathematical Explainer
# ---------------------------------------------------------------------------


class MathExplainRequest(BaseModel):
    paper_id: str
    formula: str | None = Field(
        default=None,
        description="Optional specific equation/LaTeX to explain; otherwise explains key formulas in the paper",
    )
    focus: str | None = Field(
        default=None,
        description="Optional focus (e.g. 'attention scaling', 'cross-entropy loss', 'backprop')",
    )


class MathExplainResponse(BaseModel):
    paper_id: str
    paper_title: str
    formulas_extracted: list[str] = []
    explanation: str
    model_used: str


# ---------------------------------------------------------------------------
# Phase 5.4: Architecture Visualizer
# ---------------------------------------------------------------------------


class ArchitectureDiagramResponse(BaseModel):
    paper_id: str
    paper_title: str
    mermaid_diagram: str
    components: list[str] = []
    summary: str = ""
    model_used: str = ""


# ---------------------------------------------------------------------------
# Phase 6.1: Literature Review Generator
# ---------------------------------------------------------------------------


class LitReviewRequest(BaseModel):
    topic: str = Field(..., min_length=3, description="Research question or literature topic")
    paper_ids: list[str] | None = None
    top_k: int = Field(default=10, ge=3, le=25)


class LitReviewSections(BaseModel):
    introduction: str = ""
    historical_development: str = ""
    existing_approaches: str = ""
    comparison_of_methodologies: str = ""
    limitations_of_existing_research: str = ""
    current_research_directions: str = ""
    conclusion: str = ""


class LitReviewCitation(BaseModel):
    citation_index: int
    paper_id: str
    title: str
    authors: list[str] = []
    year: int | None = None
    section_path: str = ""
    page_start: int | None = None


class LitReviewResponse(BaseModel):
    topic: str
    papers_included: int
    sections: LitReviewSections
    citations: list[LitReviewCitation] = []
    model_used: str = ""


# ---------------------------------------------------------------------------
# Phase 6.2 & 6.3: Research Timeline & Trend Analysis
# ---------------------------------------------------------------------------


class TimelineEntry(BaseModel):
    paper_id: str
    title: str
    year: int | None = None
    authors: list[str] = []
    architecture: str = ""
    contributions: str = ""
    topics: list[str] = []


class TimelineResponse(BaseModel):
    total: int
    entries: list[TimelineEntry] = []


class TrendItem(BaseModel):
    name: str
    count: int


class TrendAnalysisResponse(BaseModel):
    papers_analyzed: int
    top_architectures: list[TrendItem] = []
    top_datasets: list[TrendItem] = []
    top_metrics: list[TrendItem] = []
    recurring_limitations: list[str] = []
    emerging_summary: str = ""
    model_used: str = ""


# ---------------------------------------------------------------------------
# Phase 6.4: Research Gap Identification
# ---------------------------------------------------------------------------


class GapAnalysisRequest(BaseModel):
    topic: str | None = None
    paper_ids: list[str] | None = None


class ResearchGapItem(BaseModel):
    gap_title: str
    description: str
    supporting_papers: list[str] = []
    proposed_direction: str = ""


class GapAnalysisResponse(BaseModel):
    papers_analyzed: int
    recurring_challenges: list[str] = []
    gaps: list[ResearchGapItem] = []
    disclaimer: str = (
        "Note: Gaps identified here reflect your uploaded paper collection and should be "
        "validated against external literature."
    )
    model_used: str = ""
