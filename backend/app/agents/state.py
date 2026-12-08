"""
LangGraph state definition for the Agentic Research Assistant.
"""

from __future__ import annotations

from typing import Any, TypedDict


class ResearchState(TypedDict, total=False):
    # Input & configuration
    thread_id: str
    goal: str
    requested_paper_ids: list[str]
    auto_approve: bool
    include_math: bool
    include_code: bool
    include_gaps: bool

    # Orchestrator decomposition
    plan: list[str]
    model_used: str
    status: str  # awaiting_approval | completed | cancelled | failed

    # Research Search Agent outputs
    candidate_papers: list[dict[str, Any]]
    selected_paper_ids: list[str]
    retrieved_evidence: list[dict[str, Any]]

    # Paper Understanding, Comparison & Math outputs
    paper_analyses: list[dict[str, Any]]
    comparison_result: dict[str, Any] | None
    math_explanations: list[dict[str, Any]]

    # Literature Review, Outline & Synthesis
    outline: list[str]
    literature_review: dict[str, Any] | None
    draft_report: str

    # Research Gap & Code Assistant outputs
    research_gaps: list[dict[str, Any]]
    selected_gaps: list[str]
    code_reproduction: str
    code_approved: bool
    code_execution_output: str

    # Citation Agent & Final Response
    citation_verification: list[dict[str, Any]]
    final_report: str

    # Execution trace & HITL checkpoint metadata
    trace: list[dict[str, Any]]
    checkpoint: dict[str, Any] | None
    cancelled_reason: str
