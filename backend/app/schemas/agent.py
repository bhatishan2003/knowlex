"""
Pydantic schemas for the Agentic Research Assistant (LangGraph + HITL).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CheckpointType = Literal[
    "approve_papers",
    "approve_outline",
    "review_gaps",
    "approve_code",
]

WorkflowStatus = Literal["awaiting_approval", "completed", "cancelled", "failed"]


class AgentRunRequest(BaseModel):
    goal: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="High-level research objective for the orchestrator.",
    )
    paper_ids: list[str] | None = Field(
        None,
        description="Optional explicit paper IDs to scope the research workflow.",
    )
    auto_approve: bool = Field(
        False,
        description="If true, bypass human-in-the-loop approval checkpoints automatically.",
    )
    include_math: bool = Field(
        False,
        description="Invoke the Mathematical Agent to explain key equations.",
    )
    include_code: bool = Field(
        False,
        description="Invoke the Code Assistant Agent to generate and run reproduction code.",
    )
    include_gaps: bool = Field(
        True,
        description="Invoke the Research Gap Agent to suggest future directions.",
    )


class AgentResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="Workflow thread identifier.")
    approved: bool = Field(True, description="Whether the user approves the current checkpoint.")
    feedback: str | None = Field(None, description="Optional user feedback or instructions.")
    selected_paper_ids: list[str] | None = Field(
        None,
        description="Updated list of paper IDs when resuming from 'approve_papers'.",
    )
    edited_outline: list[str] | None = Field(
        None,
        description="Updated report outline sections when resuming from 'approve_outline'.",
    )
    selected_gaps: list[str] | None = Field(
        None,
        description="Selected/approved research gap titles when resuming from 'review_gaps'.",
    )


class AgentStepTrace(BaseModel):
    agent: str
    action: str
    status: Literal["completed", "skipped", "awaiting_approval", "failed"] = "completed"
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class CandidatePaper(BaseModel):
    paper_id: str
    title: str
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    relevance_score: float = 0.0
    rationale: str = ""


class CheckpointPayload(BaseModel):
    checkpoint_type: CheckpointType
    title: str
    instructions: str
    candidate_papers: list[CandidatePaper] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    research_gaps: list[dict[str, Any]] = Field(default_factory=list)
    code_snippet: str = ""


class CitationCheckItem(BaseModel):
    claim: str
    cited_paper_id: str | None = None
    verified: bool = False
    evidence_snippet: str = ""
    confidence: float = 0.0


class AgentRunResponse(BaseModel):
    thread_id: str
    goal: str
    status: WorkflowStatus
    model_used: str = ""
    plan: list[str] = Field(default_factory=list)
    selected_paper_ids: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    checkpoint: CheckpointPayload | None = None
    trace: list[AgentStepTrace] = Field(default_factory=list)
    comparison: dict[str, Any] | None = None
    literature_review: dict[str, Any] | None = None
    math_explanations: list[dict[str, Any]] = Field(default_factory=list)
    research_gaps: list[dict[str, Any]] = Field(default_factory=list)
    code_reproduction: str = ""
    code_execution_output: str = ""
    citations: list[CitationCheckItem] = Field(default_factory=list)
    final_report: str = ""


class AgentCapabilityItem(BaseModel):
    name: str
    role: str
    description: str


class AgentCapabilitiesResponse(BaseModel):
    agents: list[AgentCapabilityItem]
    checkpoints: list[str]
