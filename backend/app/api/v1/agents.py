"""
API v1 Router — Agentic Research Assistant (LangGraph + HITL).

Orchestrator & Specialized Agents (/agents/capabilities)
Multi-Step Research Workflow (/agents/run)
Human-in-the-Loop Checkpoints (/agents/resume, /agents/runs/{thread_id})
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents import graph as agent_graph
from app.agents.tools import AGENT_CAPABILITIES
from app.db.session import get_db
from app.schemas.agent import (
    AgentCapabilitiesResponse,
    AgentCapabilityItem,
    AgentResumeRequest,
    AgentRunRequest,
    AgentRunResponse,
)

router = APIRouter(prefix="/agents", tags=["Agentic Research Assistant"])


@router.get(
    "/capabilities",
    response_model=AgentCapabilitiesResponse,
    summary="List specialized research agents and HITL checkpoints",
)
async def get_capabilities() -> AgentCapabilitiesResponse:
    return AgentCapabilitiesResponse(
        agents=[AgentCapabilityItem(**item) for item in AGENT_CAPABILITIES],
        checkpoints=[
            "approve_papers",
            "approve_outline",
            "review_gaps",
            "approve_code",
        ],
    )


@router.post(
    "/run",
    response_model=AgentRunResponse,
    summary="Start a multi-step LangGraph research workflow",
)
async def run_research(
    payload: AgentRunRequest,
    db: AsyncSession = Depends(get_db),
) -> AgentRunResponse:
    return await agent_graph.run_research_workflow(payload=payload, db=db)


@router.post(
    "/resume",
    response_model=AgentRunResponse,
    summary="Resume a paused workflow from a human-in-the-loop checkpoint",
)
async def resume_research(
    payload: AgentResumeRequest,
    db: AsyncSession = Depends(get_db),
) -> AgentRunResponse:
    existing = await agent_graph.get_workflow_state(payload.thread_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow thread '{payload.thread_id}' not found.",
        )
    return await agent_graph.resume_research_workflow(payload=payload, db=db)


@router.get(
    "/runs/{thread_id}",
    response_model=AgentRunResponse,
    summary="Get current state and execution trace of a research workflow",
)
async def get_run_state(thread_id: str) -> AgentRunResponse:
    state = await agent_graph.get_workflow_state(thread_id)
    if not state:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow thread '{thread_id}' not found.",
        )
    return state
