"""
LangGraph Orchestrator with Specialized Agents & Human-in-the-Loop Checkpoints.

Workflow Graph:
  orchestrator_plan
    -> research_search
    -> human_approve_papers (HITL #1)
    -> analyze_and_compare (Paper Agent + Comparison Agent + optional Math Agent)
    -> generate_outline
    -> human_approve_outline (HITL #2)
    -> draft_and_discover (Literature Review Agent + optional Gap Agent + optional Code Agent)
    -> human_review_gaps (HITL #3, if gaps generated)
    -> human_approve_code (HITL #4, if code generated)
    -> execute_code (if code approved)
    -> verify_citations (Citation Agent)
    -> synthesize_final
"""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.state import ResearchState
from app.agents.tools import (
    citation_agent,
    code_assistant_agent,
    comparison_agent,
    execute_approved_code,
    generate_outline_agent,
    literature_review_agent,
    mathematical_agent,
    paper_understanding_agent,
    research_gap_agent,
    research_search_agent,
)
from app.core.logging import get_logger
from app.rag.llm import call_llm_text
from app.schemas.agent import (
    AgentResumeRequest,
    AgentRunRequest,
    AgentRunResponse,
    AgentStepTrace,
    CandidatePaper,
    CheckpointPayload,
    CitationCheckItem,
)

logger = get_logger("agents.graph")

_CHECKPOINTER = MemorySaver()


def _append_trace(
    state: ResearchState,
    agent: str,
    action: str,
    status: str = "completed",
    summary: str = "",
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "agent": agent,
            "action": action,
            "status": status,
            "summary": summary,
            "details": details or {},
        }
    )
    return trace


def _get_db(config: RunnableConfig) -> AsyncSession:
    configurable = config.get("configurable") or {}
    db = configurable.get("db")
    if db is None:
        raise RuntimeError("AsyncSession 'db' missing from LangGraph RunnableConfig.")
    return db


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------


async def orchestrator_plan_node(state: ResearchState) -> dict[str, Any]:
    goal = state["goal"]
    plan = [
        "1. Research Search Agent: Retrieve & rank relevant papers from library and Qdrant",
        "2. HITL Checkpoint: Approve selected papers",
        "3. Paper Understanding & Comparison Agents: Analyze 12 dimensions & compare methodologies",
    ]
    if state.get("include_math"):
        plan.append("4. Mathematical Agent: Extract & explain core equations")
    plan.extend(
        [
            "5. Literature Review Agent: Propose report outline",
            "6. HITL Checkpoint: Approve report outline",
            "7. Literature Review Agent: Draft comparative synthesis",
        ]
    )
    if state.get("include_gaps", True):
        plan.append("8. Research Gap Agent + HITL Checkpoint: Identify & review research gaps")
    if state.get("include_code"):
        plan.append("9. Code Assistant Agent + HITL Checkpoint: Generate & approve code execution")
    plan.append("10. Citation Agent: Verify claims against retrieved evidence & finalize report")

    trace = _append_trace(
        state,
        agent="Orchestrator",
        action="decompose_goal",
        summary=f"Decomposed goal '{goal[:80]}' into {len(plan)} workflow steps.",
        details={"steps": len(plan)},
    )
    return {"plan": plan, "trace": trace}


async def research_search_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    db = _get_db(config)
    res = await research_search_agent(
        goal=state["goal"],
        db=db,
        requested_paper_ids=state.get("requested_paper_ids") or None,
    )
    candidates = res["candidate_papers"]
    selected = res["selected_paper_ids"]
    trace = _append_trace(
        state,
        agent="Research Search Agent",
        action="search_library_and_rag",
        summary=f"Found {len(candidates)} candidate papers and {len(res['retrieved_evidence'])} RAG chunks.",
        details={"paper_ids": selected},
    )
    return {
        "candidate_papers": candidates,
        "selected_paper_ids": selected,
        "retrieved_evidence": res["retrieved_evidence"],
        "trace": trace,
    }


async def human_approve_papers_node(state: ResearchState) -> dict[str, Any]:
    candidates = state.get("candidate_papers") or []
    selected = state.get("selected_paper_ids") or []
    if state.get("auto_approve"):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="approve_papers",
            summary=f"Auto-approved {len(selected)} selected papers.",
        )
        return {"selected_paper_ids": selected, "trace": trace}

    decision = interrupt(
        {
            "checkpoint_type": "approve_papers",
            "title": "Approve Selected Papers",
            "instructions": "Review and confirm the papers to include in the comparative analysis.",
            "candidate_papers": candidates,
        }
    )
    if isinstance(decision, dict) and not decision.get("approved", True):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="approve_papers",
            status="skipped",
            summary="Workflow cancelled by user at paper approval.",
        )
        return {
            "status": "cancelled",
            "cancelled_reason": decision.get("feedback") or "Cancelled at paper approval.",
            "trace": trace,
        }

    chosen = (
        decision.get("selected_paper_ids")
        if isinstance(decision, dict) and decision.get("selected_paper_ids")
        else selected
    )
    trace = _append_trace(
        state,
        agent="HITL Checkpoint",
        action="approve_papers",
        summary=f"User approved {len(chosen)} papers.",
        details={"selected_paper_ids": chosen},
    )
    return {"selected_paper_ids": chosen, "trace": trace}


async def analyze_and_compare_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    db = _get_db(config)
    paper_ids = state.get("selected_paper_ids") or []
    analyses, model_used = await paper_understanding_agent(paper_ids, db)
    comp = await comparison_agent(state["goal"], paper_ids, db)
    math_exps: list[dict[str, Any]] = []
    if state.get("include_math") and paper_ids:
        math_exps = await mathematical_agent(state["goal"], paper_ids, db)

    trace = _append_trace(
        state,
        agent="Paper & Comparison Agents",
        action="analyze_and_compare",
        summary=(
            f"Analyzed {len(analyses)} papers"
            + (", built comparison matrix" if comp else "")
            + (f", explained math for {len(math_exps)} papers" if math_exps else "")
            + "."
        ),
    )
    return {
        "paper_analyses": analyses,
        "comparison_result": comp,
        "math_explanations": math_exps,
        "model_used": model_used,
        "trace": trace,
    }


async def generate_outline_node(state: ResearchState) -> dict[str, Any]:
    outline, model_used = await generate_outline_agent(
        goal=state["goal"],
        paper_analyses=state.get("paper_analyses") or [],
        comparison_result=state.get("comparison_result"),
    )
    trace = _append_trace(
        state,
        agent="Literature Review Agent",
        action="generate_outline",
        summary=f"Prepared {len(outline)}-section comparative report outline.",
        details={"outline": outline},
    )
    return {
        "outline": outline,
        "model_used": state.get("model_used") or model_used,
        "trace": trace,
    }


async def human_approve_outline_node(state: ResearchState) -> dict[str, Any]:
    outline = state.get("outline") or []
    if state.get("auto_approve"):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="approve_outline",
            summary=f"Auto-approved {len(outline)}-section outline.",
        )
        return {"outline": outline, "trace": trace}

    decision = interrupt(
        {
            "checkpoint_type": "approve_outline",
            "title": "Approve Report Outline",
            "instructions": "Review or edit the proposed report outline before drafting.",
            "outline": outline,
        }
    )
    if isinstance(decision, dict) and not decision.get("approved", True):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="approve_outline",
            status="skipped",
            summary="Workflow cancelled by user at outline approval.",
        )
        return {
            "status": "cancelled",
            "cancelled_reason": decision.get("feedback") or "Cancelled at outline approval.",
            "trace": trace,
        }

    final_outline = (
        decision.get("edited_outline")
        if isinstance(decision, dict) and decision.get("edited_outline")
        else outline
    )
    trace = _append_trace(
        state,
        agent="HITL Checkpoint",
        action="approve_outline",
        summary=f"User approved {len(final_outline)}-section outline.",
    )
    return {"outline": final_outline, "trace": trace}


async def draft_and_discover_node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
    db = _get_db(config)
    paper_ids = state.get("selected_paper_ids") or []
    lit_review = await literature_review_agent(state["goal"], paper_ids, db)

    gaps: list[dict[str, Any]] = []
    if state.get("include_gaps", True):
        gaps = await research_gap_agent(state["goal"], paper_ids, db)

    code_snippet = ""
    if state.get("include_code"):
        code_snippet, _ = await code_assistant_agent(
            state["goal"], state.get("paper_analyses") or []
        )

    # Compose draft report from outline + literature review + comparison
    sections = lit_review.get("sections", {})
    draft_parts = [f"# Research Report: {state['goal']}\n"]
    if state.get("outline"):
        draft_parts.append("## Approved Outline\n" + "\n".join(f"- {s}" for s in state["outline"]))
    for key, label in [
        ("abstract", "Executive Summary"),
        ("introduction", "Introduction & Scope"),
        ("thematic_grouping", "Thematic Grouping of Papers"),
        ("methodology_comparison", "Methodology Comparison"),
        ("key_findings", "Key Findings"),
        ("limitations_and_gaps", "Limitations & Open Challenges"),
        ("future_directions", "Future Directions"),
    ]:
        val = sections.get(key)
        if val:
            draft_parts.append(f"## {label}\n{val}")

    draft_report = "\n\n".join(draft_parts)
    trace = _append_trace(
        state,
        agent="Literature, Gap & Code Agents",
        action="draft_and_discover",
        summary=(
            f"Drafted literature review ({len(draft_report)} chars)"
            + (f", identified {len(gaps)} research gaps" if gaps else "")
            + (", generated reproduction code" if code_snippet else "")
            + "."
        ),
    )
    return {
        "literature_review": lit_review,
        "draft_report": draft_report,
        "research_gaps": gaps,
        "selected_gaps": [g.get("gap_title") or g.get("title", "") for g in gaps],
        "code_reproduction": code_snippet,
        "trace": trace,
    }


async def human_review_gaps_node(state: ResearchState) -> dict[str, Any]:
    gaps = state.get("research_gaps") or []
    if not gaps or state.get("auto_approve"):
        if gaps and state.get("auto_approve"):
            trace = _append_trace(
                state,
                agent="HITL Checkpoint",
                action="review_gaps",
                summary=f"Auto-approved {len(gaps)} research gap suggestions.",
            )
            return {"trace": trace}
        return {}

    decision = interrupt(
        {
            "checkpoint_type": "review_gaps",
            "title": "Review Research Gap Suggestions",
            "instructions": "Select or approve which research gaps to highlight in the final report.",
            "research_gaps": gaps,
        }
    )
    if isinstance(decision, dict) and not decision.get("approved", True):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="review_gaps",
            status="skipped",
            summary="User opted to exclude suggested research gaps.",
        )
        return {"selected_gaps": [], "trace": trace}

    chosen_gaps = (
        decision.get("selected_gaps")
        if isinstance(decision, dict) and decision.get("selected_gaps") is not None
        else [g.get("gap_title") or g.get("title", "") for g in gaps]
    )
    trace = _append_trace(
        state,
        agent="HITL Checkpoint",
        action="review_gaps",
        summary=f"User approved {len(chosen_gaps)} research gaps.",
    )
    return {"selected_gaps": chosen_gaps, "trace": trace}


async def human_approve_code_node(state: ResearchState) -> dict[str, Any]:
    code = state.get("code_reproduction") or ""
    if not code:
        return {"code_approved": False}
    if state.get("auto_approve"):
        trace = _append_trace(
            state,
            agent="HITL Checkpoint",
            action="approve_code",
            summary="Auto-approved reproduction code execution.",
        )
        return {"code_approved": True, "trace": trace}

    decision = interrupt(
        {
            "checkpoint_type": "approve_code",
            "title": "Approve Code Prior to Execution",
            "instructions": "Inspect the generated reproduction script before sandboxed execution.",
            "code_snippet": code,
        }
    )
    approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
    trace = _append_trace(
        state,
        agent="HITL Checkpoint",
        action="approve_code",
        status="completed" if approved else "skipped",
        summary="Code approved for execution." if approved else "Code execution declined by user.",
    )
    return {
        "code_approved": approved,
        "code_execution_output": "" if approved else "Execution declined by user.",
        "trace": trace,
    }


async def execute_code_node(state: ResearchState) -> dict[str, Any]:
    if not state.get("code_approved") or not state.get("code_reproduction"):
        return {}
    output = execute_approved_code(state["code_reproduction"])
    trace = _append_trace(
        state,
        agent="Code Assistant Agent",
        action="execute_code",
        summary=f"Executed approved reproduction script ({len(output)} chars output).",
    )
    return {"code_execution_output": output, "trace": trace}


async def verify_citations_node(state: ResearchState) -> dict[str, Any]:
    checks = await citation_agent(
        draft_report=state.get("draft_report") or "",
        paper_analyses=state.get("paper_analyses") or [],
        retrieved_evidence=state.get("retrieved_evidence") or [],
    )
    verified_count = sum(1 for c in checks if c.get("verified"))
    trace = _append_trace(
        state,
        agent="Citation Agent",
        action="verify_citations",
        summary=f"Verified {verified_count}/{len(checks)} report claims against paper evidence.",
    )
    return {"citation_verification": checks, "trace": trace}


async def synthesize_final_node(state: ResearchState) -> dict[str, Any]:
    draft = state.get("draft_report") or ""
    comp = state.get("comparison_result")
    selected_gap_titles = set(state.get("selected_gaps") or [])
    gaps = [
        g
        for g in (state.get("research_gaps") or [])
        if not selected_gap_titles or (g.get("gap_title") or g.get("title")) in selected_gap_titles
    ]
    checks = state.get("citation_verification") or []

    extra_sections: list[str] = []
    if comp and comp.get("comparison_table"):
        rows = comp["comparison_table"]
        pids = list((comp.get("paper_titles") or {}).keys())
        header = "| Dimension | " + " | ".join(comp["paper_titles"].get(p, p) for p in pids) + " |"
        sep = "|---|" + "|".join("---" for _ in pids) + "|"
        body = [
            "| "
            + r.get("property", "")
            + " | "
            + " | ".join(str((r.get("values") or {}).get(p, "N/A")) for p in pids)
            + " |"
            for r in rows
        ]
        extra_sections.append("## Comparative Matrix\n" + "\n".join([header, sep, *body]))
        if comp.get("synthesis"):
            extra_sections.append(f"### Comparative Synthesis\n{comp['synthesis']}")

    if state.get("math_explanations"):
        math_md = []
        for m in state["math_explanations"]:
            math_md.append(f"### {m.get('paper_title', m.get('paper_id'))}")
            if m.get("formulas_extracted"):
                math_md.append("**Formulas:** " + ", ".join(f"`{f}`" for f in m["formulas_extracted"][:5]))
            if m.get("explanation"):
                math_md.append(m["explanation"])
        extra_sections.append("## Mathematical Formulations\n" + "\n\n".join(math_md))

    if gaps and (state.get("selected_gaps") != []):
        gap_md = "\n".join(
            f"- **{g.get('gap_title') or g.get('title', 'Gap')}**: {g.get('description', '')}" for g in gaps
        )
        extra_sections.append(f"## Approved Research Gaps\n{gap_md}")

    if state.get("code_reproduction"):
        code_block = f"```python\n{state['code_reproduction']}\n```"
        out_block = (
            f"\n\n**Execution Output:**\n```\n{state['code_execution_output']}\n```"
            if state.get("code_execution_output")
            else ""
        )
        extra_sections.append(f"## Reproducible Implementation\n{code_block}{out_block}")

    if checks:
        verified_n = sum(1 for c in checks if c.get("verified"))
        cit_md = "\n".join(
            f"- [{'VERIFIED' if c.get('verified') else 'UNVERIFIED'}] "
            f"{c.get('claim', '')[:140]} (Paper: `{c.get('cited_paper_id') or 'N/A'}`, "
            f"Confidence: {c.get('confidence', 0.0):.2f})"
            for c in checks
        )
        extra_sections.append(
            f"## Citation Verification ({verified_n}/{len(checks)} Verified)\n{cit_md}"
        )

    final_report = "\n\n".join([draft, *extra_sections]).strip()

    # Optional LLM polish if an LLM key is configured
    sys_prompt = (
        "You are Knowlex's Final Synthesis Layer. Lightly polish formatting if needed, "
        "preserving all sections, tables, code blocks, and citation verification notes."
    )
    if len(final_report) < 12000:
        polished, model_used = await call_llm_text(sys_prompt, final_report, temperature=0.1)
        if polished:
            final_report = polished
    else:
        model_used = state.get("model_used") or "extractive-fallback"

    trace = _append_trace(
        state,
        agent="Orchestrator",
        action="synthesize_final",
        summary=f"Compiled final research report ({len(final_report)} chars).",
    )
    return {
        "final_report": final_report,
        "model_used": state.get("model_used") or model_used,
        "status": "completed",
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Conditional Edges
# ---------------------------------------------------------------------------


def _route_after_papers(state: ResearchState) -> str:
    return END if state.get("status") == "cancelled" else "analyze_and_compare"


def _route_after_outline(state: ResearchState) -> str:
    return END if state.get("status") == "cancelled" else "draft_and_discover"


def _route_after_code_approval(state: ResearchState) -> str:
    return "execute_code" if state.get("code_approved") else "verify_citations"


# ---------------------------------------------------------------------------
# Graph Builder & Public Service API
# ---------------------------------------------------------------------------


def build_research_graph() -> Any:
    builder = StateGraph(ResearchState)

    builder.add_node("orchestrator_plan", orchestrator_plan_node)
    builder.add_node("research_search", research_search_node)
    builder.add_node("human_approve_papers", human_approve_papers_node)
    builder.add_node("analyze_and_compare", analyze_and_compare_node)
    builder.add_node("generate_outline", generate_outline_node)
    builder.add_node("human_approve_outline", human_approve_outline_node)
    builder.add_node("draft_and_discover", draft_and_discover_node)
    builder.add_node("human_review_gaps", human_review_gaps_node)
    builder.add_node("human_approve_code", human_approve_code_node)
    builder.add_node("execute_code", execute_code_node)
    builder.add_node("verify_citations", verify_citations_node)
    builder.add_node("synthesize_final", synthesize_final_node)

    builder.add_edge(START, "orchestrator_plan")
    builder.add_edge("orchestrator_plan", "research_search")
    builder.add_edge("research_search", "human_approve_papers")
    builder.add_conditional_edges(
        "human_approve_papers",
        _route_after_papers,
        {END: END, "analyze_and_compare": "analyze_and_compare"},
    )
    builder.add_edge("analyze_and_compare", "generate_outline")
    builder.add_edge("generate_outline", "human_approve_outline")
    builder.add_conditional_edges(
        "human_approve_outline",
        _route_after_outline,
        {END: END, "draft_and_discover": "draft_and_discover"},
    )
    builder.add_edge("draft_and_discover", "human_review_gaps")
    builder.add_edge("human_review_gaps", "human_approve_code")
    builder.add_conditional_edges(
        "human_approve_code",
        _route_after_code_approval,
        {"execute_code": "execute_code", "verify_citations": "verify_citations"},
    )
    builder.add_edge("execute_code", "verify_citations")
    builder.add_edge("verify_citations", "synthesize_final")
    builder.add_edge("synthesize_final", END)

    return builder.compile(checkpointer=_CHECKPOINTER)


RESEARCH_GRAPH = build_research_graph()


def _format_graph_output(thread_id: str, result: dict[str, Any]) -> AgentRunResponse:
    interrupts = result.get("__interrupt__") or []
    checkpoint_payload: CheckpointPayload | None = None
    status = result.get("status") or "completed"

    if interrupts:
        status = "awaiting_approval"
        raw_val = getattr(interrupts[0], "value", interrupts[0])
        if isinstance(raw_val, dict):
            checkpoint_payload = CheckpointPayload(
                checkpoint_type=raw_val["checkpoint_type"],
                title=raw_val.get("title", "Approval Required"),
                instructions=raw_val.get("instructions", ""),
                candidate_papers=[
                    CandidatePaper(**c) for c in (raw_val.get("candidate_papers") or [])
                ],
                outline=raw_val.get("outline") or [],
                research_gaps=raw_val.get("research_gaps") or [],
                code_snippet=raw_val.get("code_snippet", ""),
            )

    return AgentRunResponse(
        thread_id=thread_id,
        goal=result.get("goal", ""),
        status=status,
        model_used=result.get("model_used", ""),
        plan=result.get("plan") or [],
        selected_paper_ids=result.get("selected_paper_ids") or [],
        outline=result.get("outline") or [],
        checkpoint=checkpoint_payload,
        trace=[AgentStepTrace(**t) for t in (result.get("trace") or [])],
        comparison=result.get("comparison_result"),
        literature_review=result.get("literature_review"),
        math_explanations=result.get("math_explanations") or [],
        research_gaps=result.get("research_gaps") or [],
        code_reproduction=result.get("code_reproduction", ""),
        code_execution_output=result.get("code_execution_output", ""),
        citations=[CitationCheckItem(**c) for c in (result.get("citation_verification") or [])],
        final_report=result.get("final_report", ""),
    )


async def run_research_workflow(
    payload: AgentRunRequest,
    db: AsyncSession,
) -> AgentRunResponse:
    thread_id = f"res_{uuid.uuid4().hex[:12]}"
    initial_state: ResearchState = {
        "thread_id": thread_id,
        "goal": payload.goal,
        "requested_paper_ids": payload.paper_ids or [],
        "auto_approve": payload.auto_approve,
        "include_math": payload.include_math,
        "include_code": payload.include_code,
        "include_gaps": payload.include_gaps,
        "trace": [],
    }
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "db": db}}
    result = await RESEARCH_GRAPH.ainvoke(initial_state, config=config)
    return _format_graph_output(thread_id, result)


async def resume_research_workflow(
    payload: AgentResumeRequest,
    db: AsyncSession,
) -> AgentRunResponse:
    config: RunnableConfig = {"configurable": {"thread_id": payload.thread_id, "db": db}}
    resume_data = {
        "approved": payload.approved,
        "feedback": payload.feedback,
        "selected_paper_ids": payload.selected_paper_ids,
        "edited_outline": payload.edited_outline,
        "selected_gaps": payload.selected_gaps,
    }
    result = await RESEARCH_GRAPH.ainvoke(Command(resume=resume_data), config=config)
    return _format_graph_output(payload.thread_id, result)


async def get_workflow_state(thread_id: str) -> AgentRunResponse | None:
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    snapshot = await RESEARCH_GRAPH.aget_state(config)
    if not snapshot or not snapshot.values:
        return None
    values = dict(snapshot.values)
    if snapshot.tasks:
        interrupts = []
        for t in snapshot.tasks:
            interrupts.extend(getattr(t, "interrupts", []) or [])
        if interrupts:
            values["__interrupt__"] = interrupts
    return _format_graph_output(thread_id, values)
