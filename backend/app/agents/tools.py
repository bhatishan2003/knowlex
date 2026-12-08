"""
Specialized Research Agents / Tools:
1. Research Search Agent       - Search library & hybrid RAG retrieval
2. Paper Understanding Agent   - 12-dimension paper analysis
3. Comparison Agent            - Multi-paper methodology & results comparison
4. Literature Review Agent     - 7-section literature review & outline generation
5. Mathematical Agent          - Equation extraction & step-by-step explanation
6. Code Assistant Agent        - PyTorch/Python reproduction & safe sandboxed execution
7. Research Gap Agent          - Future research directions & gap synthesis
8. Citation Agent              - Claim verification against retrieved RAG evidence
"""

from __future__ import annotations

import contextlib
import io
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.paper import Paper
from app.rag.llm import call_llm_text, extract_json_from_llm
from app.rag.pipeline import retrieve_chunks
from app.services import discovery_service, intelligence_service

logger = get_logger("agents.tools")

AGENT_CAPABILITIES: list[dict[str, str]] = [
    {
        "name": "Research Search Agent",
        "role": "Library & Hybrid RAG Search",
        "description": "Searches the paper library and retrieves relevant chunks via hybrid RAG.",
    },
    {
        "name": "Paper Understanding Agent",
        "role": "Individual Paper Analysis",
        "description": "Extracts 12-dimension structured understanding for each selected paper.",
    },
    {
        "name": "Comparison Agent",
        "role": "Methodology Comparison",
        "description": "Builds comparative matrices and experimental caveats across papers.",
    },
    {
        "name": "Literature Review Agent",
        "role": "Literature Review & Synthesis",
        "description": "Generates structured outlines and 7-section literature reviews.",
    },
    {
        "name": "Mathematical Agent",
        "role": "Equation & Formulation Explainer",
        "description": "Explains core mathematical formulations, symbols, and derivations.",
    },
    {
        "name": "Code Assistant Agent",
        "role": "Methodology Reproduction",
        "description": "Generates reproducible Python/PyTorch snippets and executes after approval.",
    },
    {
        "name": "Research Gap Agent",
        "role": "Research Direction Discovery",
        "description": "Identifies recurring limitations and underexplored research gaps.",
    },
    {
        "name": "Citation Agent",
        "role": "Reference & Evidence Verification",
        "description": "Verifies report claims against retrieved paper chunks and references.",
    },
]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


async def research_search_agent(
    goal: str,
    db: AsyncSession,
    requested_paper_ids: list[str] | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """
    Search the paper library and hybrid RAG index to select and rank relevant papers.
    """
    stmt = select(Paper).where(Paper.status == "parsed").order_by(Paper.year.desc().nullslast())
    if requested_paper_ids:
        stmt = stmt.where(Paper.paper_id.in_(requested_paper_ids))

    result = await db.execute(stmt)
    papers = list(result.scalars().all())

    # Retrieve RAG chunks to score paper relevance semantically + lexically
    chunks = []
    try:
        chunks, _ = await retrieve_chunks(
            question=goal,
            top_k=top_k,
            paper_ids=requested_paper_ids or None,
            retrieval_mode="hybrid",
        )
    except Exception as exc:
        logger.warning("RAG retrieval in research_search_agent failed (falling back to DB): %s", exc)

    chunk_scores: dict[str, float] = {}
    evidence: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_scores[chunk.paper_id] = max(chunk_scores.get(chunk.paper_id, 0.0), float(chunk.score))
        evidence.append(
            {
                "paper_id": chunk.paper_id,
                "paper_title": chunk.paper_title,
                "section": chunk.section_path or chunk.section_heading or "",
                "page_start": chunk.page_start,
                "text": chunk.text[:500],
                "score": round(float(chunk.score), 4),
            }
        )

    goal_tokens = _tokenize(goal)
    candidates: list[dict[str, Any]] = []
    for p in papers:
        paper_tokens = _tokenize(
            f"{p.title} {p.abstract or ''} {' '.join(p.topics or [])} {' '.join(p.keywords or [])}"
        )
        overlap = len(goal_tokens & paper_tokens) / max(len(goal_tokens), 1)
        rag_score = chunk_scores.get(p.paper_id, 0.0)
        combined = round(0.6 * min(rag_score, 1.0) + 0.4 * overlap, 4)
        if requested_paper_ids and p.paper_id in requested_paper_ids:
            combined = max(combined, 0.85)
        rationale = (
            "Matched via hybrid RAG retrieval and metadata overlap"
            if rag_score > 0
            else "Matched via library metadata overlap"
        )
        candidates.append(
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "year": p.year,
                "authors": p.authors or [],
                "relevance_score": combined,
                "rationale": rationale,
            }
        )

    candidates.sort(key=lambda c: c["relevance_score"], reverse=True)
    if not requested_paper_ids:
        candidates = candidates[:6]

    return {
        "candidate_papers": candidates,
        "selected_paper_ids": [c["paper_id"] for c in candidates],
        "retrieved_evidence": evidence,
    }


async def paper_understanding_agent(
    paper_ids: list[str],
    db: AsyncSession,
) -> tuple[list[dict[str, Any]], str]:
    """
    Run 12-dimension understanding on each selected paper.
    """
    analyses: list[dict[str, Any]] = []
    model_used = "extractive-fallback"
    for pid in paper_ids:
        res = await intelligence_service.analyze_paper(pid, db)
        if res:
            model_used = res.model_used
            analyses.append(res.model_dump())
    return analyses, model_used


async def comparison_agent(
    goal: str,
    paper_ids: list[str],
    db: AsyncSession,
) -> dict[str, Any] | None:
    """
    Compare methodologies, architectures, datasets, and results across 2+ papers.
    """
    if len(paper_ids) < 2:
        return None
    comp = await intelligence_service.compare_papers(
        paper_ids=paper_ids,
        db=db,
        focus=goal,
    )
    return comp.model_dump()


async def mathematical_agent(
    goal: str,
    paper_ids: list[str],
    db: AsyncSession,
) -> list[dict[str, Any]]:
    """
    Explain key equations for up to 3 top papers.
    """
    explanations: list[dict[str, Any]] = []
    for pid in paper_ids[:3]:
        res = await intelligence_service.explain_math(paper_id=pid, db=db, focus=goal)
        if res:
            explanations.append(res.model_dump())
    return explanations


async def generate_outline_agent(
    goal: str,
    paper_analyses: list[dict[str, Any]],
    comparison_result: dict[str, Any] | None,
) -> tuple[list[str], str]:
    """
    Propose a structured comparative research report outline for human approval.
    """
    paper_titles = [a.get("title", a.get("paper_id", "Paper")) for a in paper_analyses]
    default_outline = [
        "1. Executive Summary & Research Scope",
        "2. Taxonomy & Paper Overview",
        "3. Comparative Analysis of Architectures & Methodologies",
        "4. Experimental Benchmarks, Results & Caveats",
        "5. Mathematical Formulations & Key Insights",
        "6. Open Challenges & Future Research Gaps",
        "7. Verified References & Evidence Appendix",
    ]

    system_prompt = (
        "You are Knowlex's Research Orchestrator. Propose a concise 6-7 section outline "
        "for a comparative research report. Return ONLY JSON: {\"outline\": [\"1. ...\", ...]}."
    )
    user_prompt = (
        f"Research Goal: {goal}\n"
        f"Selected Papers: {', '.join(paper_titles) or 'None'}\n"
        f"Has Comparison Table: {bool(comparison_result)}"
    )
    raw, model_used = await call_llm_text(system_prompt, user_prompt, temperature=0.2)
    parsed = extract_json_from_llm(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("outline"), list) and parsed["outline"]:
        return [str(s) for s in parsed["outline"][:10]], model_used
    return default_outline, model_used


async def literature_review_agent(
    goal: str,
    paper_ids: list[str],
    db: AsyncSession,
) -> dict[str, Any]:
    """
    Generate a structured literature review grounded in the selected papers.
    """
    try:
        review = await discovery_service.generate_literature_review(
            topic=goal,
            db=db,
            paper_ids=paper_ids or None,
        )
        return review.model_dump()
    except Exception as exc:
        logger.warning("literature_review_agent failed (using fallback): %s", exc)
        return {
            "topic": goal,
            "papers_included": len(paper_ids),
            "sections": {
                "abstract": f"Comparative research synthesis for: {goal}.",
                "introduction": f"Scope covers {len(paper_ids)} selected papers.",
                "thematic_grouping": "",
                "methodology_comparison": "",
                "key_findings": "",
                "limitations_and_gaps": "",
                "future_directions": "",
            },
            "citations": [],
            "model_used": "extractive-fallback",
        }


async def research_gap_agent(
    goal: str,
    paper_ids: list[str],
    db: AsyncSession,
) -> list[dict[str, Any]]:
    """
    Identify recurring limitations and suggest potential research directions.
    """
    try:
        gap_res = await discovery_service.identify_research_gaps(
            db=db,
            topic=goal,
            paper_ids=paper_ids or None,
        )
        return [g.model_dump() for g in gap_res.gaps]
    except Exception as exc:
        logger.warning("research_gap_agent failed (returning empty gaps): %s", exc)
        return []


async def code_assistant_agent(
    goal: str,
    paper_analyses: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Generate a self-contained, reproducible Python reference implementation
    demonstrating the core methodology (ready for human review before execution).
    """
    summaries = "\n".join(
        f"- {a.get('title', a.get('paper_id'))}: "
        f"arch={a.get('analysis', {}).get('architecture', 'N/A')}, "
        f"method={a.get('analysis', {}).get('methodology', 'N/A')}"
        for a in paper_analyses[:4]
    )
    system_prompt = (
        "You are Knowlex's Code Assistant Agent. Write a clean, self-contained Python 3 "
        "script (using only Python standard library `math` and `random`, no external packages) "
        "that demonstrates and benchmarks a minimal toy reproduction of the core algorithm "
        "for the research goal, printing clear summary metrics to stdout. "
        "Return ONLY Python code without markdown fences."
    )
    user_prompt = f"Goal: {goal}\nPapers:\n{summaries or 'General attention mechanism'}"
    raw, model_used = await call_llm_text(system_prompt, user_prompt, temperature=0.1)
    if raw:
        cleaned = re.sub(r"^```(?:python)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
        return cleaned.strip(), model_used

    fallback_code = (
        "import math\n\n"
        "def scaled_dot_product_attention(q, k, v):\n"
        "    d_k = len(q[0])\n"
        "    scores = [[sum(qi[j] * kj[j] for j in range(d_k)) / math.sqrt(d_k) for kj in k] for qi in q]\n"
        "    weights = []\n"
        "    for row in scores:\n"
        "        m = max(row)\n"
        "        exps = [math.exp(x - m) for x in row]\n"
        "        s = sum(exps)\n"
        "        weights.append([e / s for e in exps])\n"
        "    out = [\n"
        "        [sum(w[t] * v[t][c] for t in range(len(v))) for c in range(len(v[0]))]\n"
        "        for w in weights\n"
        "    ]\n"
        "    return out, weights\n\n"
        "q = [[1.0, 0.0], [0.0, 1.0]]\n"
        "k = [[1.0, 0.0], [0.0, 1.0]]\n"
        "v = [[10.0, 1.0], [2.0, 20.0]]\n"
        "out, w = scaled_dot_product_attention(q, k, v)\n"
        "print('Attention output:', [[round(x, 3) for x in row] for row in out])\n"
    )
    return fallback_code, "extractive-fallback"


def execute_approved_code(code: str) -> str:
    """
    Execute human-approved Python reproduction code in a restricted built-in namespace.
    Blocks dangerous imports/builtins while allowing safe math/print verification.
    """
    if not code.strip():
        return "No code provided."

    forbidden_tokens = ("import os", "import sys", "subprocess", "open(", "__import__", "eval(", "exec(")
    lowered = code.lower()
    for tok in forbidden_tokens:
        if tok in lowered:
            return f"Execution blocked by safety policy: disallowed construct '{tok}'."

    allowed_modules = {"math", "random", "statistics", "collections", "itertools"}

    def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name not in allowed_modules:
            raise ImportError(f"Module '{name}' is not permitted in sandbox.")
        return __import__(name, *args, **kwargs)

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "dict": dict,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "round": round,
        "sum": sum,
        "zip": zip,
        "__import__": _safe_import,
    }
    stdout_buf = io.StringIO()
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code, "<knowlex_reproduction>", "exec"), ns)
        output = stdout_buf.getvalue().strip()
        return output or "(Executed successfully with no stdout output)"
    except Exception as exc:
        return f"Execution error: {type(exc).__name__}: {exc}"


async def citation_agent(
    draft_report: str,
    paper_analyses: list[dict[str, Any]],
    retrieved_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Verify key claims in the draft report against retrieved RAG evidence and paper analyses.
    """
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", draft_report)
        if len(s.strip()) > 35 and not s.strip().startswith("#")
    ][:8]

    corpus: list[tuple[str, str]] = []
    for ev in retrieved_evidence:
        corpus.append((ev.get("paper_id", ""), f"{ev.get('paper_title', '')} {ev.get('text', '')}"))
    for a in paper_analyses:
        pid = a.get("paper_id", "")
        analysis = a.get("analysis", {})
        text = " ".join(str(v) for v in analysis.values() if v)
        corpus.append((pid, f"{a.get('title', '')} {text}"))

    checks: list[dict[str, Any]] = []
    for sent in sentences:
        sent_tokens = _tokenize(sent)
        best_pid: str | None = None
        best_score = 0.0
        best_snippet = ""
        for pid, doc_text in corpus:
            doc_tokens = _tokenize(doc_text)
            if not sent_tokens:
                continue
            overlap = len(sent_tokens & doc_tokens) / len(sent_tokens)
            if overlap > best_score:
                best_score = overlap
                best_pid = pid
                best_snippet = doc_text[:220]
        checks.append(
            {
                "claim": sent[:260],
                "cited_paper_id": best_pid,
                "verified": best_score >= 0.25,
                "evidence_snippet": best_snippet,
                "confidence": round(min(best_score * 1.4, 1.0), 3),
            }
        )
    return checks
