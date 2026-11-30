"""
Phase 5: Research Intelligence Service.

5.1 Individual Paper Analyzer (12 structured analytical dimensions)
5.2 Multi-Paper Comparison (with experimental caveats)
5.3 Mathematical Explainer (formula extraction + step-by-step intuition)
5.4 Architecture Visualizer (Mermaid flowchart generation)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.logging import get_logger
from app.models.paper import Paper
from app.rag.llm import call_llm_text, extract_json_from_llm
from app.schemas.intelligence import (
    ArchitectureDiagramResponse,
    ComparisonResponse,
    ComparisonRow,
    MathExplainResponse,
    PaperAnalysis,
    PaperAnalysisResponse,
)

logger = get_logger("services.intelligence")


def _build_paper_digest(paper: Paper, max_chars: int = 9000) -> str:
    """Assemble a concise, high-signal digest of a paper for LLM analysis."""
    parts = [
        f"Title: {paper.title}",
        f"Authors: {', '.join(paper.authors or ['Unknown'])}",
        f"Year: {paper.year or 'Unknown'}",
    ]
    if paper.abstract:
        parts.append(f"Abstract:\n{paper.abstract.strip()}")

    sections = sorted(paper.sections or [], key=lambda s: s.order_index)
    remaining = max_chars - sum(len(p) for p in parts)

    for sec in sections:
        if remaining <= 200:
            break
        body = (sec.content or "").strip()
        if not body:
            continue
        snippet = body[: min(len(body), 1200, remaining)]
        parts.append(f"## {sec.heading}\n{snippet}")
        remaining -= len(snippet) + len(sec.heading) + 5

    return "\n\n".join(parts)


def _fallback_analysis(paper: Paper) -> PaperAnalysis:
    """Deterministic fallback when no external LLM key is configured."""
    sections = sorted(paper.sections or [], key=lambda s: s.order_index)

    def _find_sec(*keywords: str) -> str:
        for s in sections:
            h = s.heading.lower()
            if any(k in h for k in keywords) and (s.content or "").strip():
                return (s.content or "").strip()[:400]
        return "Not explicitly extracted (configure GROQ_API_KEY/LLM for full synthesis)."

    return PaperAnalysis(
        research_problem=(paper.abstract or _find_sec("intro", "problem"))[:400],
        motivation=_find_sec("intro", "background", "motivation"),
        research_gap=_find_sec("related", "background", "intro"),
        contributions=(paper.abstract or _find_sec("intro", "contribution"))[:400],
        methodology=_find_sec("method", "approach", "algorithm", "model"),
        architecture=_find_sec("architecture", "model", "network", "encoder"),
        training_objective=_find_sec("train", "objective", "loss", "optimization"),
        dataset=_find_sec("dataset", "data", "experiment"),
        evaluation=_find_sec("eval", "metric", "experiment"),
        results=_find_sec("result", "experiment", "ablation"),
        limitations=_find_sec("limitation", "discussion", "conclusion"),
        future_work=_find_sec("future", "conclusion"),
    )


# ---------------------------------------------------------------------------
# 5.1 Individual Paper Analyzer
# ---------------------------------------------------------------------------


async def analyze_paper(
    paper_id: str,
    db: AsyncSession,
    force: bool = False,
) -> PaperAnalysisResponse | None:
    """Generate (or return cached) 12-dimension structured JSON analysis for a paper."""
    result = await db.execute(
        select(Paper).where(Paper.paper_id == paper_id).options(selectinload(Paper.sections))
    )
    paper = result.scalar_one_or_none()
    if not paper:
        return None

    if paper.analysis and not force:
        return PaperAnalysisResponse(
            paper_id=paper.paper_id,
            title=paper.title,
            model_used="cached",
            analysis=PaperAnalysis(**paper.analysis),
            updated_at=paper.analysis_updated_at,
        )

    digest = _build_paper_digest(paper)
    system = (
        "You are an expert scientific literature analyst. Extract structured insights from the "
        "research paper into ONLY a valid JSON object with exactly these 12 string keys:\n"
        "research_problem, motivation, research_gap, contributions, methodology, architecture, "
        "training_objective, dataset, evaluation, results, limitations, future_work.\n"
        "Be concise, technical, and grounded strictly in the paper text."
    )
    raw, model_used = await call_llm_text(system, digest, temperature=0.1)
    parsed_json = extract_json_from_llm(raw)

    if isinstance(parsed_json, dict):
        # Coerce all values to strings
        clean_data = {
            k: str(parsed_json.get(k) or "Not specified in paper.").strip()
            for k in PaperAnalysis.model_fields
        }
        analysis = PaperAnalysis(**clean_data)
    else:
        analysis = _fallback_analysis(paper)
        model_used = "extractive-fallback"

    now = datetime.now(timezone.utc)
    paper.analysis = analysis.model_dump()
    paper.analysis_updated_at = now
    await db.flush()

    return PaperAnalysisResponse(
        paper_id=paper.paper_id,
        title=paper.title,
        model_used=model_used,
        analysis=analysis,
        updated_at=now,
    )


async def analyze_all_papers(db: AsyncSession, force: bool = False) -> list[PaperAnalysisResponse]:
    """Analyze all parsed papers that don't yet have cached analysis (or all if force=True)."""
    result = await db.execute(select(Paper.paper_id).where(Paper.status == "parsed"))
    paper_ids = list(result.scalars().all())
    responses: list[PaperAnalysisResponse] = []
    for pid in paper_ids:
        res = await analyze_paper(pid, db, force=force)
        if res:
            responses.append(res)
    return responses


# ---------------------------------------------------------------------------
# 5.2 Multi-Paper Comparison
# ---------------------------------------------------------------------------


async def compare_papers(
    paper_ids: list[str],
    db: AsyncSession,
    focus: str | None = None,
) -> ComparisonResponse:
    """Compare 2+ papers across architectures, objectives, datasets, metrics, and results."""
    analyses: list[PaperAnalysisResponse] = []
    for pid in paper_ids:
        res = await analyze_paper(pid, db, force=False)
        if res:
            analyses.append(res)

    paper_titles = {a.paper_id: a.title for a in analyses}
    if len(analyses) < 2:
        return ComparisonResponse(
            paper_titles=paper_titles,
            comparison_table=[],
            experimental_caveats="At least 2 valid parsed papers are required for comparison.",
            synthesis="",
            model_used="none",
        )

    # Build structured comparison context
    context_blocks = []
    for a in analyses:
        d = a.analysis.model_dump()
        context_blocks.append(
            f"Paper ID: {a.paper_id}\nTitle: {a.title}\n"
            + "\n".join(f"- {k}: {v}" for k, v in d.items())
        )

    system = (
        "You are an expert AI researcher comparing multiple papers. Return ONLY a valid JSON object "
        "with keys:\n"
        "- comparison_rows: list of {property: string, values: {<paper_id>: string}} covering "
        "Architecture, Main Mechanism, Training Objective / Loss, Datasets, Evaluation Metrics, "
        "Key Results, Computational Requirements.\n"
        "- experimental_caveats: string explaining why reported numbers may not be directly comparable "
        "(different datasets, splits, hardware, parameter counts, or evaluation protocols).\n"
        "- synthesis: concise 1-2 paragraph comparative takeaway."
    )
    user = (
        f"Focus: {focus or 'General architectural, methodological, and experimental comparison'}\n\n"
        + "\n\n---\n\n".join(context_blocks)
    )
    raw, model_used = await call_llm_text(system, user, temperature=0.2)
    parsed = extract_json_from_llm(raw)

    if isinstance(parsed, dict) and isinstance(parsed.get("comparison_rows"), list):
        rows = [
            ComparisonRow(
                property=str(r.get("property", "Property")),
                values={str(k): str(v) for k, v in (r.get("values") or {}).items()},
            )
            for r in parsed["comparison_rows"]
        ]
        caveats = str(parsed.get("experimental_caveats") or "")
        synthesis = str(parsed.get("synthesis") or "")
    else:
        # Deterministic fallback table directly from the 12-dimension analyses
        props = [
            ("Architecture", "architecture"),
            ("Methodology", "methodology"),
            ("Training Objective", "training_objective"),
            ("Datasets", "dataset"),
            ("Evaluation Metrics", "evaluation"),
            ("Results", "results"),
            ("Limitations", "limitations"),
        ]
        rows = [
            ComparisonRow(
                property=label,
                values={a.paper_id: getattr(a.analysis, field) for a in analyses},
            )
            for label, field in props
        ]
        caveats = (
            "Reported results come from each paper's own experimental setup (datasets, splits, "
            "hyperparameters, and compute budgets may differ and are not directly comparable)."
        )
        synthesis = f"Side-by-side comparison generated across {len(analyses)} papers."
        model_used = "extractive-fallback"

    return ComparisonResponse(
        paper_titles=paper_titles,
        comparison_table=rows,
        experimental_caveats=caveats,
        synthesis=synthesis,
        model_used=model_used,
    )


# ---------------------------------------------------------------------------
# 5.3 Mathematical Explainer
# ---------------------------------------------------------------------------


def _extract_formulas_from_paper(paper: Paper, max_formulas: int = 10) -> list[str]:
    """Extract equation blocks and math-heavy lines from a paper's sections."""
    formulas: list[str] = []
    seen: set[str] = set()

    for sec in sorted(paper.sections or [], key=lambda s: s.order_index):
        content = (sec.content or "").strip()
        if not content:
            continue
        if sec.content_type == "equation":
            if content not in seen:
                seen.add(content)
                formulas.append(content)
        else:
            # Find LaTeX math or equation lines with '=' and math symbols
            for match in re.findall(r"\$\$[\s\S]+?\$\$|\$[^$\n]{5,120}\$", content):
                m = match.strip()
                if m not in seen:
                    seen.add(m)
                    formulas.append(m)
            for line in content.splitlines():
                line_s = line.strip()
                if (
                    10 <= len(line_s) <= 200
                    and "=" in line_s
                    and any(
                        tok in line_s
                        for tok in ("softmax", "Attention", "Loss", "log", "∑", "∏", "\\", "θ", "α")
                    )
                    and line_s not in seen
                ):
                    seen.add(line_s)
                    formulas.append(line_s)
        if len(formulas) >= max_formulas:
            break

    return formulas[:max_formulas]


async def explain_math(
    paper_id: str,
    db: AsyncSession,
    formula: str | None = None,
    focus: str | None = None,
) -> MathExplainResponse | None:
    """Extract equations from a paper and explain their math, loss, and optimization intuition."""
    result = await db.execute(
        select(Paper).where(Paper.paper_id == paper_id).options(selectinload(Paper.sections))
    )
    paper = result.scalar_one_or_none()
    if not paper:
        return None

    extracted = [formula.strip()] if formula else _extract_formulas_from_paper(paper)
    digest = _build_paper_digest(paper, max_chars=5000)

    system = (
        "You are a mathematical ML/DL tutor. Explain the equations from the paper clearly:\n"
        "1. Define each symbol and tensor dimension.\n"
        "2. Derive/explain the intuition behind the equation (including loss/gradients/optimization if relevant).\n"
        "3. Use clean LaTeX ($...$ / $$...$$)."
    )
    formulas_block = (
        "\n".join(f"- {f}" for f in extracted) if extracted else "None explicitly isolated."
    )
    user = (
        f"Paper: {paper.title}\n"
        f"Focus: {focus or 'Key mathematical formulations, attention/loss equations, and optimization intuition'}\n\n"
        f"Extracted Equations:\n{formulas_block}\n\n"
        f"Paper Context:\n{digest}"
    )

    explanation, model_used = await call_llm_text(system, user, temperature=0.2)
    if not explanation:
        explanation = (
            "Extracted formulas from the paper:\n"
            + (
                "\n".join(f"- `{f}`" for f in extracted)
                if extracted
                else "No explicit equations found."
            )
            + "\n\n*(Configure GROQ_API_KEY or another LLM provider for step-by-step derivations.)*"
        )

    return MathExplainResponse(
        paper_id=paper.paper_id,
        paper_title=paper.title,
        formulas_extracted=extracted,
        explanation=explanation,
        model_used=model_used,
    )


# ---------------------------------------------------------------------------
# 5.4 Architecture Visualizer
# ---------------------------------------------------------------------------


async def visualize_architecture(
    paper_id: str,
    db: AsyncSession,
) -> ArchitectureDiagramResponse | None:
    """Generate a clean Mermaid flowchart diagram of the paper's model architecture."""
    analysis_res = await analyze_paper(paper_id, db, force=False)
    if not analysis_res:
        return None

    system = (
        "Convert the paper's model architecture into a clean Mermaid flowchart (`flowchart LR` or `flowchart TD`). "
        "Return ONLY a valid JSON object with:\n"
        '- mermaid_diagram: valid Mermaid syntax string (quote node labels with parentheses/brackets, e.g. A["Input Embeddings"])\n'
        "- components: list of key architectural component names\n"
        "- summary: 2-sentence architectural overview."
    )
    user = (
        f"Paper: {analysis_res.title}\n"
        f"Architecture: {analysis_res.analysis.architecture}\n"
        f"Methodology: {analysis_res.analysis.methodology}"
    )
    raw, model_used = await call_llm_text(system, user, temperature=0.1)
    parsed = extract_json_from_llm(raw)

    if isinstance(parsed, dict) and parsed.get("mermaid_diagram"):
        diagram = str(parsed["mermaid_diagram"]).strip()
        # Strip accidental markdown fences
        diagram = re.sub(r"^```(?:mermaid)?\s*|\s*```$", "", diagram).strip()
        components = [str(c) for c in (parsed.get("components") or [])]
        summary = str(parsed.get("summary") or analysis_res.analysis.architecture)
    else:
        diagram = (
            "flowchart LR\n"
            '    A["Input Data / Tokens"] --> B["Feature / Embedding Layer"]\n'
            '    B --> C["Core Model Architecture"]\n'
            '    C --> D["Task Head / Objective"]\n'
            '    D --> E["Output Predictions"]'
        )
        components = ["Input Layer", "Embedding Layer", "Core Model", "Output Head"]
        summary = analysis_res.analysis.architecture
        model_used = "extractive-fallback"

    return ArchitectureDiagramResponse(
        paper_id=analysis_res.paper_id,
        paper_title=analysis_res.title,
        mermaid_diagram=diagram,
        components=components,
        summary=summary,
        model_used=model_used,
    )
