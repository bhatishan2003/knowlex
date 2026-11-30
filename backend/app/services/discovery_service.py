"""
Phase 6: Literature Review & Research Discovery Service.

6.1 Literature Review Generator (7-section academic review with citations)
6.2 Research Timeline (chronological progression, filterable by year & topic)
6.3 Trend Analysis (architectures, datasets, metrics, methodologies, limitations)
6.4 Research Gap Identification (recurring challenges + underexplored combinations)
"""

from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.paper import Paper
from app.rag.llm import call_llm_text, extract_json_from_llm
from app.rag.pipeline import retrieve_chunks
from app.schemas.intelligence import (
    GapAnalysisResponse,
    LitReviewCitation,
    LitReviewResponse,
    LitReviewSections,
    ResearchGapItem,
    TimelineEntry,
    TimelineResponse,
    TrendAnalysisResponse,
    TrendItem,
)
from app.services.intelligence_service import analyze_paper

# ---------------------------------------------------------------------------
# 6.1 Literature Review Generator
# ---------------------------------------------------------------------------


async def generate_literature_review(
    topic: str,
    db: AsyncSession,
    paper_ids: list[str] | None = None,
    top_k: int = 10,
) -> LitReviewResponse:
    """Retrieve relevant chunks & paper analyses to generate a 7-section literature review."""
    chunks, _meta = await retrieve_chunks(
        question=topic,
        top_k=top_k,
        paper_ids=paper_ids,
        retrieval_mode="hybrid",
        max_context_tokens=4500,
    )

    # Deduplicate papers in order of retrieval relevance
    seen_pids: list[str] = []
    citations: list[LitReviewCitation] = []
    for idx, c in enumerate(chunks, start=1):
        if c.paper_id not in seen_pids:
            seen_pids.append(c.paper_id)
        citations.append(
            LitReviewCitation(
                citation_index=idx,
                paper_id=c.paper_id,
                title=c.paper_title,
                authors=c.authors,
                year=c.year,
                section_path=c.section_path or c.section_heading,
                page_start=c.page_start,
            )
        )

    # Gather structured analyses for included papers
    analyses_blocks: list[str] = []
    for pid in seen_pids[:8]:
        res = await analyze_paper(pid, db, force=False)
        if res:
            a = res.analysis
            analyses_blocks.append(
                f"Paper: {res.title} ({res.paper_id})\n"
                f"Methodology: {a.methodology}\n"
                f"Architecture: {a.architecture}\n"
                f"Contributions: {a.contributions}\n"
                f"Results: {a.results}\n"
                f"Limitations: {a.limitations}"
            )

    excerpt_blocks = [
        f"[{idx}] {c.paper_title} ({c.year or 'n.d.'}, {c.section_path}, p.{c.page_start or '?'}):\n{c.text}"
        for idx, c in enumerate(chunks, start=1)
    ]

    system = (
        "You are an academic researcher writing a structured literature review. "
        "Cite sources inline using [1], [2], etc. corresponding to the provided excerpts. "
        "Return ONLY a valid JSON object with these 7 string keys:\n"
        "introduction, historical_development, existing_approaches, comparison_of_methodologies, "
        "limitations_of_existing_research, current_research_directions, conclusion."
    )
    user = (
        f"Research Topic / Question: {topic}\n\n"
        f"Paper Summaries:\n" + ("\n\n".join(analyses_blocks) or "None") + "\n\n"
        "Retrieved Excerpts:\n" + ("\n\n---\n\n".join(excerpt_blocks) or "None")
    )

    raw, model_used = await call_llm_text(system, user, temperature=0.25)
    parsed = extract_json_from_llm(raw)

    if isinstance(parsed, dict):
        sections = LitReviewSections(
            **{k: str(parsed.get(k) or "").strip() for k in LitReviewSections.model_fields}
        )
    else:
        titles_str = ", ".join(c.title for c in citations[:5]) or "uploaded papers"
        sections = LitReviewSections(
            introduction=f"Literature review on **{topic}** synthesized from: {titles_str}.",
            historical_development="Chronological progression across the retrieved studies.",
            existing_approaches="\n".join(
                f"- [{c.citation_index}] **{c.title}** ({c.section_path})" for c in citations[:5]
            ),
            comparison_of_methodologies="Configure an LLM key in backend/.env for full comparative synthesis.",
            limitations_of_existing_research="See individual paper analyses for specific limitations.",
            current_research_directions="See Research Gap Identification for emerging directions.",
            conclusion=f"Reviewed {len(seen_pids)} paper(s) relevant to '{topic}'.",
        )
        model_used = "extractive-fallback"

    return LitReviewResponse(
        topic=topic,
        papers_included=len(seen_pids),
        sections=sections,
        citations=citations,
        model_used=model_used,
    )


# ---------------------------------------------------------------------------
# 6.2 Research Timeline
# ---------------------------------------------------------------------------


async def get_research_timeline(
    db: AsyncSession,
    year_min: int | None = None,
    year_max: int | None = None,
    topic: str | None = None,
) -> TimelineResponse:
    """Return papers ordered chronologically, filterable by year and topic."""
    stmt = select(Paper).where(Paper.status == "parsed")
    if year_min is not None:
        stmt = stmt.where(Paper.year >= year_min)
    if year_max is not None:
        stmt = stmt.where(Paper.year <= year_max)
    stmt = stmt.order_by(Paper.year.asc().nullslast(), Paper.created_at.asc())

    papers = list((await db.execute(stmt)).scalars().all())

    entries: list[TimelineEntry] = []
    topic_low = topic.lower().strip() if topic else None
    for p in papers:
        analysis = p.analysis or {}
        if topic_low:
            haystack = (
                f"{p.title} {p.abstract or ''} {' '.join(p.topics or [])} "
                f"{' '.join(p.keywords or [])} {analysis.get('architecture', '')} "
                f"{analysis.get('methodology', '')}"
            ).lower()
            if topic_low not in haystack:
                continue

        entries.append(
            TimelineEntry(
                paper_id=p.paper_id,
                title=p.title,
                year=p.year,
                authors=list(p.authors or []),
                architecture=str(analysis.get("architecture") or "")[:200],
                contributions=str(analysis.get("contributions") or (p.abstract or ""))[:220],
                topics=list(p.topics or p.keywords or []),
            )
        )

    return TimelineResponse(total=len(entries), entries=entries)


# ---------------------------------------------------------------------------
# 6.3 Trend Analysis
# ---------------------------------------------------------------------------


_KNOWN_TERMS = {
    "architectures": [
        "Transformer",
        "Encoder-Decoder",
        "Encoder",
        "Decoder",
        "BERT",
        "GPT",
        "LLaMA",
        "Mistral",
        "LoRA",
        "QLoRA",
        "FlashAttention",
        "Multi-Head Attention",
        "Diffusion",
        "GNN",
        "CNN",
        "RNN",
        "MoE",
    ],
    "datasets": [
        "WMT",
        "GLUE",
        "SuperGLUE",
        "SQuAD",
        "MMLU",
        "GSM8K",
        "HumanEval",
        "ImageNet",
        "WikiText",
        "C4",
        "Pile",
        "Natural Questions",
        "TriviaQA",
        "HotpotQA",
        "MS MARCO",
        "BEIR",
    ],
    "metrics": [
        "BLEU",
        "ROUGE",
        "F1",
        "Exact Match",
        "Perplexity",
        "Accuracy",
        "Pass@1",
        "Recall@K",
        "MRR",
        "nDCG",
        "FID",
        "Latency",
        "FLOPs",
    ],
}


def _count_known_terms(texts: list[str], candidates: list[str]) -> list[TrendItem]:
    counts: Counter[str] = Counter()
    for text in texts:
        low = text.lower()
        for term in candidates:
            if term.lower() in low:
                counts[term] += 1
    return [TrendItem(name=name, count=cnt) for name, cnt in counts.most_common(10)]


async def analyze_trends(
    db: AsyncSession,
    year_min: int | None = None,
    year_max: int | None = None,
) -> TrendAnalysisResponse:
    """Identify popular architectures, datasets, metrics, and recurring limitations."""
    stmt = select(Paper).where(Paper.status == "parsed")
    if year_min is not None:
        stmt = stmt.where(Paper.year >= year_min)
    if year_max is not None:
        stmt = stmt.where(Paper.year <= year_max)
    papers = list((await db.execute(stmt)).scalars().all())

    if not papers:
        return TrendAnalysisResponse(papers_analyzed=0, emerging_summary="No parsed papers found.")

    arch_texts, data_texts, metric_texts, limitations = [], [], [], []
    for p in papers:
        a = p.analysis or {}
        arch_texts.append(f"{p.title} {a.get('architecture', '')} {a.get('methodology', '')}")
        data_texts.append(f"{a.get('dataset', '')} {p.abstract or ''}")
        metric_texts.append(f"{a.get('evaluation', '')} {a.get('results', '')}")
        if a.get("limitations"):
            limitations.append(f"{p.title}: {a['limitations']}")

    top_arch = _count_known_terms(arch_texts, _KNOWN_TERMS["architectures"])
    top_data = _count_known_terms(data_texts, _KNOWN_TERMS["datasets"])
    top_metrics = _count_known_terms(metric_texts, _KNOWN_TERMS["metrics"])

    system = (
        "Summarize the emerging research methodologies, dominant architectures, and recurring "
        "limitations across these papers in 1 concise paragraph."
    )
    user = (
        f"Papers count: {len(papers)}\n"
        f"Top architectures detected: {[t.model_dump() for t in top_arch]}\n"
        f"Top datasets detected: {[t.model_dump() for t in top_data]}\n"
        f"Sample limitations:\n" + "\n".join(limitations[:8])
    )
    summary, model_used = await call_llm_text(system, user, temperature=0.2)
    if not summary:
        summary = (
            f"Analyzed {len(papers)} paper(s). Top architectures: "
            + (", ".join(t.name for t in top_arch[:5]) or "N/A")
            + "."
        )

    return TrendAnalysisResponse(
        papers_analyzed=len(papers),
        top_architectures=top_arch,
        top_datasets=top_data,
        top_metrics=top_metrics,
        recurring_limitations=limitations[:10],
        emerging_summary=summary,
        model_used=model_used,
    )


# ---------------------------------------------------------------------------
# 6.4 Research Gap Identification
# ---------------------------------------------------------------------------


async def identify_research_gaps(
    db: AsyncSession,
    topic: str | None = None,
    paper_ids: list[str] | None = None,
) -> GapAnalysisResponse:
    """Extract limitations across papers and propose underexplored research directions."""
    stmt = select(Paper).where(Paper.status == "parsed")
    if paper_ids:
        stmt = stmt.where(Paper.paper_id.in_(paper_ids))
    papers = list((await db.execute(stmt)).scalars().all())

    if not papers:
        return GapAnalysisResponse(papers_analyzed=0, model_used="none")

    # Ensure analyses exist for up to 12 papers
    limitation_blocks: list[str] = []
    for p in papers[:12]:
        res = await analyze_paper(p.paper_id, db, force=False)
        if res:
            a = res.analysis
            limitation_blocks.append(
                f"Paper: {res.title} ({res.paper_id})\n"
                f"- Research Gap: {a.research_gap}\n"
                f"- Limitations: {a.limitations}\n"
                f"- Future Work: {a.future_work}"
            )

    system = (
        "You identify recurring challenges and underexplored research directions across a collection "
        "of papers. Return ONLY a valid JSON object with:\n"
        "- recurring_challenges: list of strings\n"
        "- gaps: list of {gap_title, description, supporting_papers: [paper_id], proposed_direction}."
    )
    user = f"Topic focus: {topic or 'All uploaded papers'}\n\n" + "\n\n---\n\n".join(
        limitation_blocks
    )
    raw, model_used = await call_llm_text(system, user, temperature=0.25)
    parsed = extract_json_from_llm(raw)

    if isinstance(parsed, dict) and isinstance(parsed.get("gaps"), list):
        challenges = [str(c) for c in (parsed.get("recurring_challenges") or [])]
        gaps = [
            ResearchGapItem(
                gap_title=str(g.get("gap_title", "Research Gap")),
                description=str(g.get("description", "")),
                supporting_papers=[str(pid) for pid in (g.get("supporting_papers") or [])],
                proposed_direction=str(g.get("proposed_direction", "")),
            )
            for g in parsed["gaps"]
        ]
    else:
        challenges = [
            b.splitlines()[2].replace("- Limitations: ", "") for b in limitation_blocks[:5]
        ]
        gaps = [
            ResearchGapItem(
                gap_title="Cross-Paper Limitations & Future Directions",
                description="Synthesized from extracted paper limitations and future work sections.",
                supporting_papers=[p.paper_id for p in papers[:5]],
                proposed_direction="Configure an LLM key in backend/.env for deeper gap synthesis.",
            )
        ]
        model_used = "extractive-fallback"

    return GapAnalysisResponse(
        papers_analyzed=len(papers),
        recurring_challenges=challenges,
        gaps=gaps,
        model_used=model_used,
    )
