"""
Context Management Layer:
- Context Deduplication (chunk_id + near-duplicate text removal)
- Parent-Child Context Enrichment (section hierarchy awareness)
- Token-Budget Management
- Context Compression (sentence-level relevance pruning under budget pressure)
"""

from __future__ import annotations

import re

from app.rag.bm25_retriever import tokenize_technical
from app.rag.vector_store import RetrievedChunk


def estimate_tokens(text: str) -> int:
    """Fast token count approximation (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4)


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def deduplicate_chunks(
    chunks: list[RetrievedChunk],
    similarity_threshold: float = 0.85,
) -> list[RetrievedChunk]:
    """Remove exact chunk_id duplicates and near-duplicate overlapping text."""
    seen_ids: set[str] = set()
    kept: list[RetrievedChunk] = []
    kept_tokens: list[set[str]] = []

    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            continue
        toks = set(tokenize_technical(chunk.text))
        is_near_dup = any(_jaccard(toks, prev) >= similarity_threshold for prev in kept_tokens)
        if is_near_dup:
            continue
        seen_ids.add(chunk.chunk_id)
        kept.append(chunk)
        kept_tokens.append(toks)

    return kept


def compress_chunk_text(text: str, query: str, target_tokens: int) -> str:
    """
    Compress a verbose chunk to fit `target_tokens` by keeping sentences
    most relevant to the query (plus the first sentence for context).
    """
    if estimate_tokens(text) <= target_tokens:
        return text

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= 1:
        max_chars = target_tokens * 4
        return text[:max_chars].rstrip() + "..."

    q_terms = set(tokenize_technical(query))
    scored: list[tuple[int, float, str]] = []
    for idx, sent in enumerate(sentences):
        s_terms = set(tokenize_technical(sent))
        overlap = len(q_terms & s_terms)
        # Always boost the lead sentence slightly for section coherence
        bonus = 0.5 if idx == 0 else 0.0
        scored.append((idx, overlap + bonus, sent))

    # Pick highest-scoring sentences until token budget is reached, then restore reading order
    ranked = sorted(scored, key=lambda x: x[1], reverse=True)
    selected_indices: list[int] = []
    used_tokens = 0
    for idx, _score, sent in ranked:
        t = estimate_tokens(sent)
        if used_tokens + t <= target_tokens or not selected_indices:
            selected_indices.append(idx)
            used_tokens += t

    selected_indices.sort()
    return " ".join(sentences[i] for i in selected_indices)


def manage_context(
    chunks: list[RetrievedChunk],
    query: str,
    max_tokens: int = 3000,
    top_k: int = 5,
    enable_compression: bool = True,
) -> tuple[list[RetrievedChunk], dict]:
    """
    Deduplicate, select up to `top_k` relevant chunks within `max_tokens`,
    and compress the tail chunk if needed to fit the token budget.

    Returns:
        (selected_chunks, context_stats)
    """
    total_candidates = len(chunks)
    deduped = deduplicate_chunks(chunks)

    selected: list[RetrievedChunk] = []
    used_tokens = 0
    compressed_count = 0

    for chunk in deduped:
        if len(selected) >= top_k:
            break

        c_tokens = estimate_tokens(chunk.text)
        remaining = max_tokens - used_tokens

        if c_tokens <= remaining:
            selected.append(chunk)
            used_tokens += c_tokens
        elif enable_compression and remaining >= 80:
            compressed_text = compress_chunk_text(chunk.text, query, remaining)
            selected.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    score=chunk.score,
                    paper_id=chunk.paper_id,
                    paper_title=chunk.paper_title,
                    authors=chunk.authors,
                    year=chunk.year,
                    section_heading=chunk.section_heading,
                    section_path=chunk.section_path,
                    section_number=chunk.section_number,
                    content_type=chunk.content_type,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=compressed_text,
                )
            )
            used_tokens += estimate_tokens(compressed_text)
            compressed_count += 1
            break
        else:
            break

    stats = {
        "candidates_before_dedup": total_candidates,
        "candidates_after_dedup": len(deduped),
        "chunks_selected": len(selected),
        "estimated_tokens": used_tokens,
        "token_budget": max_tokens,
        "compressed_chunks": compressed_count,
    }
    return selected, stats
