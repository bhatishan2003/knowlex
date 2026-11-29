"""
BM25 Keyword Search & Reciprocal Rank Fusion (RRF).

Provides exact-match lexical retrieval for technical terms, model names,
acronyms (e.g. FlashAttention, QLoRA, RLHF), and equation symbols, plus
Reciprocal Rank Fusion to combine semantic and keyword rankings.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from app.rag.vector_store import RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
    }
)


def tokenize_technical(text: str) -> list[str]:
    """
    Tokenize technical/scientific text while preserving:
    - acronyms & model names (e.g. 'gpt-4o', 'bge-small-en-v1.5', 'o(n^2)')
    - camelCase splits alongside the original token (e.g. 'FlashAttention' -> ['flashattention', 'flash', 'attention'])
    """
    if not text:
        return []

    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_.^/][A-Za-z0-9]+)*", text)
    tokens: list[str] = []
    for tok in raw_tokens:
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        tokens.append(low)
        # Also add camelCase sub-tokens for compound technical names
        camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+", tok)
        if len(camel_parts) > 1:
            for part in camel_parts:
                p_low = part.lower()
                if p_low not in _STOPWORDS and p_low != low:
                    tokens.append(p_low)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi retriever over Stored/RetrievedChunk items."""

    def __init__(self, chunks: list[RetrievedChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        df: Counter[str] = Counter()
        total_len = 0

        for chunk in self.chunks:
            searchable = f"{chunk.paper_title} {chunk.section_path} {chunk.text}"
            toks = tokenize_technical(searchable)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            dlen = len(toks)
            self.doc_lens.append(dlen)
            total_len += dlen
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self.avgdl = total_len / n_docs if n_docs else 1.0

        for term, freq in df.items():
            # Standard Robertson-Sparck Jones IDF with +1 smoothing
            self.idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 10,
        paper_ids: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score all matching chunks with BM25 and return top_k."""
        if not self.chunks:
            return []

        q_tokens = tokenize_technical(query)
        if not q_tokens:
            return []

        pid_set = set(paper_ids) if paper_ids else None
        scored: list[tuple[float, RetrievedChunk]] = []

        for idx, chunk in enumerate(self.chunks):
            if pid_set and chunk.paper_id not in pid_set:
                continue
            if year_min is not None and (chunk.year is None or chunk.year < year_min):
                continue
            if year_max is not None and (chunk.year is None or chunk.year > year_max):
                continue

            tf = self.doc_freqs[idx]
            dlen = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dlen / max(self.avgdl, 1e-9)))
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)

            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[RetrievedChunk] = []
        for score, chunk in scored[:top_k]:
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    score=round(score, 6),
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
                    text=chunk.text,
                )
            )
        return results


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    weights: list[float] | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion:
        score(d) = sum_i weight_i / (rrf_k + rank_i(d))
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)

    scores: dict[str, float] = {}
    best_chunk: dict[str, RetrievedChunk] = {}

    for lst, weight in zip(ranked_lists, weights, strict=False):
        for rank, chunk in enumerate(lst, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + weight / (rrf_k + rank)
            if chunk.chunk_id not in best_chunk:
                best_chunk[chunk.chunk_id] = chunk

    fused_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    if top_k is not None:
        fused_ids = fused_ids[:top_k]

    fused: list[RetrievedChunk] = []
    for cid in fused_ids:
        c = best_chunk[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=c.chunk_id,
                score=round(scores[cid], 6),
                paper_id=c.paper_id,
                paper_title=c.paper_title,
                authors=c.authors,
                year=c.year,
                section_heading=c.section_heading,
                section_path=c.section_path,
                section_number=c.section_number,
                content_type=c.content_type,
                page_start=c.page_start,
                page_end=c.page_end,
                text=c.text,
            )
        )
    return fused
