"""
Phase 4.5: Advanced Retrieval Evaluation.

Computes Recall@K, Precision@K, MRR, and nDCG@K across the 5 progressive
retrieval configurations:
  Experiment 1: Vector search
  Experiment 2: BM25
  Experiment 3: Hybrid search (Vector + BM25 + RRF)
  Experiment 4: Hybrid + Reranking
  Experiment 5: Hybrid + Reranking + Query Expansion
"""

from __future__ import annotations

import math
import time

from app.rag.vector_store import RetrievedChunk
from app.schemas.rag import EvalQueryItem, ExperimentMetrics


def _is_relevant(chunk: RetrievedChunk, item: EvalQueryItem) -> bool:
    """A chunk is relevant if it matches a target paper_id or contains any target keyword."""
    if (
        item.relevant_paper_ids
        and chunk.paper_id in item.relevant_paper_ids
        and not item.relevant_keywords
    ):
        return True
    if item.relevant_keywords:
        haystack = f"{chunk.paper_title} {chunk.section_path} {chunk.text}".lower()
        return any(kw.lower() in haystack for kw in item.relevant_keywords)
    return False


def compute_query_metrics(
    retrieved: list[RetrievedChunk],
    item: EvalQueryItem,
    k: int,
) -> tuple[float, float, float, float]:
    """Return (recall@k, precision@k, reciprocal_rank, ndcg@k) for a single query."""
    top = retrieved[:k]
    if not top:
        return 0.0, 0.0, 0.0, 0.0

    rels = [1 if _is_relevant(c, item) else 0 for c in top]
    hits = sum(rels)

    # Recall@K: fraction of expected targets found (at least 1 if binary)
    expected = max(1, len(item.relevant_keywords) or len(item.relevant_paper_ids) or 1)
    recall = min(1.0, hits / expected) if hits > 0 else 0.0
    precision = hits / len(top)

    rr = 0.0
    for idx, r in enumerate(rels, start=1):
        if r == 1:
            rr = 1.0 / idx
            break

    dcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(rels, start=1))
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(ideal_rels, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return recall, precision, rr, ndcg


async def run_retrieval_experiments(
    queries: list[EvalQueryItem],
    k: int = 5,
    paper_ids: list[str] | None = None,
) -> list[ExperimentMetrics]:
    """Run all 5 progressive retrieval experiments and return aggregated metrics."""
    from app.rag.pipeline import retrieve_chunks

    configs = [
        ("Experiment 1", "Vector search", "vector"),
        ("Experiment 2", "BM25", "bm25"),
        ("Experiment 3", "Hybrid search", "hybrid"),
        ("Experiment 4", "Hybrid + reranking", "hybrid_rerank"),
        ("Experiment 5", "Hybrid + reranking + query expansion", "advanced"),
    ]

    results: list[ExperimentMetrics] = []
    for exp_name, label, mode in configs:
        recalls, precisions, rrs, ndcgs, latencies = [], [], [], [], []
        for item in queries:
            t0 = time.perf_counter()
            chunks, _meta = await retrieve_chunks(
                question=item.query,
                top_k=k,
                paper_ids=paper_ids,
                retrieval_mode=mode,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            r, p, rr, ndcg = compute_query_metrics(chunks, item, k)
            recalls.append(r)
            precisions.append(p)
            rrs.append(rr)
            ndcgs.append(ndcg)

        n = max(1, len(queries))
        results.append(
            ExperimentMetrics(
                experiment=exp_name,
                configuration=label,
                recall_at_k=round(sum(recalls) / n, 4),
                precision_at_k=round(sum(precisions) / n, 4),
                mrr=round(sum(rrs) / n, 4),
                ndcg_at_k=round(sum(ndcgs) / n, 4),
                avg_latency_ms=round(sum(latencies) / n, 2),
            )
        )

    return results
