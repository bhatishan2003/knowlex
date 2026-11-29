#!/usr/bin/env python3
"""
Knowlex Portfolio Seeder — Curated AI / LLM / NLP / RAG Research Papers.

Downloads landmark papers from arXiv one-by-one and uploads them to the
running Knowlex backend (/api/v1/papers/upload) sequentially so memory usage
stays low on 7-8 GB RAM machines.

Usage:
    python scripts/seed_papers.py                  # Seed curated landmark papers
    python scripts/seed_papers.py --limit 5        # Seed first 5 curated papers
    python scripts/seed_papers.py --query "cat:cs.CL" --limit 10  # Fetch latest by topic
"""

from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET

import httpx

API_BASE = "http://localhost:8000"

# Landmark AI / Deep Learning / LLM / NLP / RAG papers
CURATED_ARXIV_PAPERS: list[tuple[str, str]] = [
    ("1706.03762", "Attention Is All You Need (Transformers)"),
    ("1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers"),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("2005.14165", "Language Models are Few-Shot Learners (GPT-3)"),
    ("2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models"),
    ("2201.11903", "Chain-of-Thought Prompting Elicits Reasoning in LLMs"),
    ("2205.14135", "FlashAttention: Fast and Memory-Efficient Exact Attention"),
    ("2210.03629", "ReAct: Synergizing Reasoning and Acting in Language Models"),
    ("2302.13971", "LLaMA: Open and Efficient Foundation Language Models"),
    ("2305.14314", "QLoRA: Efficient Finetuning of Quantized LLMs"),
    ("2305.18290", "Direct Preference Optimization (DPO)"),
    ("2310.06825", "Mistral 7B"),
    ("2312.10997", "Retrieval-Augmented Generation for Large Language Models: A Survey"),
    ("2404.16130", "From Local to Global: A Graph RAG Approach"),
    ("2501.12948", "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via RL"),
]


def fetch_arxiv_ids_by_query(query: str, limit: int) -> list[tuple[str, str]]:
    """Query arXiv API and return [(arxiv_id, title), ...]."""
    resp = httpx.get(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": query,
            "start": 0,
            "max_results": limit,
            "sortBy": "relevance",
            "sortOrder": "descending",
        },
        timeout=30.0,
        follow_redirects=True,
    )
    resp.raise_for_status()
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)
    results = []
    for entry in root.findall("atom:entry", ns):
        id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = id_url.rsplit("/", 1)[-1]
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
        if arxiv_id:
            results.append((arxiv_id, title))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed Knowlex with research papers from arXiv.")
    parser.add_argument("--api-url", default=API_BASE, help="Knowlex API base URL")
    parser.add_argument(
        "--query", default=None, help="Optional arXiv search query instead of curated list"
    )
    parser.add_argument("--limit", type=int, default=None, help="Max papers to ingest")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds to pause between papers")
    args = parser.parse_args()

    # Check backend health
    try:
        health = httpx.get(f"{args.api_url.rstrip('/')}/health", timeout=5.0)
        health.raise_for_status()
    except Exception as exc:
        print(f"[ERROR] Knowlex backend is not reachable at {args.api_url}: {exc}", file=sys.stderr)
        print("Start it first with: ./run.sh", file=sys.stderr)
        return 1

    if args.query:
        papers = fetch_arxiv_ids_by_query(args.query, args.limit or 10)
    else:
        papers = CURATED_ARXIV_PAPERS[: args.limit] if args.limit else CURATED_ARXIV_PAPERS

    print(f"Seeding {len(papers)} research paper(s) into {args.api_url}...\n")
    ok = dup = fail = 0

    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        for idx, (arxiv_id, label) in enumerate(papers, start=1):
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            print(f"[{idx}/{len(papers)}] {label} (arXiv:{arxiv_id})...")
            try:
                pdf_resp = client.get(pdf_url)
                pdf_resp.raise_for_status()

                upload_resp = client.post(
                    f"{args.api_url.rstrip('/')}/api/v1/papers/upload",
                    files={"file": (f"{arxiv_id}.pdf", pdf_resp.content, "application/pdf")},
                )
                if upload_resp.status_code == 201:
                    data = upload_resp.json()
                    print(f"    -> PARSED & INDEXED ({data.get('paper_id')})")
                    ok += 1
                elif upload_resp.status_code == 409:
                    print("    -> DUPLICATE (already in library)")
                    dup += 1
                else:
                    print(f"    -> FAILED ({upload_resp.status_code}): {upload_resp.text[:150]}")
                    fail += 1
            except Exception as exc:
                print(f"    -> ERROR: {exc}")
                fail += 1

            if idx < len(papers) and args.delay > 0:
                time.sleep(args.delay)

    print(f"\nDone! Added: {ok} | Duplicates: {dup} | Failed: {fail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
