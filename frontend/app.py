"""
Knowlex — Interactive Research Assistant UI (Streamlit).

Connects to the Knowlex FastAPI backend for:
1. Interactive RAG Q&A with clickable citations, LaTeX math rendering, and paper filters
2. Paper Library & Hierarchical Document Structure Explorer
3. Single/Batch PDF Upload & Bulk arXiv Paper Ingestion
"""

from __future__ import annotations

import os
import re

import httpx
import streamlit as st

API_BASE = os.environ.get("KNOWLEX_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Knowlex — AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for citation cards and badges
st.markdown(
    """
    <style>
    .citation-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-left: 4px solid #4F8BF9;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        background-color: rgba(79, 139, 249, 0.04);
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: rgba(79, 139, 249, 0.15);
        color: #4F8BF9;
        margin-right: 6px;
    }
    .score-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        background-color: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# API Helpers
# ---------------------------------------------------------------------------


def api_get(path: str, params: dict | None = None, timeout: float = 15.0):
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(f"{API_BASE}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, json: dict | None = None, files=None, timeout: float = 120.0):
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{API_BASE}{path}", json=json, files=files)
        resp.raise_for_status()
        return resp.json()


def api_delete(path: str, timeout: float = 15.0):
    with httpx.Client(timeout=timeout) as client:
        resp = client.delete(f"{API_BASE}{path}")
        resp.raise_for_status()


def normalize_latex(text: str) -> str:
    """Convert \\(...\\) and \\[...\\] to $...$ and $$...$$ so Streamlit renders LaTeX."""
    text = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.DOTALL)
    return text


def format_pages(page_start: int | None, page_end: int | None) -> str:
    if page_start and page_end and page_start != page_end:
        return f"pp. {page_start}–{page_end}"
    if page_start:
        return f"p. {page_start}"
    return "p. ?"


def render_citations(citations: list[dict], key_prefix: str) -> None:
    """Render interactive, expandable citation cards beneath an answer."""
    if not citations:
        return

    st.markdown(f"**Sources & Citations ({len(citations)})**")
    for c in citations:
        idx = c["citation_index"]
        title = c.get("paper_title") or c.get("paper_id")
        sec = c.get("section_path") or c.get("section_heading") or "Section"
        pages = format_pages(c.get("page_start"), c.get("page_end"))
        score = c.get("score", 0.0)
        year = c.get("year") or "n.d."

        label = f"[{idx}] {title} ({year}) — {sec} ({pages}) • Relevance: {score:.2f}"
        with st.expander(label, expanded=(idx == 1)):
            st.markdown(
                f"<div class='citation-card'>"
                f"<span class='badge'>[{idx}] {c.get('paper_id')}</span>"
                f"<span class='score-badge'>Similarity: {score:.3f}</span>"
                f"<span class='badge'>{pages}</span><br><br>"
                f"<strong>Section:</strong> {sec}<br>"
                f"<strong>Authors:</strong> {', '.join(c.get('authors') or ['Unknown'])}"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption("Retrieved Excerpt:")
            st.markdown(f"> {c.get('excerpt', '')}")

            if st.button("View Full Paper Structure", key=f"{key_prefix}_view_{idx}"):
                st.session_state["selected_paper_id"] = c.get("paper_id")
                st.info(
                    f"Selected `{c.get('paper_id')}`. Switch to the **Paper Library** tab to inspect its full hierarchy."
                )


def render_section_tree(sections: list[dict], depth: int = 0) -> None:
    """Recursively render a paper's hierarchical section tree."""
    for sec in sections:
        indent = "—" * depth
        prefix = f"{indent} " if indent else ""
        pages = format_pages(sec.get("page_start"), sec.get("page_end"))
        ctype = sec.get("content_type", "text")
        heading = sec.get("heading", "Untitled")
        title = f"{prefix}{heading}  ({pages} • {ctype})"

        with st.expander(title, expanded=(depth == 0)):
            content = (sec.get("content") or "").strip()
            if content:
                st.markdown(content)
            else:
                st.caption("No direct text in this container section.")
            children = sec.get("children") or []
            if children:
                render_section_tree(children, depth=depth + 1)


# ---------------------------------------------------------------------------
# Sidebar — System Status & RAG Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📚 Knowlex")
    st.caption("AI Research Assistant & Literature RAG")

    # Health & stats
    backend_ok = False
    papers_list: list[dict] = []
    rag_stats: dict = {}

    try:
        health = api_get("/health", timeout=3.0)
        backend_ok = health.get("status") == "healthy"
        papers_resp = api_get("/api/v1/papers/", params={"limit": 200}, timeout=5.0)
        papers_list = papers_resp.get("papers", [])
        rag_stats = api_get("/api/v1/rag/stats", timeout=5.0)
    except Exception as exc:
        st.error(f"Backend unreachable at `{API_BASE}`.\n\nStart it with `./run.sh`.\n\n`{exc}`")

    if backend_ok:
        col1, col2 = st.columns(2)
        col1.metric("Papers", len(papers_list))
        col2.metric("Qdrant Chunks", rag_stats.get("points_count", 0))

        if st.button("🔄 Re-index All Papers", use_container_width=True):
            with st.spinner("Chunking & embedding papers into Qdrant..."):
                try:
                    res = api_post("/api/v1/rag/index", timeout=180.0)
                    st.success(
                        f"Indexed {res.get('papers_processed', 0)} paper(s) "
                        f"({res.get('total_chunks_indexed', 0)} chunks)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

    st.divider()
    st.subheader("RAG Settings")
    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        options=["hybrid", "hybrid_rerank", "advanced", "vector", "bm25"],
        format_func=lambda m: {
            "hybrid": "Hybrid (Vector + BM25 + RRF) — Fast & Low RAM",
            "hybrid_rerank": "Hybrid + Cross-Encoder Reranker (~500MB extra RAM)",
            "advanced": "Full Advanced (Multi-Query + HyDE + Hybrid + Rerank)",
            "vector": "Semantic Vector Search Only",
            "bm25": "BM25 Keyword Search Only",
        }[m],
    )
    top_k = st.slider("Chunks to Retrieve (Top-K)", min_value=1, max_value=15, value=5)
    max_context_tokens = st.slider(
        "Context Token Budget", min_value=500, max_value=6000, value=3000, step=250
    )

    paper_options = {f"{p['title'][:45]} ({p['paper_id']})": p["paper_id"] for p in papers_list}
    selected_labels = st.multiselect(
        "Filter by Papers (optional)",
        options=list(paper_options.keys()),
        help="Leave empty to search across all indexed papers.",
    )
    filter_paper_ids = [paper_options[lbl] for lbl in selected_labels] or None

    use_year_filter = st.checkbox("Filter by Publication Year", value=False)
    year_min = year_max = None
    if use_year_filter:
        yr_range = st.slider("Year Range", 1990, 2030, (2015, 2026))
        year_min, year_max = yr_range


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------

tab_chat, tab_library, tab_ingest, tab_eval = st.tabs(
    [
        "💬 Ask Research Assistant",
        "🗂️ Paper Library & Structure",
        "📥 Upload & Bulk Ingest",
        "📊 Retrieval Evaluation",
    ]
)

# === TAB 1: Interactive RAG Chat ===
with tab_chat:
    st.header("Ask Your Research Library")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Quick starter prompts when chat is empty
    if not st.session_state["messages"]:
        st.info(
            "Ask any question across your indexed papers. Answers include inline citations, "
            "section hierarchy paths, page numbers, and similarity scores."
        )
        q_cols = st.columns(3)
        starters = [
            "How does Scaled Dot-Product Attention work?",
            "What are the main contributions and results of this paper?",
            "Summarize the model architecture and training setup.",
        ]
        for col, starter in zip(q_cols, starters, strict=False):
            if col.button(starter, use_container_width=True):
                st.session_state["pending_question"] = starter

    # Render chat history
    for msg_idx, msg in enumerate(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(normalize_latex(msg["content"]))
            if msg["role"] == "assistant":
                if msg.get("model_used"):
                    st.caption(
                        f"Model: `{msg['model_used']}` • Strategy: `{msg.get('retrieval_mode', 'hybrid_rerank')}`"
                        + (" • HyDE: `on`" if msg.get("hyde_used") else "")
                    )
                if len(msg.get("sub_queries") or []) > 1:
                    with st.expander("🔍 Expanded Sub-Queries", expanded=False):
                        for sq in msg["sub_queries"]:
                            st.markdown(f"- {sq}")
                render_citations(msg.get("citations", []), key_prefix=f"hist_{msg_idx}")

    # Chat input
    user_prompt = st.chat_input("Ask a question about your research papers...")
    question = st.session_state.pop("pending_question", None) or user_prompt

    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with (
            st.chat_message("assistant"),
            st.spinner("Searching Qdrant & synthesizing answer..."),
        ):
            try:
                payload = {
                    "question": question,
                    "top_k": top_k,
                    "paper_ids": filter_paper_ids,
                    "year_min": year_min,
                    "year_max": year_max,
                    "retrieval_mode": retrieval_mode,
                    "max_context_tokens": max_context_tokens,
                }
                res = api_post("/api/v1/rag/ask", json=payload, timeout=120.0)
                answer = res.get("answer", "")
                model_used = res.get("model_used", "unknown")
                citations = res.get("citations", [])
                sub_queries = res.get("sub_queries", [])
                hyde_used = res.get("hyde_used", False)
                ctx_stats = res.get("context_stats", {})

                st.markdown(normalize_latex(answer))
                st.caption(
                    f"Model: `{model_used}` • Strategy: `{res.get('retrieval_mode', retrieval_mode)}`"
                    + (" • HyDE: `on`" if hyde_used else "")
                    + (
                        f" • Context: `{ctx_stats.get('estimated_tokens', '?')} tokens`"
                        if ctx_stats
                        else ""
                    )
                )
                if len(sub_queries) > 1:
                    with st.expander("🔍 Expanded Sub-Queries", expanded=False):
                        for sq in sub_queries:
                            st.markdown(f"- {sq}")
                render_citations(
                    citations,
                    key_prefix=f"live_{len(st.session_state['messages'])}",
                )

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "model_used": model_used,
                        "retrieval_mode": res.get("retrieval_mode", retrieval_mode),
                        "sub_queries": sub_queries,
                        "hyde_used": hyde_used,
                        "citations": citations,
                    }
                )
            except Exception as exc:
                st.error(f"Query failed: {exc}")

    if st.session_state["messages"] and st.button("🗑️ Clear Chat History"):
        st.session_state["messages"] = []
        st.rerun()


# === TAB 2: Paper Library & Structure Explorer ===
with tab_library:
    st.header("Ingested Papers & Document Structure")

    if not papers_list:
        st.info("No papers ingested yet. Go to **Upload & Bulk Ingest** to add papers.")
    else:
        search_q = st.text_input("Filter papers by title", placeholder="e.g. Attention")
        filtered = [
            p for p in papers_list if not search_q or search_q.lower() in p["title"].lower()
        ]

        st.dataframe(
            [
                {
                    "Paper ID": p["paper_id"],
                    "Title": p["title"],
                    "Authors": ", ".join(p.get("authors") or []),
                    "Year": p.get("year") or "—",
                    "Pages": p.get("page_count") or "—",
                    "Status": p["status"],
                }
                for p in filtered
            ],
            use_container_width=True,
            hide_index=True,
        )

        id_to_label = {p["paper_id"]: f"{p['title']} ({p['paper_id']})" for p in filtered}
        if id_to_label:
            default_pid = st.session_state.get("selected_paper_id")
            ids = list(id_to_label.keys())
            default_idx = ids.index(default_pid) if default_pid in ids else 0

            chosen_pid = st.selectbox(
                "Inspect Paper Metadata & Hierarchy",
                options=ids,
                index=default_idx,
                format_func=lambda pid: id_to_label[pid],
            )

            col_meta, col_del = st.columns([4, 1])
            with col_del:
                if st.button("🗑️ Delete Paper", type="secondary", use_container_width=True):
                    try:
                        api_delete(f"/api/v1/papers/{chosen_pid}")
                        st.success(f"Deleted `{chosen_pid}`.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

            try:
                detail = api_get(f"/api/v1/papers/{chosen_pid}/detail", timeout=15.0)
                structure = api_get(f"/api/v1/papers/{chosen_pid}/structure", timeout=15.0)

                with col_meta:
                    st.subheader(detail["title"])
                    st.caption(
                        f"**Authors:** {', '.join(detail.get('authors') or ['Unknown'])} • "
                        f"**Year:** {detail.get('year') or '—'} • "
                        f"**Pages:** {detail.get('page_count') or '—'} • "
                        f"**Parser:** `{detail.get('parser_used') or '—'}`"
                    )

                if detail.get("abstract"):
                    with st.expander("Abstract", expanded=True):
                        st.write(detail["abstract"])

                st.subheader("Hierarchical Document Structure")
                sections = structure.get("sections", [])
                if sections:
                    render_section_tree(sections)
                else:
                    st.caption("No sections extracted.")

                refs = detail.get("references", [])
                if refs:
                    with st.expander(f"References ({len(refs)})"):
                        for r in refs[:50]:
                            st.markdown(f"{r.get('ref_index', '-')}. {r.get('raw_text', '')}")
            except Exception as exc:
                st.error(f"Failed to load paper details: {exc}")


# === TAB 3: Upload & Bulk Ingest ===
with tab_ingest:
    st.header("Ingest Research Papers")

    col_up, col_arxiv = st.columns(2)

    with col_up:
        st.subheader("📄 Upload Local PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Upload & Ingest PDFs", disabled=not uploaded_files, use_container_width=True):
            with st.spinner(f"Uploading, parsing & indexing {len(uploaded_files)} file(s)..."):
                try:
                    if len(uploaded_files) == 1:
                        f = uploaded_files[0]
                        res = api_post(
                            "/api/v1/papers/upload",
                            files={"file": (f.name, f.getvalue(), "application/pdf")},
                        )
                        st.success(
                            f"**{res['status'].upper()}**: {res['title']} (`{res['paper_id']}`)"
                        )
                    else:
                        files_payload = [
                            ("files", (f.name, f.getvalue(), "application/pdf"))
                            for f in uploaded_files
                        ]
                        res = api_post("/api/v1/papers/upload/batch", files=files_payload)
                        st.success(
                            f"Total: {res['total']} | Parsed: {res['successful']} | "
                            f"Duplicates: {res['duplicates']} | Failed: {res['failed']}"
                        )
                        st.json(res["results"])
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    with col_arxiv:
        st.subheader("🌐 Bulk-Fetch from arXiv")
        st.caption(
            "Automatically search, download, parse, and index Deep Learning / LLM / NLP papers."
        )

        preset = st.selectbox(
            "Quick Topic Presets",
            [
                "Custom query",
                "NLP & LLMs (cat:cs.CL)",
                "Machine Learning (cat:cs.LG)",
                "Large Language Models",
                "Retrieval-Augmented Generation",
                "Attention Is All You Need (2017 Transformer)",
            ],
        )
        preset_map = {
            "NLP & LLMs (cat:cs.CL)": "cat:cs.CL",
            "Machine Learning (cat:cs.LG)": "cat:cs.LG",
            "Large Language Models": 'all:"large language models"',
            "Retrieval-Augmented Generation": 'all:"retrieval augmented generation"',
            "Attention Is All You Need (2017 Transformer)": 'ti:"Attention Is All You Need" AND au:Vaswani',
        }

        arxiv_query = st.text_input(
            "arXiv Search Query",
            value=preset_map.get(preset, "cat:cs.CL OR cat:cs.LG"),
        )
        max_results = st.slider("Number of Papers to Fetch", 1, 25, 3)

        if st.button("Fetch & Ingest from arXiv", use_container_width=True):
            with st.spinner(f"Fetching up to {max_results} paper(s) from arXiv..."):
                try:
                    res = api_post(
                        "/api/v1/papers/ingest/arxiv",
                        json={"query": arxiv_query, "max_results": max_results},
                        timeout=300.0,
                    )
                    st.success(
                        f"Fetched {res['total']} | Parsed: {res['successful']} | "
                        f"Duplicates: {res['duplicates']} | Failed: {res['failed']}"
                    )
                    for item in res.get("results", []):
                        st.write(
                            f"- **{item['status']}**: {item['title']} (`{item['paper_id']}`) — {item['message']}"
                        )
                except Exception as exc:
                    st.error(f"arXiv ingestion failed: {exc}")


# === TAB 4: Retrieval Evaluation ===
with tab_eval:
    st.header("Advanced Retrieval Evaluation")
    st.caption(
        "Benchmark Recall@K, Precision@K, MRR, and nDCG@K across all 5 progressive "
        "retrieval configurations (Vector, BM25, Hybrid RRF, Hybrid + Rerank, Full Advanced)."
    )

    eval_k = st.slider("Evaluation Cutoff (K)", min_value=1, max_value=15, value=5, key="eval_k")
    default_eval_text = (
        "How does Scaled Dot-Product Attention work? | attention, softmax, query, key\n"
        "What is Multi-Head Attention? | multi-head, attention, heads, projection"
    )
    eval_input = st.text_area(
        "Evaluation Queries (one per line: `query | keyword1, keyword2`)",
        value=default_eval_text,
        height=130,
    )

    if st.button("🚀 Run 5-Experiment Evaluation", use_container_width=True):
        parsed_queries = []
        for line in eval_input.splitlines():
            line = line.strip()
            if not line:
                continue
            if "|" in line:
                q_part, kw_part = line.split("|", 1)
                kws = [k.strip() for k in kw_part.split(",") if k.strip()]
            else:
                q_part, kws = line, []
            parsed_queries.append(
                {
                    "query": q_part.strip(),
                    "relevant_paper_ids": filter_paper_ids or [],
                    "relevant_keywords": kws,
                }
            )

        if not parsed_queries:
            st.warning("Please enter at least one evaluation query.")
        else:
            with st.spinner("Running Experiments 1–5..."):
                try:
                    res = api_post(
                        "/api/v1/rag/evaluate",
                        json={
                            "k": eval_k,
                            "queries": parsed_queries,
                            "paper_ids": filter_paper_ids,
                        },
                        timeout=300.0,
                    )
                    st.dataframe(res["experiments"], use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")
