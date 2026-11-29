"""
Unit tests for Phase 4 Advanced RAG components:
- BM25 technical tokenization & retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranker (mocked)
- Query transformation (rewriting, expansion, HyDE)
- Context management (deduplication, token budget, compression)
- Retrieval evaluation metrics (Recall@K, Precision@K, MRR, nDCG@K)
"""

from unittest.mock import AsyncMock, MagicMock, patch

from app.rag.bm25_retriever import BM25Retriever, rrf_fuse, tokenize_technical
from app.rag.context_manager import compress_chunk_text, deduplicate_chunks, manage_context
from app.rag.evaluation import compute_query_metrics, run_retrieval_experiments
from app.rag.query_transform import expand_query, rewrite_query
from app.rag.reranker import CrossEncoderReranker
from app.rag.vector_store import RetrievedChunk
from app.schemas.rag import EvalQueryItem


def _make_chunk(
    cid: str,
    text: str,
    paper_id: str = "paper_001",
    section_path: str = "3.2 Attention",
    score: float = 0.8,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        score=score,
        paper_id=paper_id,
        paper_title="Attention Is All You Need",
        authors=["Vaswani et al."],
        year=2017,
        section_heading=section_path,
        section_path=section_path,
        section_number="3.2",
        content_type="text",
        page_start=3,
        page_end=3,
        text=text,
    )


class TestBM25AndRRF:
    def test_technical_tokenizer_preserves_acronyms_and_camel_case(self):
        toks = tokenize_technical("FlashAttention-2 reduces O(N^2) HBM IO overhead in RLHF.")
        assert "flashattention-2" in toks
        assert "flash" in toks
        assert "attention" in toks
        assert "rlhf" in toks

    def test_bm25_ranks_exact_technical_match_first(self):
        c1 = _make_chunk("c1", "Standard attention uses quadratic memory.")
        c2 = _make_chunk(
            "c2", "FlashAttention uses tiling and IO-aware SRAM fusion to avoid HBM writes."
        )
        c3 = _make_chunk("c3", "Convolutional layers process local neighborhoods.")

        bm25 = BM25Retriever([c1, c2, c3])
        hits = bm25.search("FlashAttention IO-aware SRAM", top_k=2)

        assert len(hits) >= 1
        assert hits[0].chunk_id == "c2"

    def test_rrf_fuse_combines_semantic_and_bm25(self):
        c1 = _make_chunk("c1", "A")
        c2 = _make_chunk("c2", "B")
        c3 = _make_chunk("c3", "C")

        sem_list = [c1, c2]
        bm25_list = [c2, c3]

        fused = rrf_fuse([sem_list, bm25_list], rrf_k=60, top_k=3)
        # c2 appears in both lists (rank 2 + rank 1) so it must rank first
        assert fused[0].chunk_id == "c2"
        assert len(fused) == 3


class TestReranker:
    def test_cross_encoder_rerank_reorders_by_score(self):
        c1 = _make_chunk("c1", "Less relevant text")
        c2 = _make_chunk("c2", "Exact answer about FlashAttention tiling")

        mock_model = MagicMock()
        mock_model.rerank.return_value = [0.12, 0.95]

        reranker = CrossEncoderReranker(model_name="BAAI/bge-reranker-base")
        with patch.object(reranker, "_get_model", return_value=mock_model):
            out = reranker.rerank("How does FlashAttention work?", [c1, c2], top_k=2)

        assert out[0].chunk_id == "c2"
        assert out[0].score == 0.95


class TestQueryTransform:
    def test_rewrite_query_strips_filler(self):
        assert rewrite_query("  Can you please explain   FlashAttention? ") == "FlashAttention?"

    async def test_expand_query_with_deterministic_fallback(self):
        with patch(
            "app.rag.query_transform._call_configured_llm", new=AsyncMock(return_value=None)
        ):
            sub_queries = await expand_query(
                "How does FlashAttention improve Transformer efficiency?"
            )
        assert len(sub_queries) == 3
        assert "FlashAttention" in sub_queries[0]

    async def test_expand_query_parses_llm_json(self):
        llm_json = (
            '["FlashAttention IO-aware tiling", "attention memory bottleneck", "SRAM vs HBM"]'
        )
        with patch(
            "app.rag.query_transform._call_configured_llm", new=AsyncMock(return_value=llm_json)
        ):
            sub_queries = await expand_query("How does FlashAttention improve efficiency?")
        assert len(sub_queries) == 4
        assert "FlashAttention IO-aware tiling" in sub_queries


class TestContextManagement:
    def test_deduplicate_removes_exact_and_near_duplicates(self):
        c1 = _make_chunk(
            "c1", "Scaled dot-product attention computes softmax of QK^T over sqrt(d_k)."
        )
        c1_dup = _make_chunk("c1", "Duplicate ID")
        c2_near = _make_chunk(
            "c2", "Scaled dot-product attention computes softmax of QK^T over sqrt(d_k)!"
        )
        c3_diff = _make_chunk(
            "c3", "Multi-head attention projects queries, keys, and values h times."
        )

        deduped = deduplicate_chunks([c1, c1_dup, c2_near, c3_diff])
        assert [c.chunk_id for c in deduped] == ["c1", "c3"]

    def test_manage_context_respects_token_budget_and_compresses(self):
        long_text = " ".join(
            [
                "Background sentence about neural networks.",
                "FlashAttention uses tiling in SRAM to reduce HBM memory accesses.",
                "Unrelated filler sentence repeated many times." * 15,
            ]
        )
        c1 = _make_chunk("c1", long_text)
        compressed = compress_chunk_text(long_text, "FlashAttention SRAM tiling", target_tokens=40)
        assert "FlashAttention" in compressed
        assert len(compressed) < len(long_text)

        selected, stats = manage_context([c1], query="FlashAttention", max_tokens=100, top_k=5)
        assert len(selected) == 1
        assert stats["estimated_tokens"] <= 100


class TestEvaluation:
    def test_compute_query_metrics(self):
        c1 = _make_chunk("c1", "Unrelated text", paper_id="p_other")
        c2 = _make_chunk("c2", "FlashAttention tiling reduces HBM IO.", paper_id="p_flash")
        item = EvalQueryItem(
            query="How does FlashAttention reduce IO?",
            relevant_paper_ids=["p_flash"],
            relevant_keywords=["FlashAttention", "HBM"],
        )
        recall, precision, rr, ndcg = compute_query_metrics([c1, c2], item, k=2)
        assert recall == 0.5  # 1 hit out of 2 keywords
        assert precision == 0.5  # 1 hit out of 2 retrieved
        assert rr == 0.5  # first relevant at rank 2
        assert 0.0 < ndcg <= 1.0

    async def test_run_retrieval_experiments_all_5_configs(self):
        sample_chunks = [_make_chunk("c1", "FlashAttention uses IO-aware tiling.", paper_id="p1")]
        queries = [EvalQueryItem(query="FlashAttention", relevant_keywords=["FlashAttention"])]

        with patch(
            "app.rag.pipeline.retrieve_chunks",
            new=AsyncMock(return_value=(sample_chunks, {})),
        ):
            metrics = await run_retrieval_experiments(queries=queries, k=5)

        assert len(metrics) == 5
        assert [m.experiment for m in metrics] == [
            "Experiment 1",
            "Experiment 2",
            "Experiment 3",
            "Experiment 4",
            "Experiment 5",
        ]
        assert metrics[0].mrr == 1.0
