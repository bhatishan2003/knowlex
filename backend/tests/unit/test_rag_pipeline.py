"""
Unit tests for the RAG chunker, prompt construction, pipeline, and arXiv feed parser.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.rag import pipeline
from app.rag.chunker import chunk_paper
from app.rag.llm import construct_rag_prompt, generate_answer
from app.rag.vector_store import RetrievedChunk
from app.services.arxiv_service import _parse_arxiv_feed


class TestChunker:
    def test_chunk_paper_preserves_hierarchy_and_pages(self):
        parent_id = uuid4()
        child_id = uuid4()

        sec_parent = SimpleNamespace(
            id=parent_id,
            parent_id=None,
            heading="3. Model Architecture",
            section_number="3",
            order_index=0,
            page_start=2,
            page_end=2,
            content="Overview of encoder-decoder.",
            content_type="text",
            content_metadata={"paragraphs": [{"text": "Overview of encoder-decoder.", "page": 2}]},
        )
        sec_child = SimpleNamespace(
            id=child_id,
            parent_id=parent_id,
            heading="3.2 Attention",
            section_number="3.2",
            order_index=1,
            page_start=3,
            page_end=4,
            content="Scaled dot-product attention.",
            content_type="text",
            content_metadata={
                "paragraphs": [
                    {"text": "First paragraph on page 3.", "page": 3},
                    {"text": "Second paragraph on page 4.", "page": 4},
                ]
            },
        )
        paper = SimpleNamespace(
            paper_id="paper_001",
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            year=2017,
            abstract="The dominant sequence transduction models...",
            sections=[sec_parent, sec_child],
        )

        chunks = chunk_paper(paper, chunk_size=500, chunk_overlap=50)

        assert len(chunks) == 3  # Abstract + 3. Model Architecture + 3.2 Attention
        assert chunks[0].section_heading == "Abstract"
        assert chunks[1].section_path == "3. Model Architecture"
        assert chunks[2].section_path == "3. Model Architecture > 3.2 Attention"
        assert chunks[2].page_start == 3
        assert chunks[2].page_end == 4
        # Deterministic IDs
        chunks_again = chunk_paper(paper, chunk_size=500, chunk_overlap=50)
        assert [c.chunk_id for c in chunks] == [c.chunk_id for c in chunks_again]


class TestPromptAndLLM:
    async def test_construct_prompt_and_extractive_fallback(self):
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                score=0.92,
                paper_id="paper_001",
                paper_title="Attention Is All You Need",
                authors=["Vaswani et al."],
                year=2017,
                section_heading="3.2 Attention",
                section_path="3. Model Architecture > 3.2 Attention",
                section_number="3.2",
                content_type="text",
                page_start=3,
                page_end=4,
                text="We call our particular attention Scaled Dot-Product Attention.",
            )
        ]

        sys_prompt, user_prompt = construct_rag_prompt(
            "What is Scaled Dot-Product Attention?", chunks
        )
        assert "[1]" in user_prompt
        assert "Attention Is All You Need" in user_prompt
        assert "pp. 3-4" in user_prompt

        mock_settings = SimpleNamespace(
            LLM_PROVIDER="extractive",
            LLM_MODEL="gpt-4o-mini",
            GROQ_API_KEY=None,
            GROQ_MODEL="openai/gpt-oss-120b",
            OPENAI_API_KEY=None,
            GEMINI_API_KEY=None,
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="llama3.1",
        )
        with patch("app.rag.llm.get_settings", return_value=mock_settings):
            answer, model = await generate_answer("What is Scaled Dot-Product Attention?", chunks)
        assert model == "extractive-fallback"
        assert "[1]" in answer
        assert "Attention Is All You Need" in answer

    async def test_groq_provider_routing(self):
        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                score=0.9,
                paper_id="paper_001",
                paper_title="Attention Is All You Need",
                authors=["Vaswani et al."],
                year=2017,
                section_heading="3.2 Attention",
                section_path="3. Model Architecture > 3.2 Attention",
                section_number="3.2",
                content_type="text",
                page_start=3,
                page_end=3,
                text="Scaled dot-product attention.",
            )
        ]
        mock_settings = SimpleNamespace(
            LLM_PROVIDER="auto",
            LLM_MODEL="gpt-4o-mini",
            GROQ_API_KEY="gsk_test_key",
            GROQ_MODEL="openai/gpt-oss-120b",
            OPENAI_API_KEY=None,
            GEMINI_API_KEY=None,
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="llama3.1",
        )
        with (
            patch("app.rag.llm.get_settings", return_value=mock_settings),
            patch(
                "app.rag.llm._call_openai_compatible",
                new=AsyncMock(return_value="Groq answer [1]."),
            ) as mock_call,
        ):
            answer, model = await generate_answer("What is attention?", chunks)

        assert answer == "Groq answer [1]."
        assert model == "groq:openai/gpt-oss-120b"
        assert (
            mock_call.call_args.kwargs["url"] == "https://api.groq.com/openai/v1/chat/completions"
        )


class TestRAGPipeline:
    async def test_ask_question_end_to_end_mocked(self):
        mock_embedder = MagicMock()
        mock_embedder.embed_texts.return_value = [[0.1, 0.2, 0.3]]

        mock_chunks = [
            RetrievedChunk(
                chunk_id="c1",
                score=0.88,
                paper_id="paper_001",
                paper_title="Attention Is All You Need",
                authors=["Ashish Vaswani"],
                year=2017,
                section_heading="3.2 Attention",
                section_path="3. Model Architecture > 3.2 Attention",
                section_number="3.2",
                content_type="text",
                page_start=3,
                page_end=3,
                text="Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V.",
            )
        ]
        mock_store = MagicMock()
        mock_store.search.return_value = mock_chunks
        mock_store.scroll_chunks.return_value = mock_chunks

        with (
            patch("app.rag.pipeline.get_embedder", return_value=mock_embedder),
            patch("app.rag.pipeline.QdrantVectorStore", return_value=mock_store),
            patch(
                "app.rag.pipeline.generate_answer",
                new=AsyncMock(return_value=("Answer [1].", "groq:openai/gpt-oss-120b")),
            ),
        ):
            res = await pipeline.ask_question(
                "  How does   attention work?  ",
                top_k=3,
                retrieval_mode="hybrid",
            )

        assert res["processed_query"] == "How does attention work?"
        assert len(res["citations"]) == 1
        assert res["citations"][0]["paper_id"] == "paper_001"
        assert res["citations"][0]["page_start"] == 3
        mock_embedder.embed_texts.assert_called_once_with(["How does attention work?"])
        mock_store.search.assert_called_once()


class TestArxivFeedParser:
    def test_parse_arxiv_feed(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/1706.03762v7</id>
            <title>Attention Is All
              You Need</title>
            <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related" type="application/pdf"/>
          </entry>
        </feed>
        """
        entries = _parse_arxiv_feed(xml)
        assert len(entries) == 1
        assert entries[0]["arxiv_id"] == "1706.03762v7"
        assert entries[0]["title"] == "Attention Is All You Need"
        assert entries[0]["pdf_url"] == "http://arxiv.org/pdf/1706.03762v7"
