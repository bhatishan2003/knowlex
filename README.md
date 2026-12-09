# Knowlex

[![CI](https://github.com/bhatishan2003/knowlex/actions/workflows/ci.yml/badge.svg)](https://github.com/bhatishan2003/knowlex/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/bhatishan2003/knowlex/branch/main/graph/badge.svg)](https://codecov.io/gh/bhatishan2003/knowlex)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Research-assistant for scientific papers: upload PDFs, parse them into structured
sections, index them for hybrid RAG, then chat, compare, and analyse across your library.

**Stack:** FastAPI + PostgreSQL (SQLAlchemy async) · Qdrant + BM25 (RRF, cross-encoder
reranking) · Docling/PyMuPDF parsing · LangGraph agents · React/Vite frontend.

## Quick start

Requires Python 3.10+, Docker, and Node.js (for the UI).

```bash
./run.sh          # venv + deps + .env + Postgres/Qdrant via Docker, then API (:8000) + UI (:5173)
./run.sh api      # backend only
./run.sh ui       # frontend only (:5173)
./run.sh test     # backend test suite
./run.sh seed     # seed curated AI/ML/RAG papers
```

API docs: <http://localhost:8000/docs> · Health: <http://localhost:8000/health>

Alternatively, run everything in Docker: `docker compose up -d`.

## How it works

```
PDF/arXiv → validate + SHA-256 dedup → Docling (fallback PyMuPDF) parse
          → PostgreSQL (metadata, sections, references)
          → chunk → embed (FastEmbed) → Qdrant
Query → transform → hybrid retrieval (dense + BM25, RRF) → cross-encoder rerank
      → LLM (Groq/OpenAI/Gemini/Ollama; extractive fallback if no key set)
```

Design details: [`docs/SYSTEM_DESIGN.md`](docs/SYSTEM_DESIGN.md).

## API (`/api/v1`)

| Area | Endpoints |
|---|---|
| Papers | `POST /papers/upload`, `POST /papers/upload/batch`, `POST /papers/ingest/arxiv`, `GET /papers/` (search/paginate), `GET /papers/{id}`, `/detail`, `/structure`, `PATCH`/`DELETE /papers/{id}`, `POST /papers/{id}/reparse` |
| RAG | `POST /rag/index`, `POST /rag/index/{paper_id}`, `POST /rag/ask`, `POST /rag/evaluate`, `GET /rag/stats` |
| Intelligence | `POST /intelligence/analyze/{paper_id}`, `/analyze-all`, `/compare`, `/math-explain`, `GET /intelligence/architecture/{paper_id}` |
| Discovery | `POST /discovery/literature-review`, `/gaps`, `GET /discovery/timeline`, `/trends` |
| Agents | `GET /agents/capabilities`, `POST /agents/run`, `/resume`, `GET /agents/runs/{thread_id}` |

```bash
curl -X POST localhost:8000/api/v1/papers/upload -F file=@paper.pdf
curl -X POST localhost:8000/api/v1/rag/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the main contribution?"}'
```

## Configuration

Copy `backend/.env.example` to `backend/.env` ( `run.sh` does this for you).
Defaults work for local Postgres/Qdrant. Set at least one LLM key to enable
generative answers — without one, RAG falls back to extractive answers:

```bash
GROQ_API_KEY=...        # or OPENAI_API_KEY / GEMINI_API_KEY, or OLLAMA_BASE_URL for local
```

Key settings: `DATABASE_URL`, `QDRANT_URL`, `PRIMARY_PARSER`/`FALLBACK_PARSER`,
`EMBEDDING_MODEL`, `RERANKER_MODEL`, `MAX_UPLOAD_SIZE_MB` (default 50).

## Project layout

```
backend/app/    main.py, api/v1/ (papers, rag, intelligence, discovery, agents),
                rag/ (embeddings, chunker, vector_store, reranker, pipeline),
                parsers/, services/, agents/, models/, schemas/
frontend/       React + Vite UI (src/components: Library, Chat, Discovery, Intelligence, Agents, Eval)
scripts/        seed_papers.py
docs/           SYSTEM_DESIGN.md
```

## Development

```bash
cd backend && pip install -e ".[dev]" && pytest tests/ -v   # tests
ruff check .                                               # lint (pre-commit enforced)
docker compose up -d                                       # Postgres + Qdrant + backend
```
