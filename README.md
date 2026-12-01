# Knowlex — Research Paper Ingestion & Advanced RAG System

[![CI](https://github.com/bhatishan2003/knowlex/actions/workflows/ci.yml/badge.svg)](https://github.com/bhatishan2003/knowlex/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/bhatishan2003/knowlex/branch/main/graph/badge.svg)](https://codecov.io/gh/bhatishan2003/knowlex)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C.svg)](https://qdrant.tech/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

An intelligent AI-powered research assistant that uses **Hybrid RAG (Qdrant + BM25 + RRF + Cross-Encoder Reranking)**, query transformation, structured PDF parsing, and PostgreSQL metadata storage to assist researchers in understanding, analyzing, comparing, and synthesizing scientific literature.

## 🏗️ Architecture

```
knowlex/
├── docker-compose.yml          # PostgreSQL + Backend services
├── .gitignore
├── backend/
│   ├── pyproject.toml          # Python dependencies
│   ├── Dockerfile
│   ├── .env.example            # Environment variables template
│   ├── alembic.ini             # Database migration config
│   ├── alembic/                # Migration scripts
│   │   ├── env.py
│   │   ├── script.py.mako
│   │   └── versions/
│   ├── app/
│   │   ├── main.py             # FastAPI application entry point
│   │   ├── core/
│   │   │   ├── config.py       # Pydantic settings management
│   │   │   └── logging.py      # Logging configuration
│   │   ├── db/
│   │   │   └── session.py      # SQLAlchemy async engine & session
│   │   ├── models/
│   │   │   └── paper.py        # ORM models (Paper, Section, Reference)
│   │   ├── schemas/
│   │   │   └── paper.py        # Pydantic request/response schemas
│   │   ├── parsers/
│   │   │   ├── base.py         # Abstract parser interface
│   │   │   ├── docling_parser.py   # PRIMARY: Docling-based parser
│   │   │   ├── pymupdf_parser.py   # FALLBACK: PyMuPDF-based parser
│   │   │   └── factory.py      # Parser factory
│   │   ├── services/
│   │   │   └── paper_service.py    # Business logic layer
│   │   ├── api/v1/
│   │   │   └── papers.py       # REST API endpoints
│   │   └── utils/
│   │       └── file_utils.py   # File handling utilities
│   ├── tests/
│   │   ├── conftest.py         # Test fixtures
│   │   └── unit/
│   │       ├── test_file_utils.py
│   │       ├── test_pymupdf_parser.py
│   │       └── test_schemas.py
│   └── data/
│       ├── raw/                # Uploaded PDFs
│       └── processed/          # Processed outputs
└── docs/
```

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- PostgreSQL 14+ (or use Docker)

### 1. Clone & Set Up Virtual Environment

```bash
cd knowlex
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
cd backend
pip install -e ".[dev]"
```

### 3. Set Up PostgreSQL

**Option A: Docker (recommended)**
```bash
# From project root
docker-compose up db -d
```

**Option B: Local PostgreSQL**
```bash
# Create database and user
createdb knowlex
createuser knowlex -P  # Set password: knowlex_dev_pass
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env with your database credentials if needed
```

### 5. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

---

## 📡 API Endpoints

### Paper Upload

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/papers/upload` | Upload a single PDF |
| `POST` | `/api/v1/papers/upload/batch` | Upload multiple PDFs |

### Paper Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/papers/` | List all papers (with pagination & search) |
| `GET` | `/api/v1/papers/{paper_id}` | Get paper metadata |
| `GET` | `/api/v1/papers/{paper_id}/detail` | Get paper with full parsed content |
| `GET` | `/api/v1/papers/{paper_id}/structure` | Get hierarchical document structure |
| `PATCH` | `/api/v1/papers/{paper_id}` | Update paper metadata |
| `DELETE` | `/api/v1/papers/{paper_id}` | Delete paper and PDF |
| `POST` | `/api/v1/papers/{paper_id}/reparse` | Re-parse with a different parser |

---

## 🔧 Usage Examples

### Upload a Single Paper

```bash
curl -X POST http://localhost:8000/api/v1/papers/upload \
  -F "file=@/path/to/paper.pdf"
```

**Response:**
```json
{
  "paper_id": "paper_a1b2c3d4e5f6",
  "title": "Attention Is All You Need",
  "status": "parsed",
  "message": "Paper uploaded and parsed successfully."
}
```

### Upload Multiple Papers

```bash
curl -X POST http://localhost:8000/api/v1/papers/upload/batch \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf" \
  -F "files=@paper3.pdf"
```

### Get Document Structure

```bash
curl http://localhost:8000/api/v1/papers/paper_a1b2c3d4e5f6/structure
```

**Response:**
```json
{
  "paper_id": "paper_a1b2c3d4e5f6",
  "title": "Attention Is All You Need",
  "sections": [
    {
      "heading": "1 Introduction",
      "level": 1,
      "section_number": "1",
      "page_start": 1,
      "content": "The dominant sequence transduction models...",
      "children": []
    },
    {
      "heading": "3 Model Architecture",
      "level": 1,
      "section_number": "3",
      "children": [
        {
          "heading": "3.1 Encoder and Decoder Stacks",
          "level": 2,
          "section_number": "3.1",
          "children": []
        },
        {
          "heading": "3.2 Attention",
          "level": 2,
          "section_number": "3.2",
          "children": [
            {
              "heading": "3.2.1 Scaled Dot-Product Attention",
              "level": 3,
              "section_number": "3.2.1",
              "children": []
            }
          ]
        }
      ]
    }
  ]
}
```

### Search Papers

```bash
curl "http://localhost:8000/api/v1/papers/?search=transformer&status=parsed&limit=10"
```

---

## 🔬 Parsing Pipeline

The system uses a **dual-parser architecture** with automatic fallback:

```
PDF Upload
    │
    ▼
Validate (format, size, header)
    │
    ▼
Duplicate Check (SHA-256 hash)
    │
    ▼
Save to Disk
    │
    ▼
┌─────────────────────────┐
│  PRIMARY: Docling        │ ◄── Deep layout analysis, tables, equations
│  (IBM's AI-powered)      │     Requires: pip install docling
└───────────┬─────────────┘
            │ fails?
            ▼
┌─────────────────────────┐
│  FALLBACK: PyMuPDF       │ ◄── Font-size heuristics for headings
│  (Lightweight)           │     Always available
└───────────┬─────────────┘
            │
            ▼
Store Metadata + Sections + References → PostgreSQL
```

### What Gets Extracted

| Element | Storage |
|---------|---------|
| Title, Authors, Abstract, Keywords, Year | `papers` table |
| Sections with hierarchy (level, numbering) | `sections` table |
| Paragraph text with page numbers | `sections.content` |
| Tables (with structural metadata) | `sections` (content_type="table") |
| Equations | `sections` (content_type="equation") |
| References / Bibliography | `references` table |
| DOI | `papers.doi` |

---

## 🗄️ Database Schema

### Papers Table
```sql
papers (
    id              UUID PRIMARY KEY,
    paper_id        VARCHAR(64) UNIQUE,     -- e.g. "paper_a1b2c3d4e5f6"
    title           TEXT,
    authors         TEXT[],
    abstract        TEXT,
    keywords        TEXT[],
    year            INTEGER,
    topics          TEXT[],
    doi             VARCHAR(256),
    file_path       TEXT,
    file_hash       VARCHAR(64) UNIQUE,     -- SHA-256 for dedup
    status          VARCHAR(32),            -- uploaded|parsing|parsed|failed
    parser_used     VARCHAR(32),
    page_count      INTEGER,
    created_at      TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ
)
```

### Sections Table (Hierarchical)
```sql
sections (
    id              UUID PRIMARY KEY,
    paper_id        UUID REFERENCES papers(id),
    parent_id       UUID REFERENCES sections(id),  -- tree structure
    heading         TEXT,
    level           INTEGER,                -- 1=top, 2=sub, 3=subsub
    section_number  VARCHAR(32),            -- "3.2.1"
    order_index     INTEGER,                -- reading order
    page_start      INTEGER,
    page_end        INTEGER,
    content         TEXT,                   -- full section text
    content_type    VARCHAR(32),            -- text|table|equation
    content_metadata JSONB                  -- table cells, LaTeX, etc.
)
```

### References Table
```sql
references (
    id              UUID PRIMARY KEY,
    paper_id        UUID REFERENCES papers(id),
    ref_index       INTEGER,
    raw_text        TEXT,
    title           TEXT,
    authors         TEXT[],
    year            INTEGER,
    doi             VARCHAR(256),
    venue           TEXT
)
```

---

## 🧪 Running Tests

```bash
cd backend
pytest tests/ -v
```

---

## 🐳 Docker Deployment

```bash
# Start everything (PostgreSQL + Backend)
docker-compose up -d

# View logs
docker-compose logs -f backend

# Stop
docker-compose down
```

---

## ⚙️ Configuration

All settings are managed via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+asyncpg://...` | Async database connection |
| `UPLOAD_DIR` | `data/raw` | PDF storage directory |
| `PRIMARY_PARSER` | `docling` | Primary parsing engine |
| `FALLBACK_PARSER` | `pymupdf` | Fallback parsing engine |
| `MAX_UPLOAD_SIZE_MB` | `50` | Maximum upload file size |
| `DEBUG` | `false` | Enable debug logging |
