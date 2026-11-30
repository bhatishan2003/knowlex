# Knowlex — System Design & Architecture

This document provides a visual overview of Knowlex's end-to-end architecture, data flows, database schema, and AI pipelines.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    UI["Streamlit Frontend (frontend/app.py)"] -->|"REST / JSON"| API["FastAPI Gateway (backend/app/main.py)"]

    subgraph Routers["API v1 Routers"]
        R1["/papers (Upload, CRUD, arXiv)"]
        R2["/rag (Index, Ask, Evaluate, Stats)"]
        R3["/intelligence (Analyze, Compare, Math, Architecture)"]
        R4["/discovery (Lit Review, Timeline, Trends, Gaps)"]
    end

    API --> R1
    API --> R2
    API --> R3
    API --> R4

    subgraph Services["Core Services & Pipelines"]
        S1["Paper Ingestion Service"]
        S2["Phase 4 Advanced RAG Pipeline"]
        S3["Phase 5 Research Intelligence"]
        S4["Phase 6 Literature Discovery"]
    end

    R1 --> S1
    R2 --> S2
    R3 --> S3
    R4 --> S4

    subgraph Storage["Persistence & External Services"]
        PG["PostgreSQL (Metadata, Sections, References, 12-Dim Analysis)"]
        QD["Qdrant Vector DB (Chunk Embeddings + Metadata Payloads)"]
        FS["Local Filesystem (backend/data/raw & processed)"]
        LLM["LLM Providers (Groq / OpenAI / Gemini / Ollama)"]
        ARX["arXiv Public API"]
    end

    S1 --> PG
    S1 --> FS
    S1 --> ARX
    S1 --> S2
    S2 --> QD
    S2 --> LLM
    S3 --> PG
    S3 --> LLM
    S4 --> PG
    S4 --> S2
    S4 --> LLM
```

---

## 2. Paper Ingestion & Structure-Preserving Parsing

Every uploaded PDF (single, batch, or fetched via arXiv) goes through validation, SHA-256 deduplication, dual-engine parsing, hierarchical section linking, and best-effort vector indexing.

```mermaid
flowchart LR
    IN["PDF Upload / Batch / arXiv Fetch"] --> VAL["Validate Extension, MIME & %PDF- Header"]
    VAL --> HASH["Compute SHA-256 Hash"]
    HASH -->|"Exists in DB"| DUP["409 Duplicate Skipped"]
    HASH -->|"New Paper"| SAVE["Save PDF to data/raw/{paper_id}/"]
    SAVE --> P1["Primary Parser: Docling"]
    P1 -->|"Fails / Unavailable"| P2["Fallback Parser: PyMuPDF"]
    P1 -->|"Success"| HIER["Reconstruct Section Hierarchy & Page Provenance"]
    P2 --> HIER
    HIER --> DB["Persist Paper, Sections & References in PostgreSQL"]
    DB --> CHUNK["Structure-Aware Chunking + FastEmbed"]
    CHUNK --> QDRANT["Upsert Vectors to Qdrant"]
```

---

## 3. Phase 4: Advanced RAG Pipeline

Knowlex combines semantic vector search with technical keyword search (BM25), fuses rankings with Reciprocal Rank Fusion (RRF), optionally reranks with a cross-encoder, and enforces token-budget context management before calling the LLM.

```mermaid
flowchart TD
    Q["User Question"] --> QT["Query Transformation"]
    QT --> RW["Query Rewriting"]
    QT --> EXP["Multi-Query Expansion"]
    QT --> HYDE["HyDE Hypothetical Passage"]

    RW --> VEC["Qdrant Vector Search (BAAI/bge-small-en-v1.5)"]
    EXP --> VEC
    HYDE --> VEC

    RW --> BM25["BM25 Keyword Search (Technical Tokenizer)"]
    EXP --> BM25

    VEC --> RRF["Reciprocal Rank Fusion (RRF)"]
    BM25 --> RRF
    RRF --> RERANK["Cross-Encoder Reranker (BAAI/bge-reranker-base)"]
    RERANK --> CTX["Context Manager (Dedup, Token Budget, Compression)"]
    CTX --> PROMPT["Citation-Grounded Prompt Builder"]
    PROMPT --> LLM["LLM API (Groq / OpenAI / Gemini / Ollama / Fallback)"]
    LLM --> ANS["Synthesized Answer + Traceable Citations"]
```

---

## 4. Phase 5 & 6: Research Intelligence & Literature Discovery

```mermaid
flowchart LR
    PAPER["Parsed Paper + Sections"] --> ANALYZER["5.1 12-Dimension Analyzer"]
    ANALYZER -->|"Cached JSONB"| PG["PostgreSQL papers.analysis"]

    PG --> COMP["5.2 Multi-Paper Comparison Matrix + Caveats"]
    PAPER --> MATH["5.3 Math & Equation Explainer"]
    ANALYZER --> ARCH["5.4 Mermaid Architecture Visualizer"]

    PG --> TL["6.2 Chronological Research Timeline"]
    PG --> TREND["6.3 Trend Analysis (Architectures, Datasets, Metrics)"]
    PG --> GAP["6.4 Research Gap Identifier"]
    RAG["Phase 4 Hybrid Retrieval"] --> LIT["6.1 7-Section Literature Review Generator"]
    ANALYZER --> LIT
```

---

## 5. PostgreSQL Data Model

```mermaid
erDiagram
    PAPERS ||--o{ SECTIONS : contains
    PAPERS ||--o{ REFERENCES : cites
    SECTIONS ||--o{ SECTIONS : parent_of

    PAPERS {
        uuid id PK
        string paper_id UK
        text title
        text[] authors
        text abstract
        integer year
        text file_path
        string file_hash UK
        string status
        string parser_used
        jsonb analysis
    }

    SECTIONS {
        uuid id PK
        uuid paper_id FK
        uuid parent_id FK
        text heading
        integer level
        string section_number
        integer order_index
        integer page_start
        integer page_end
        text content
        string content_type
        jsonb content_metadata
    }

    REFERENCES {
        uuid id PK
        uuid paper_id FK
        integer ref_index
        text raw_text
        integer year
        string doi
    }
```

---

## 6. End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    actor Researcher
    participant UI as Streamlit UI
    participant API as FastAPI Backend
    participant DB as PostgreSQL
    participant QD as Qdrant
    participant LLM as Groq / LLM API

    Researcher->>UI: Upload PDF or Fetch from arXiv
    UI->>API: POST /api/v1/papers/upload
    API->>API: Validate + SHA-256 Deduplicate + Parse (Docling/PyMuPDF)
    API->>DB: Store Paper, Sections & References
    API->>QD: Chunk, Embed (FastEmbed) & Upsert Vectors
    API-->>UI: 201 Created (paper_id)

    Researcher->>UI: Ask Research Question
    UI->>API: POST /api/v1/rag/ask
    API->>API: Rewrite / Expand Query + Embed
    API->>QD: Hybrid Search (Vector + BM25 + RRF + Rerank)
    QD-->>API: Top-K Relevant Chunks + Page/Section Metadata
    API->>LLM: Prompt with Numbered Context Excerpts
    LLM-->>API: Grounded Answer with [1], [2] Citations
    API-->>UI: Answer + Interactive Citation Cards
```
