# Advanced Multimodal & Agentic RAG

> An Advanced Multimodal and Agentic Retrieval-Augmented Generation Framework for Evidence-Grounded Multi-Document Question Answering.

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose *(optional for local PostgreSQL / Qdrant)*
- An API key for at least one LLM provider: **Google Gemini**, **OpenAI**, or **Groq**
- *(Optional)* **Pinecone** API key for managed vector search, **AWS credentials** for S3/Lambda deployment

### 1. Clone & Configure

```bash
# Copy environment template
cp .env.example .env

# Edit .env and configure:
#   LLM_PROVIDER=gemini|openai|groq and the matching API key
#   DATABASE_PROVIDER=postgres|sqlite
#   VECTOR_DB_PROVIDER=chroma|pinecone|qdrant
#   STORAGE_PROVIDER=local|s3  (set S3_BUCKET, S3_REGION, S3_PREFIX when using s3)
```

### 2. Start Infrastructure *(optional)*

```bash
# Start PostgreSQL; default vector store is local ChromaDB
docker-compose up -d

# Optional: start Qdrant when VECTOR_DB_PROVIDER=qdrant
docker-compose --profile qdrant up -d
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Open the UI

Navigate to **http://localhost:8000** in your browser.

---

## 📂 Project Structure

```text
├── backend/
│   ├── main.py              # FastAPI application entry point
│   ├── lambda_handler.py    # AWS Lambda + API Gateway handler (Mangum)
│   ├── config/              # Pydantic Settings configuration
│   ├── storage/             # Document storage backends (local disk, Amazon S3)
│   ├── agent/               # LangGraph StateGraph orchestrator, tools (incl. VisionQATool), Pandas Agent
│   ├── routing/             # Intent classifier & tiered model router
│   ├── verification/        # Answer grounding & contradiction verification
│   ├── evaluation/          # RAGAS / custom retrieval metrics & 5-architecture benchmark runner
│   ├── api/                 # API endpoints (health, auth, query, conversations, evaluation, usage)
│   ├── security/            # Enterprise Guardrails (Input, Output, Code AST, Ingestion)
│   ├── ingestion/           # Document upload & ingestion pipeline
│   ├── processing/          # Document processors (PDF, TXT, MD, CSV/XLSX, DOCX, images/OCR/VLM)
│   │   ├── chunking/        # Chunking strategies (fixed, sentence)
│   │   └── vlm/             # Vision model providers (Gemini, OpenAI)
│   ├── embeddings/          # Embedding providers (SentenceTransformers, OpenAI, Gemini)
│   ├── retrieval/           # Hybrid retrieval (BM25 + Vector + RRF + Cross-Encoder Reranker + Semantic Cache)
│   │   └── vector_store/    # Vector DB backends (ChromaDB, Pinecone, Qdrant)
│   ├── generation/          # LLM integration, conversation memory & answer generation
│   │   └── llm/             # LLM providers (OpenAI, Gemini, Groq)
│   ├── database/            # SQLAlchemy models & repositories
│   └── schemas/             # Pydantic request/response models
├── scripts/
│   ├── deploy_aws.ps1       # AWS CLI + Docker deployment script (no SAM CLI required)
│   └── reindex_from_sqlite.py  # Rebuild BM25 & vector indexes from SQLite chunks
├── vanilla_frontend/        # Static Web UI (HTML/CSS/JS)
├── tests/                   # Automated pytest suite
├── template.yaml            # AWS SAM template (Lambda + HTTP API Gateway v2 + S3 bucket)
├── Dockerfile               # Standard container build (Render / Docker)
├── Dockerfile.lambda        # AWS Lambda Python 3.12 container image
├── docker-compose.yml       # PostgreSQL + optional Qdrant service
├── render.yaml              # Render deployment blueprint
├── vercel.json              # Vercel frontend rewrite config
├── DEPLOYMENT_GUIDE.md      # Render + Vercel + AWS Lambda/S3 deployment guide
└── requirements.txt         # Python dependencies
```

## 🧪 Running Tests & Re-indexing

```bash
# Run the test suite (99 tests passing)
pytest tests/ -v

# Rebuild bm25_index.json and vector store from local SQLite chunks (optional)
python -m scripts.reindex_from_sqlite --clear-owner-key
```

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check (API, DB, vector store, BM25, embeddings) |
| `POST` | `/api/v1/documents/upload` | Upload a document (local disk or Amazon S3) |
| `GET` | `/api/v1/documents/` | List all documents |
| `GET` | `/api/v1/documents/{id}` | Get document details |
| `POST` | `/api/v1/documents/{id}/retry` | Retry ingestion for a failed document |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document and its indexed chunks |
| `POST` | `/api/v1/query` | Ask a question (hybrid/agentic routing, citations, semantic cache) |
| `POST` | `/api/v1/query_stream` | Streaming question answering with secret redaction |
| `GET` | `/api/v1/cache/stats` | View Semantic Cache hit rate & metrics |
| `POST` | `/api/v1/cache/clear` | Flush Semantic Cache |
| `GET` | `/api/v1/guardrails/stats` | Security audit metrics (injections blocked, PII masked, secrets redacted) |
| `GET` | `/api/v1/evaluation/results` | Fetch latest single-pipeline evaluation results |
| `POST` | `/api/v1/evaluation/run` | Trigger single-pipeline evaluation in background |
| `GET` | `/api/v1/evaluation/experiments` | Fetch latest 5-architecture comparison report |
| `POST` | `/api/v1/evaluation/experiments/run` | Trigger 5-architecture comparison run in background |

## 🏗️ Architecture

```text
User Query → Guardrails (Input & PII) → Semantic Cache → Intent & Model Router
  → [RAG | LangGraph Agent | Pandas Agent | Visual VLM | Chitchat]
  → Hybrid Search (Vector + BM25 + RRF) → Cross-Encoder Reranker
  → Tiered LLM (OpenAI / Gemini / Groq) → Verification
  → Guardrails (Output Secrets & Unsafe Content) → Answer + Page Citations + Follow-Up Memory
```

### Key Features
- **LangGraph Agentic Orchestrator**: Compiled `StateGraph` workflow (`decompose → plan → execute_tool → synthesize`) that decomposes complex questions into subtasks, dispatches across ChromaDB/Pinecone/Qdrant hybrid search, Pandas tabular analysis, knowledge graph search, and VLM image interpretation (`vision_qa`), with self-correction retries, token budgets, loop detection, page citations, and follow-up conversation memory.
- **Hybrid Retrieval & Reranking**: Merges BM25 keyword search and dense vector search using Reciprocal Rank Fusion (`rrf_k = 60`, weights `0.3` / `0.7`) with optional Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Multi-Provider Model Routing**: Routes queries across **OpenAI, Gemini, and Groq** (`FAST`, `REASONING`, and `VISION` tiers) by task and complexity, with chitchat fast-paths that bypass retrieval.
- **Enterprise Guardrails**: 4-layer defense system:
  - *Input Safety & PII Masking*: Blocks prompt injection/jailbreak attempts (`400 Bad Request`) and masks PII (SSN, credit cards, emails, phone numbers).
  - *Code Execution AST Sandboxing*: Restricts imports, dangerous builtins (`eval`, `exec`, `open`), file writes, and dunder reflection in the Pandas Agent.
  - *Ingestion Guardrail*: Neutralizes indirect prompt injection embedded inside document chunks before vectorization.
  - *Output Secret & Safety Filtering*: Redacts leaked API keys (including OpenAI, Pinecone, Google, and AWS `AKIA...` keys), bearer tokens, DB URLs, and unsafe output patterns (`UNSAFE_OUTPUT_PATTERNS`).
  - *Streaming Secret Filter*: Sliding-window buffer intercepting split/cross-chunk secrets in SSE/`query_stream` responses.
  - *Security Audit API*: Real-time metrics via `/api/v1/guardrails/stats`.
- **Document Storage Backends**: Local disk (default) or **Amazon S3** (`STORAGE_PROVIDER=s3`, `S3_BUCKET`, `S3_REGION`, `S3_PREFIX`) with automatic temp-file cleanup for ingestion, Pandas, and VLM tools.
- **Vector Backends**: ChromaDB (default local), **Pinecone** (managed serverless), or **Qdrant** (Docker).
- **Contextual Chunking & Caching**: Anthropic-style metadata headers (`[Document: ... | Section: ... | Page: ...]`), thread-safe Pandas DataFrame LRU cache, and cosine-similarity Semantic Cache.
- **Deployment Options**:
  - **Render + Vercel** (`render.yaml`, `vercel.json`, `Dockerfile`)
  - **AWS Lambda + API Gateway + S3** ([backend/lambda_handler.py](backend/lambda_handler.py), [Dockerfile.lambda](Dockerfile.lambda), [template.yaml](template.yaml), and [scripts/deploy_aws.ps1](scripts/deploy_aws.ps1)). See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md).

Production requires a non-placeholder `AUTH_SECRET`. Usage limits are disabled by default; set `USAGE_MAX_TOKENS` or `USAGE_MAX_COST_USD` to a positive value to enforce limits over `USAGE_WINDOW_DAYS`.

## 📊 Benchmark Summary

### 1. Differentiated Retrieval Benchmark (36 Verified Queries × 4 Pipelines = 144 Runs)

Generated via [run_retrieval_benchmark.py](scripts/run_retrieval_benchmark.py) and saved in [backend/evaluation/retrieval_benchmark.md](backend/evaluation/retrieval_benchmark.md) and [backend/evaluation/retrieval_benchmark.json](backend/evaluation/retrieval_benchmark.json) (Pinecone `all-mpnet-base-v2` 768-dim / 301 vectors + BM25 / 295 chunks + Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`):

| Configuration | Doc R@5 | Doc MRR | Doc NDCG@5 | Page R@5 | Page MRR | Page NDCG@5 | Context Hit@5 | Avg (ms) | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vector Only (Vanilla)** | 0.972 | 0.938 | 0.952 | **0.944** | 0.786 | 0.825 | 0.861 | 330.5 | 429.6 |
| **BM25 Only (Keyword)** | **1.000** | **1.000** | **1.000** | 0.764 | 0.736 | 0.732 | 0.889 | **0.9** | **2.0** |
| **Hybrid RRF (Vector + BM25)** | 0.972 | 0.958 | 0.962 | 0.889 | 0.765 | 0.800 | 0.861 | 334.0 | 384.2 |
| **Hybrid + Reranker** | **1.000** | **1.000** | **1.000** | 0.889 | **0.836** | **0.834** | **0.944** | 940.5 | 1,412.9 |

**Key Takeaways:**
- **BM25 Only** is sub-millisecond (`0.9 ms`) and hits `1.000` doc-level recall, but drops sharply on page-level recall (`0.764`) and page MRR (`0.736`).
- **Vector Only** achieves high page recall (`0.944`) at `330.5 ms` avg, but trails on exact-match document MRR (`0.938`) and `Context Hit@5` (`0.861`).
- **Hybrid RRF** lifts document MRR (`0.938 → 0.958`) and NDCG@5 (`0.952 → 0.962`) at `+3.5 ms` avg overhead (lower P95: `384.2 ms`).
- **Hybrid + Reranker** achieves the best overall quality: **`Doc R@5 / MRR / NDCG@5 = 1.000`**, **`Page MRR = 0.836`** (`+6.4%` vs Vector, `+13.6%` vs BM25), **`Page NDCG@5 = 0.834`**, and **`Context Hit@5 = 0.944`** (`+8.3 pts` vs Vector) at `940.5 ms` avg.

### 2. End-to-End Generation Run (Prior 12-Query Run, 60/60 `200 OK`)

Recorded in [backend/evaluation/experiment_comparison.md](backend/evaluation/experiment_comparison.md) (`2026-12-29`, Gemini `gemini-3.5-flash-lite` / `gemini-2.5-flash`, semantic cache disabled):

| Architecture | Avg Latency (ms) | P95 Latency (ms) | Cost ($) | Success Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Vanilla RAG** *(baseline)* | 11,832.5 | 20,296.4 | `$0.0027` | 100.0% (12/12) |
| **Hybrid RAG** | 13,454.9 | 20,215.3 | `$0.0027` | 100.0% (12/12) |
| **Hybrid + Reranker** | 17,588.4 | 23,503.3 | `$0.0028` | 100.0% (12/12) |
| **Advanced RAG** | 15,637.1 | 52,452.4 | `$0.0028` | 100.0% (12/12) |
| **Agentic RAG** | 39,637.5 | 50,726.4 | `$0.0150` | 100.0% (12/12) |

> *Notes:* In that prior end-to-end run, the 4 non-agentic presets hit the server's active hybrid+reranker pipeline (internal-secret-gated override headers are now wired in `/api/v1/query`). `Agentic RAG` uses multi-step `REASONING`-tier calls (`gemini-2.5-flash`), trading higher latency/cost for query decomposition, self-correction, and multimodal tool use.

### Reproduce Benchmarks

```bash
# Differentiated 36-query x 4-pipeline retrieval benchmark (~1-2 min, no LLM calls):
python -m scripts.run_retrieval_benchmark

# Full end-to-end comparison via live API (SEMANTIC_CACHE_ENABLED=false):
curl -X POST http://127.0.0.1:8000/api/v1/evaluation/experiments/run \
  -H "X-Internal-Secret: <AUTH_SECRET>"
```

## 📋 Development Phases

- [x] **Phase 1** — Baseline RAG (PDF → chunks → embeddings → vector search → LLM)
- [x] **Phase 2** — Hybrid Search (BM25 + RRF + cross-encoder reranking + query rewriting)
- [x] **Phase 3** — Multimodal (OCR + VLM for images/charts/diagrams)
- [x] **Phase 4** — Structured Data (CSV/Excel via Pandas Agent with AST sandbox)
- [x] **Phase 5** — Knowledge Graph (Neo4j + multi-hop reasoning)
- [x] **Phase 6** — Agentic RAG (LangGraph `StateGraph`, decomposition, self-correction, multimodal tools)
- [x] **Phase 7** — Reliability (page citations, verification, contradiction detection, follow-up memory)
- [x] **Phase 8** — Evaluation (RAGAS/custom retrieval metrics, token/cost tracking, 5-architecture comparison)

## 📄 License

This project is for educational and research purposes.
