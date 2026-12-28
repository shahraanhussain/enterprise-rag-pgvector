# Enterprise RAG (PostgreSQL + pgvector + Offline Ollama)

A fully offline, enterprise-grade **Hybrid Retrieval-Augmented Generation (RAG)** service built with **Python 3.12**, **FastAPI**, **PostgreSQL 18 (WSL)**, **pgvector (HNSW)**, **tsvector (GIN)**, **BAAI/bge-small-en-v1.5**, and **Ollama (`qwen3.5:4b`)**.

Designed for low-latency, CPU-only environments with zero external API dependencies, strict inline citations, explicit refusal on unanswerable queries, and stage-by-stage latency instrumentation.

---

## Key Features

- **100% Offline Execution:** Runs completely locally using cached `BAAI/bge-small-en-v1.5` embeddings (`HF_HUB_OFFLINE=1`) and local Ollama (`qwen3.5:4b`).
- **Hybrid RRF Retrieval (`retrieval.py`):** Combines semantic cosine similarity (`pgvector` HNSW index) with lexical full-text search (`tsvector` GIN index) via **Reciprocal Rank Fusion (RRF)** using a `FULL OUTER JOIN`.
- **Warm-State Low Latency:**
  - Preloads `BAAI/bge-small-en-v1.5` into memory at startup.
  - Reuses persistent PostgreSQL connections via `psycopg_pool.ConnectionPool`.
  - Keeps Ollama loaded in RAM (`keep_alive: "30m"`) with `think: false` for fast synthesis.
- **Grounded Synthesis & Safety:** Enforces inline exact filename citations (e.g., `[Shahraan_Hussain_US_Resume.pdf #5]`), low-similarity warnings (`top_sim < 0.55`), and explicit refusals when context is missing.
- **Automated Evaluation Suite (`eval.py`):** Verifies Retrieval Recall@3, citation accuracy, keyword grounding, refusal detection, and stage latency regressions.
- **Single-File Web UI (`ui.html`):** Zero-dependency HTML/JS interface served directly by FastAPI at `/` with source filtering, Hybrid RRF toggle, and live timing pills.

---

## Architecture

```text
User / Web UI (ui.html) / API Client
                │
                ▼
      FastAPI Service (app.py)
   ┌────────────┴────────────┐
   │  Lifespan Warm-Up       │
   │  - BGE Embeddings (RAM) │
   │  - psycopg_pool (1–4)   │
   └────────────┬────────────┘
                │
      POST /ask ▼
   ┌─────────────────────────┐
   │ Hybrid Retrieval        │  ──► PostgreSQL 18 (WSL)
   │ (retrieval.py)          │      - pgvector (HNSW cosine)
   │ FULL OUTER JOIN + RRF   │      - tsvector (GIN lexical)
   └────────────┬────────────┘
                │ Top-K Chunks + Metadata
                ▼
   ┌─────────────────────────┐
   │ Grounded Synthesis      │  ──► Ollama (localhost:11434)
   │ (think: false, 30m warm)│      - qwen3.5:4b
   └────────────┬────────────┘
                │
                ▼
   JSON Response (answer, sources, timings)
```

---

## Project Structure

| File | Purpose |
| :--- | :--- |
| `app.py` | FastAPI service with lifespan warm-up, connection pooling, `/health`, `/ask`, and `/` UI route. |
| `retrieval.py` | Hybrid RRF search (`pgvector` HNSW + `tsvector` GIN) with optional connection reuse and timing instrumentation. |
| `embeddings.py` | Offline loader for `BAAI/bge-small-en-v1.5`. |
| `chat.py` | Warm interactive CLI REPL for fast local testing without HTTP overhead. |
| `eval.py` | Automated golden Q&A evaluation suite (Recall@3, citations, keywords, refusal, latency). |
| `ui.html` | Single-file dark-mode web UI served by FastAPI. |
| `requirements.txt` | Pinned Python 3.12 dependencies. |
| `.env.example` | Template for required offline environment variables. |

---

## Performance Benchmarks (CPU-only, 16 GB RAM)

By isolating cold starts, tuning Ollama (`think: false`, `keep_alive: "30m"`), and reusing both the embedding model and PostgreSQL connection, total end-to-end latency dropped by **~8x**:

| Stage | Cold CLI | Tuned CLI | Warm Service (`chat.py` / `app.py`) |
| :--- | :--- | :--- | :--- |
| Embedding (`bge-small-en-v1.5`) | 7.82s | 7.82s | **0.16s – 0.23s** |
| DB Hybrid RRF (`pgvector` + GIN) | 2.18s | 2.18s | **0.006s – 0.059s** |
| Ollama (`qwen3.5:4b`, `llm_wall`) | 18.12s | 3.91s | **~2.9s – 3.3s** |
| **Total End-to-End** | **~26.5s** | **~13.9s** | **~3.14s – 3.52s** |

*Generation throughput on warm CPU runs averages **~84–88 tokens/sec**.*

---

## Automated Evaluation Results (`eval.py`)

```text
[PASS] aws_nat_cost        | recall=True cite=True kw=True refusal=True | embed=0.184s db=0.107s total=3.36s
[PASS] proxychains_format  | recall=True cite=True kw=True refusal=True | embed=0.161s db=0.006s total=3.14s
[PASS] k8s_hpa_refusal     | recall=True cite=True kw=True refusal=True | embed=0.178s db=0.046s total=3.52s

Score: 3/3 passed
```

---

## Quick Start (Windows 11 + WSL PostgreSQL)

### 1. Prerequisites
- **Python 3.12** with virtual environment (`.venv312`)
- **PostgreSQL 18** running in WSL with `pgvector` extension enabled
- **Ollama** running locally with `qwen3.5:4b` pulled (`ollama pull qwen3.5:4b`)
- `BAAI/bge-small-en-v1.5` cached locally for offline mode

### 2. Activate Environment & Install Dependencies
```powershell
.\.venv312\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Environment Variables
See `.env.example` for reference:
```powershell
$env:DATABASE_URL="postgresql://postgres:your_password@127.0.0.1:5432/rag_db"
$env:OLLAMA_URL="http://localhost:11434/api/chat"
$env:OLLAMA_MODEL="qwen3.5:4b"
$env:HF_HUB_OFFLINE="1"
```

### 4. Run Automated Evaluation
```powershell
python .\eval.py
```

### 5. Run Interactive CLI (Optional)
```powershell
python .\chat.py
```

### 6. Start the FastAPI Service
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Access the running service:
- **Web UI:** `http://127.0.0.1:8000/`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## API Reference

### `GET /health`
Verifies database connectivity and returns the active Ollama model.
```json
{
  "status": "ok",
  "model": "qwen3.5:4b"
}
```

### `POST /ask`
Runs hybrid RRF retrieval and grounded LLM synthesis.

**Request Body:**
```json
{
  "query": "How did I reduce AWS NAT Gateway networking costs?",
  "limit": 3,
  "source_filter": "Shahraan_Hussain_US_Resume.pdf",
  "min_similarity": 0.0,
  "hybrid": true,
  "num_predict": 300
}
```

**PowerShell Smoke Test:**
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"How did I reduce AWS NAT Gateway networking costs?","source_filter":"Shahraan_Hussain_US_Resume.pdf","limit":3}' |
  ConvertTo-Json -Depth 5
```

---

## Week 4 Operations & Handover Roadmap
- **Security:** Add `X-API-Key` middleware and structured JSON request logging.
- **Ingestion Automation:** Add SHA-256 content-hashed `POST /ingest` endpoint to skip unchanged files and upsert updates.
- **Packaging:** Add a `docker-compose.yml` for reproducible PostgreSQL + `pgvector` + FastAPI deployment.
