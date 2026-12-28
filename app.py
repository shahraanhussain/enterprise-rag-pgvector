import json
import os
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field
from embeddings import get_embeddings
from retrieval import search_chunks

DB_URL = os.environ["DATABASE_URL"]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

SYSTEM_PROMPT = """You are a grounded RAG assistant.
Answer ONLY using the provided context chunks.
Cite sources inline using the exact filename shown in brackets, e.g., [Shahraan_Hussain_US_Resume.pdf #5]. Never shorten it to [source #5].
Never speculate or imply connections that are not explicitly stated in the context.
If the context does not contain the answer, say so clearly instead of guessing."""


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = Field(default=3, ge=1, le=15)
    source_filter: str | None = None
    min_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    hybrid: bool = True
    num_predict: int = Field(default=300, ge=32, le=2048)


def ns_to_s(ns: int | None) -> float:
    return (ns or 0) / 1e9


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = ConnectionPool(conninfo=DB_URL, min_size=1, max_size=4, open=True)
    get_embeddings().embed_query("warmup")
    app.state.pool = pool
    try:
        yield
    finally:
        pool.close()


app = FastAPI(title="Enterprise RAG (pgvector + Ollama)", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    with app.state.pool.connection() as conn:
        conn.execute("SELECT 1").fetchone()
    return {"status": "ok", "model": OLLAMA_MODEL}

@app.get("/")
def ui() -> FileResponse:
    return FileResponse("ui.html")

@app.post("/ask")
def ask(req_body: AskRequest) -> dict:
    t_total = time.perf_counter()

    with app.state.pool.connection() as conn:
        hits, timings = search_chunks(
            req_body.query,
            limit=req_body.limit,
            source_filter=req_body.source_filter,
            min_similarity=req_body.min_similarity,
            hybrid=req_body.hybrid,
            return_timings=True,
            conn=conn,
        )

    if not hits:
        return {
            "answer": "No matching chunks found in PostgreSQL.",
            "low_similarity_warning": False,
            "sources": [],
            "timings": {**timings, "total_s": round(time.perf_counter() - t_total, 4)},
        }

    top_sim = hits[0]["similarity"]
    context_blocks = "\n\n".join(
        f"[{h['source']} #{h['chunk_index']} | sim={h['similarity']:.4f}]\n{h['content']}"
        for h in hits
    )

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "options": {"num_predict": req_body.num_predict},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion:\n{req_body.query}"},
        ],
    }

    http_req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_llm = time.perf_counter()
    try:
        with urllib.request.urlopen(http_req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}") from exc
    llm_wall_s = time.perf_counter() - t_llm

    eval_s = ns_to_s(data.get("eval_duration"))
    eval_tok = data.get("eval_count") or 0
    tok_s = (eval_tok / eval_s) if eval_s > 0 else 0.0

    return {
        "answer": data["message"]["content"].strip(),
        "low_similarity_warning": top_sim < 0.55,
        "sources": [
            {
                "source": h["source"],
                "chunk_index": h["chunk_index"],
                "similarity": round(h["similarity"], 4),
                "rrf_score": round(h["rrf_score"], 4),
            }
            for h in hits
        ],
        "timings": {
            "embed_s": round(timings["embed_s"], 4),
            "db_s": round(timings["db_s"], 4),
            "ollama_load_s": round(ns_to_s(data.get("load_duration")), 4),
            "prompt_eval_s": round(ns_to_s(data.get("prompt_eval_duration")), 4),
            "prompt_tokens": data.get("prompt_eval_count") or 0,
            "gen_s": round(eval_s, 4),
            "gen_tokens": eval_tok,
            "tok_per_s": round(tok_s, 2),
            "llm_wall_s": round(llm_wall_s, 4),
            "total_s": round(time.perf_counter() - t_total, 4),
        },
    }
