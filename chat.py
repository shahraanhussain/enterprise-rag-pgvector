import json
import os
import time
import urllib.error
import urllib.request
import psycopg
from embeddings import get_embeddings
from retrieval import search_chunks

DB_URL = os.environ["DATABASE_URL"]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

SYSTEM_PROMPT = """You are a grounded RAG assistant.
Answer ONLY using the provided context chunks.
Cite sources inline using the exact filename shown in brackets, e.g., [Shahraan_Hussain_US_Resume.pdf #5]. Never shorten it to [source #5].
If the context does not contain the answer, say so clearly instead of guessing."""


def ns_to_s(ns: int | None) -> float:
    return (ns or 0) / 1e9


def main() -> None:
    print("Warming up embeddings and PostgreSQL connection...")
    t_warm = time.perf_counter()
    get_embeddings().embed_query("warmup")
    conn = psycopg.connect(DB_URL, autocommit=True)
    print(f"Ready in {time.perf_counter() - t_warm:.2f}s. Type 'exit' to quit.\n")

    try:
        while True:
            question = input("Ask> ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                break

            t_total = time.perf_counter()
            hits, timings = search_chunks(
                question,
                limit=3,
                hybrid=True,
                return_timings=True,
                conn=conn,
            )
            if not hits:
                print("No matching chunks found.\n")
                continue

            context_blocks = "\n\n".join(
                f"[{h['source']} #{h['chunk_index']} | sim={h['similarity']:.4f}]\n{h['content']}"
                for h in hits
            )

            payload = {
                "model": OLLAMA_MODEL,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion:\n{question}"},
                ],
            }

            req = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            t_llm = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.URLError as exc:
                print(f"Ollama error: {exc}\n")
                continue
            llm_wall_s = time.perf_counter() - t_llm
            total_s = time.perf_counter() - t_total

            print("\n" + data["message"]["content"].strip())
            print("\n--- Sources ---")
            for h in hits:
                print(f"[{h['similarity']:.4f} | rrf={h['rrf_score']:.4f}] {h['source']} #{h['chunk_index']}")

            eval_s = ns_to_s(data.get("eval_duration"))
            eval_tok = data.get("eval_count") or 0
            tok_s = (eval_tok / eval_s) if eval_s > 0 else 0.0

            print(
                f"\n--- Timing ---\n"
                f"embed={timings['embed_s']:.3f}s | db={timings['db_s']:.3f}s | "
                f"ollama_load={ns_to_s(data.get('load_duration')):.2f}s | "
                f"prompt_eval={ns_to_s(data.get('prompt_eval_duration')):.2f}s ({data.get('prompt_eval_count') or 0} tok) | "
                f"gen={eval_s:.2f}s ({eval_tok} tok, {tok_s:.1f} tok/s) | "
                f"llm_wall={llm_wall_s:.2f}s | total={total_s:.2f}s\n"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
