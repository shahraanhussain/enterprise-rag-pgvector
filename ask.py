import json
import os
import sys
import time
import urllib.error
import urllib.request
from retrieval import search_chunks

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

SYSTEM_PROMPT = """You are a grounded RAG assistant.
Answer ONLY using the provided context chunks.
Cite sources inline using the exact filename shown in brackets, e.g., [Shahraan_Hussain_US_Resume.pdf #5]. Never shorten it to [source #5].
If the context does not contain the answer, say so clearly instead of guessing."""


def ns_to_s(ns: int | None) -> float:
    return (ns or 0) / 1e9


def main() -> None:
    t_total_start = time.perf_counter()

    args = sys.argv[1:]
    source_filter = None
    limit = 5
    min_sim = 0.0

    if "--source" in args:
        idx = args.index("--source")
        source_filter = args[idx + 1]
        del args[idx : idx + 2]

    if "--limit" in args:
        idx = args.index("--limit")
        limit = int(args[idx + 1])
        del args[idx : idx + 2]

    if "--min-sim" in args:
        idx = args.index("--min-sim")
        min_sim = float(args[idx + 1])
        del args[idx : idx + 2]

    question = " ".join(args).strip()
    if not question:
        print('Usage: python .\\ask.py [--source FILE] [--limit N] [--min-sim FLOAT] "your question"')
        return

    hits, timings = search_chunks(
        question,
        limit=limit,
        source_filter=source_filter,
        min_similarity=min_sim,
        hybrid=True,
        return_timings=True,
    )
    if not hits:
        print("No matching chunks found in PostgreSQL.")
        return

    top_sim = hits[0]["similarity"]
    if top_sim < 0.55:
        print(f"[warning] Low top cosine similarity ({top_sim:.4f}); answer may be weak or off-topic.\n")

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
            {
                "role": "user",
                "content": f"Context:\n{context_blocks}\n\nQuestion:\n{question}",
            },
        ],
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_llm_start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise SystemExit(f"Could not reach Ollama at {OLLAMA_URL}: {exc}") from exc
    llm_wall_s = time.perf_counter() - t_llm_start
    total_s = time.perf_counter() - t_total_start

    print(data["message"]["content"].strip())
    print("\n--- Sources ---")
    for h in hits:
        print(f"[{h['similarity']:.4f} | rrf={h['rrf_score']:.4f}] {h['source']} #{h['chunk_index']}")

    load_s = ns_to_s(data.get("load_duration"))
    prompt_s = ns_to_s(data.get("prompt_eval_duration"))
    eval_s = ns_to_s(data.get("eval_duration"))
    prompt_tok = data.get("prompt_eval_count") or 0
    eval_tok = data.get("eval_count") or 0
    tok_s = (eval_tok / eval_s) if eval_s > 0 else 0.0

    print(
        f"\n--- Timing ---\n"
        f"embed={timings['embed_s']:.2f}s | db={timings['db_s']:.2f}s | "
        f"ollama_load={load_s:.2f}s | prompt_eval={prompt_s:.2f}s ({prompt_tok} tok) | "
        f"gen={eval_s:.2f}s ({eval_tok} tok, {tok_s:.1f} tok/s) | "
        f"llm_wall={llm_wall_s:.2f}s | total={total_s:.2f}s"
    )


if __name__ == "__main__":
    main()