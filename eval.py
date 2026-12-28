import json
import os
import time
import urllib.request
import psycopg
from embeddings import get_embeddings
from retrieval import search_chunks

DB_URL = os.environ["DATABASE_URL"]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

SYSTEM_PROMPT = """You are a grounded RAG assistant.
Answer ONLY using the provided context chunks.
Cite sources inline using the exact filename shown in brackets, e.g., [Shahraan_Hussain_US_Resume.pdf #5].
Never speculate or imply connections that are not explicitly stated in the context.
If the context does not contain the answer, say so clearly instead of guessing."""

TEST_CASES = [
    {
        "id": "aws_nat_cost",
        "query": "How did I reduce AWS NAT Gateway networking costs?",
        "expected_source": "Shahraan_Hussain_US_Resume.pdf",
        "expected_chunk": 5,
        "expect_refusal": False,
        "must_include": ["EC2", "Elastic IP"],
    },
    {
        "id": "proxychains_format",
        "query": "What is the configuration entry format in /etc/proxychains.conf?",
        "expected_source": "linuxbasicsforhackers.pdf",
        "expected_chunk": 529,
        "expect_refusal": False,
        "must_include": ["Type", "IPaddress", "Port"],
    },
    {
        "id": "k8s_hpa_refusal",
        "query": "What is my Kubernetes HPA configuration?",
        "expected_source": "Shahraan_Hussain_US_Resume.pdf",
        "expected_chunk": None,
        "expect_refusal": True,
        "must_include": [],
    },
]


def main() -> None:
    print("Warming up embeddings and DB...")
    get_embeddings().embed_query("warmup")
    conn = psycopg.connect(DB_URL, autocommit=True)

    passed = 0
    for tc in TEST_CASES:
        t0 = time.perf_counter()
        hits, timings = search_chunks(
            tc["query"],
            limit=3,
            source_filter=tc["expected_source"] if tc["expect_refusal"] else None,
            hybrid=True,
            return_timings=True,
            conn=conn,
        )

        # 1. Check Retrieval Recall@3
        if tc["expected_chunk"] is not None:
            recall_ok = any(
                h["source"] == tc["expected_source"] and h["chunk_index"] == tc["expected_chunk"]
                for h in hits
            )
        else:
            recall_ok = True

        # 2. Generate Answer
        context_blocks = "\n\n".join(
            f"[{h['source']} #{h['chunk_index']}]\n{h['content']}" for h in hits
        )
        payload = {
            "model": OLLAMA_MODEL,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"num_predict": 220},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion:\n{tc['query']}"},
            ],
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        answer = data["message"]["content"].strip()
        total_s = time.perf_counter() - t0

        # 3. Grade checks
        citation_ok = tc["expected_source"] in answer
        keywords_ok = all(k.lower() in answer.lower() for k in tc["must_include"])
        refusal_ok = True
        if tc["expect_refusal"]:
            refusal_markers = [
                "no information",
                "not mention",
                "does not contain",
                "not provided",
                "don't have",
                "cannot answer",
                "can't answer",
                "unable to answer",
            ]
            refusal_ok = any(m in answer.lower() for m in refusal_markers)

        ok = recall_ok and keywords_ok and (refusal_ok if tc["expect_refusal"] else citation_ok)
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {tc['id']} | recall={recall_ok} cite={citation_ok} "
            f"kw={keywords_ok} refusal={refusal_ok} | "
            f"embed={timings['embed_s']:.3f}s db={timings['db_s']:.3f}s total={total_s:.2f}s"
        )
        if not ok:
            print(f"   -> Answer: {answer[:220]}...")

    conn.close()
    print(f"\nScore: {passed}/{len(TEST_CASES)} passed")


if __name__ == "__main__":
    main()
