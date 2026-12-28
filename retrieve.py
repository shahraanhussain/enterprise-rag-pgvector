import os
import sys
import psycopg
from embeddings import get_embeddings

DB_URL = os.environ["DATABASE_URL"]


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "enterprise rag pgvector"
    q_vec = get_embeddings().embed_query(query)
    vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"

    with psycopg.connect(DB_URL) as conn:
        rows = conn.execute(
            """
            SELECT d.source, c.chunk_index, 1 - (c.embedding <=> %s::vector) AS similarity, c.content
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT 5
            """,
            (vec_literal, vec_literal),
        ).fetchall()

    for source, idx, sim, content in rows:
        print(f"[{sim:.4f}] {source} #{idx}: {content[:220].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()