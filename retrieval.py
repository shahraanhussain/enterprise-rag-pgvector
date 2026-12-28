import os
import time
import psycopg
from embeddings import get_embeddings

DB_URL = os.environ["DATABASE_URL"]


def search_chunks(
    query: str,
    limit: int = 5,
    source_filter: str | None = None,
    min_similarity: float = 0.0,
    hybrid: bool = True,
    return_timings: bool = False,
    conn: psycopg.Connection | None = None,
) -> list[dict] | tuple[list[dict], dict[str, float]]:
    t0 = time.perf_counter()
    q_vec = get_embeddings().embed_query(query)
    embed_s = time.perf_counter() - t0

    vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"

    where_clauses = ["(1 - (c.embedding <=> %s::vector)) >= %s"]
    params: list[object] = [vec_literal, min_similarity]

    if source_filter:
        where_clauses.append("d.source = %s")
        params.append(source_filter)

    where_sql = " AND ".join(where_clauses)

    if hybrid:
        sql = f"""
        WITH vec_ranked AS (
            SELECT
                c.id,
                d.source,
                c.chunk_index,
                c.content,
                1 - (c.embedding <=> %s::vector) AS similarity,
                ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS vec_rank
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s::vector
            LIMIT 25
        ),
        lex_ranked AS (
            SELECT
                c.id,
                d.source,
                c.chunk_index,
                c.content,
                1 - (c.embedding <=> %s::vector) AS similarity,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(c.content_tsv, websearch_to_tsquery('english', %s)) DESC
                ) AS lex_rank
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.content_tsv @@ websearch_to_tsquery('english', %s)
              {"AND d.source = %s" if source_filter else ""}
            LIMIT 25
        )
        SELECT
            COALESCE(v.source, l.source) AS source,
            COALESCE(v.chunk_index, l.chunk_index) AS chunk_index,
            COALESCE(v.similarity, l.similarity) AS similarity,
            COALESCE(v.content, l.content) AS content,
            (COALESCE(1.0 / (60 + v.vec_rank), 0.0) + COALESCE(1.0 / (60 + l.lex_rank), 0.0)) AS rrf_score
        FROM vec_ranked v
        FULL OUTER JOIN lex_ranked l ON l.id = v.id
        ORDER BY rrf_score DESC, similarity DESC
        LIMIT %s
        """
        lex_params: list[object] = [vec_literal, query, query]
        if source_filter:
            lex_params.append(source_filter)
        full_params = [vec_literal, vec_literal, *params, vec_literal, *lex_params, limit]
    else:
        sql = f"""
        SELECT
            d.source,
            c.chunk_index,
            1 - (c.embedding <=> %s::vector) AS similarity,
            c.content,
            1 - (c.embedding <=> %s::vector) AS rrf_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE {where_sql}
        ORDER BY c.embedding <=> %s::vector
        LIMIT %s
        """
        full_params = [vec_literal, *params, vec_literal, limit]

    t1 = time.perf_counter()
    if conn is not None:
        rows = conn.execute(sql, full_params).fetchall()
    else:
        with psycopg.connect(DB_URL) as temp_conn:
            rows = temp_conn.execute(sql, full_params).fetchall()
    db_s = time.perf_counter() - t1

    hits = [
        {
            "source": source,
            "chunk_index": idx,
            "similarity": float(sim),
            "rrf_score": float(rrf),
            "content": content,
        }
        for source, idx, sim, content, rrf in rows
    ]

    if return_timings:
        return hits, {"embed_s": embed_s, "db_s": db_s}
    return hits