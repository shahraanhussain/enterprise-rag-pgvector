import os
from pathlib import Path
import psycopg
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from embeddings import get_embeddings

DB_URL = os.environ["DATABASE_URL"]
DOCS_DIR = Path(__file__).parent / "docs"


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def main() -> None:
    files = sorted(
        p for p in DOCS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
    )
    if not files:
        print(f"No .txt, .md, or .pdf files found in {DOCS_DIR}")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    emb = get_embeddings()

    with psycopg.connect(DB_URL) as conn:
        for path in files:
            text = extract_text(path)
            if not text:
                print(f"Skipped empty file: {path.name}")
                continue

            doc_id = conn.execute(
                """
                INSERT INTO documents (source)
                VALUES (%s)
                ON CONFLICT (source) DO UPDATE SET source = EXCLUDED.source
                RETURNING id
                """,
                (path.name,),
            ).fetchone()[0]

            conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))

            chunks = splitter.split_text(text)
            vectors = emb.embed_documents(chunks)

            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                conn.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (doc_id, idx, chunk, vec_literal),
                )
            print(f"Ingested {path.name}: {len(chunks)} chunks")
        conn.commit()


if __name__ == "__main__":
    main()