# search_documents.py
# ---------------------------------------------------------
# Take a user query, embed it with Gemini, fetch stored
# chunks+embeddings from PostgreSQL, compute cosine similarity,
# and print Top-K most relevant chunks.
# ---------------------------------------------------------

import os
import argparse
import math
from typing import List, Tuple

import psycopg2
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv, find_dotenv


# ---------- .env helpers ----------

def load_env():
    """
    Loads .env reliably regardless of current working directory.
    Throws a clear error if the file or required keys are missing.
    """
    env_path = find_dotenv(usecwd=True)
    if not env_path:
        raise RuntimeError(
            "Couldn't find a .env file."
        )
    load_dotenv(env_path, override=True)


# ---------- Database setup and config ----------

def get_db_conn():
    load_env()
    pg_url = os.getenv("POSTGRES_URL")
    if not pg_url:
        raise RuntimeError("POSTGRES_URL missing in .env")
    return psycopg2.connect(pg_url)


def configure_gemini():
    load_env()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    genai.configure(api_key=api_key)


# ---------- Embeddings ----------

_EMBED_MODEL = "models/text-embedding-004"

def embed_query(text: str) -> List[float]:
    resp = genai.embed_content(model=_EMBED_MODEL, content=text)
    vec = resp.get("embedding")
    if not vec:
        raise RuntimeError("Gemini returned no embedding.")
    return vec


# ---------- DB fetch ----------

def fetch_all_chunks(conn, filename_filter: str = None, min_words: int = 0) -> List[Tuple[str, list, str]]:
    """
    Returns a list of (chunk_text, embedding, filename).
    You can optionally filter by filename and/or min_words in the chunk.
    """
    with conn.cursor() as cur:
        if filename_filter:
            cur.execute(
                "SELECT chunk_text, embedding, filename FROM documents WHERE filename = %s",
                (filename_filter,)
            )
        else:
            cur.execute("SELECT chunk_text, embedding, filename FROM documents")
        rows = cur.fetchall()

    if min_words > 0:
        rows = [r for r in rows if len((r[0] or "").split()) >= min_words]
    return rows


# ---------- Cosine similarity ----------

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


# ---------- CLI ----------

def parse_args():
    p = argparse.ArgumentParser(
        description="Search indexed chunks by semantic similarity to your query."
    )
    p.add_argument("--query", required=True, help="Your search query text.")
    p.add_argument("--top-k", type=int, default=5, help="How many results to show. Default: 5.")
    p.add_argument("--filename", default=None, help="Optional: only search within this filename.")
    p.add_argument("--min-words", type=int, default=0, help="Optional: ignore chunks shorter than N words.")
    p.add_argument("--preview-chars", type=int, default=180, help="Characters to preview per result. Default: 180.")
    return p.parse_args()


# ---------- Main ----------

def main():
    args = parse_args()
    configure_gemini()

    #Embed the query
    q_vec = np.asarray(embed_query(args.query), dtype=float)

    #Fetch candidate chunks
    with get_db_conn() as conn:
        rows = fetch_all_chunks(conn, filename_filter=args.filename, min_words=args.min_words)

    if not rows:
        print("No chunks found in the database.")
        return

    #Score by cosine
    scored = []
    for chunk_text, emb_list, filename in rows:
        emb = np.asarray(emb_list, dtype=float)
        score = cosine(q_vec, emb)
        scored.append((score, chunk_text, filename))

    #Sort and show Top-K
    scored.sort(key=lambda x: x[0], reverse=True)
    topk = scored[: max(1, args.top_k)]

    print(f"\nTop {len(topk)} results for query: {args.query!r}\n")
    for rank, (score, chunk_text, filename) in enumerate(topk, 1):
        preview = (chunk_text or "")[: args.preview_chars].replace("\n", " ")
        print(f"[{rank}] score={score:.3f}  file={filename}")
        print(f"    {preview}{'…' if len(chunk_text) > args.preview_chars else ''}\n")


if __name__ == "__main__":
    main()
