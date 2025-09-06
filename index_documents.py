# index_documents.py
# ---------------------------------------------------------
# Load PDF/DOCX files, split to chunks, embed with Gemini,
# and store in PostgreSQL. Creates the table if missing.
# Robust .env loading included.
# ---------------------------------------------------------

import os
import re
import argparse
import datetime
from typing import List

import psycopg2
from dotenv import load_dotenv, find_dotenv
from PyPDF2 import PdfReader
from docx import Document
import google.generativeai as genai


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


def ensure_table(conn):
    with conn.cursor() as cur:
        cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id SERIAL PRIMARY KEY,
            chunk_text     TEXT      NOT NULL,
            embedding      float8[]  NOT NULL,
            filename       TEXT      NOT NULL,
            split_strategy TEXT      NOT NULL,
            created_at     TIMESTAMP NOT NULL DEFAULT NOW()
        );
        """)
    conn.commit()


def configure_gemini():
    load_env()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    genai.configure(api_key=api_key)


# ---------- File loading helpers ----------

def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    text_parts = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        text_parts.append(txt)
    return _normalize_text("\n".join(text_parts))


def load_docx(path: str) -> str:
    doc = Document(path)
    return _normalize_text("\n".join(p.text for p in doc.paragraphs))


def load_text_from_file(path: str) -> str:
    path_lower = path.lower()
    if path_lower.endswith(".pdf"):
        return load_pdf(path)
    if path_lower.endswith(".docx"):
        return load_docx(path)
    raise ValueError(f"Unsupported file type: {path}")


def _normalize_text(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- Chunking strategies ----------

def split_fixed(text: str, chunk_size: int = 200, overlap: int = 40) -> List[str]:
    """Fixed-size by words with overlap."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
    return chunks


def split_sentences(text: str) -> List[str]:
    if not text.strip():
        return []
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 1]


def split_paragraphs(text: str) -> List[str]:
    if not text.strip():
        return []
    paras = re.split(r'\n\s*\n', text.strip())
    return [p.strip() for p in paras if len(p.strip()) > 1]


def make_chunks(text: str, strategy: str, chunk_size: int, overlap: int) -> List[str]:
    strategy = strategy.lower()
    if strategy == "fixed":
        return split_fixed(text, chunk_size=chunk_size, overlap=overlap)
    elif strategy == "sentences":
        return split_sentences(text)
    elif strategy == "paragraphs":
        return split_paragraphs(text)
    else:
        raise ValueError("split_strategy must be one of: fixed, sentences, paragraphs")


# ---------- Embedding generation ----------

_EMBED_MODEL = "models/text-embedding-004"

def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    out = []
    for t in texts:
        resp = genai.embed_content(model=_EMBED_MODEL, content=t)
        vec = resp.get("embedding")
        if not vec:
            raise RuntimeError("Gemini returned no embedding.")
        out.append(vec)
    return out


# ---------- Main indexing workflow ----------

def index_file(conn, path: str, split_strategy: str, chunk_size: int, overlap: int):
    filename = os.path.basename(path)
    print(f"Loading: {filename}")
    text = load_text_from_file(path)
    if not text:
        print(f"(empty text) skipping {filename}")
        return

    chunks = make_chunks(text, split_strategy, chunk_size, overlap)
    if not chunks:
        print(f"(no chunks) skipping {filename}")
        return

    print(f"Chunks: {len(chunks)} | Strategy: {split_strategy}")
    vectors = embed_texts(chunks)

    with conn.cursor() as cur:
        for chunk_text, embedding in zip(chunks, vectors):
            cur.execute(
                """
                INSERT INTO documents (chunk_text, embedding, filename, split_strategy, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (chunk_text, embedding, filename, split_strategy, datetime.datetime.now(datetime.UTC)
)
            )
    conn.commit()
    print(f"   Inserted: {len(chunks)} rows for {filename}")


def iter_paths(root: str) -> List[str]:
    root = os.path.abspath(root)
    if os.path.isfile(root):
        return [root]
    exts = {".pdf", ".docx"}
    paths = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f.lower())[1] in exts:
                paths.append(os.path.join(dirpath, f))
    return sorted(paths)


# ---------- CLI ----------

def parse_args():
    p = argparse.ArgumentParser(
        description="Index PDF/DOCX files: chunk -> embed (Gemini) -> store in PostgreSQL."
    )
    p.add_argument("--path", required=True, help="File or folder to index (.pdf / .docx).")
    p.add_argument("--split-strategy", default="fixed", choices=["fixed", "sentences", "paragraphs"], help="How to split the text. Default: fixed.")
    p.add_argument("--chunk-size", type=int, default=200, help="Words per chunk (fixed). Default: 200.")
    p.add_argument("--overlap", type=int, default=40, help="Word overlap between chunks (fixed). Default: 40.")
    return p.parse_args()


def main():
    args = parse_args()
    configure_gemini()
    with get_db_conn() as conn:
        ensure_table(conn)
        paths = iter_paths(args.path)
        if not paths:
            print("No PDF/DOCX files found.")
            return
        for pth in paths:
            try:
                index_file(
                    conn=conn,
                    path=pth,
                    split_strategy=args.split_strategy,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap
                )
            except Exception as e:
                print(f"Error indexing {os.path.basename(pth)}: {e}")
    print("Done.")


if __name__ == "__main__":
    main()
