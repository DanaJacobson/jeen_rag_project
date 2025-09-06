# Jeen RAG Project

A simple pipeline for semantic search over your PDF and DOCX files using Gemini embeddings and PostgreSQL. Built as a minimal Retrieval-Augmented Generation (RAG) system.

## Features

- **Indexing:**  
  - Loads PDF and DOCX files from a folder (recursively).
  - Splits documents into chunks (by fixed size, sentence, or paragraph).
  - Generates embeddings for each chunk using Gemini.
  - Stores everything in a PostgreSQL database.

- **Semantic Search:**  
  - Embeds your search query with Gemini.
  - Finds and ranks the most relevant chunks using cosine similarity.
  - Shows the best-matching snippets, with filename and preview.

## Setup

1. **Clone the repository**

2. **Start PostgreSQL with Docker**  
   If you don't have PostgreSQL installed, you can start a database with:
   ```sh
   docker run --name ragdb \
     -e POSTGRES_USER=raguser \
     -e POSTGRES_PASSWORD=ragpass \
     -e POSTGRES_DB=ragdb \
     -p 5432:5432 \
     -v ragdb_data:/var/lib/postgresql/data \
     -d postgres:16
   ```
   - This will create a database named `ragdb` with user `raguser` and password `ragpass`.
   - The database will be accessible at:  
     `postgresql://raguser:ragpass@localhost:5432/ragdb`

3. **Install dependencies**
   ```sh
   pip install -r requirements.txt
   ```

4. **Set up your `.env` file**  
   Create a `.env` file in the project root with:
   ```
   POSTGRES_URL=postgresql://raguser:ragpass@localhost:5432/ragdb
   GEMINI_API_KEY=your_gemini_api_key
   ```

5. **Prepare your documents**  
   Place your `.pdf` and `.docx` files in a folder.

## Usage

### 1. Index your documents

```sh
python index_documents.py --path ./your_docs_folder
```

**Options:**
- `--split-strategy` (`fixed`, `sentences`, `paragraphs`)  
  How to split the text (default: `fixed`)
- `--chunk-size`  
  Words per chunk (default: 200, only for `fixed`)
- `--overlap`  
  Word overlap between chunks (default: 40, only for `fixed`)

### 2. Search your documents

```sh
python search_documents.py --query "your search phrase"
```

**Options:**
- `--top-k`  
  Number of results to show (default: 5)
- `--filename`  
  Only search within a specific file
- `--min-words`  
  Ignore chunks shorter than this (default: 0)
- `--preview-chars`  
  How many characters to show per result (default: 180)

## Example

```sh
python index_documents.py --path ./papers --split-strategy sentences
python search_documents.py --query "machine learning applications in healthcare"
```

## Requirements

- Python 3.8+
- PostgreSQL database
- Gemini API access

## Notes

- The first time you run the indexer, it will create the required table in your database.
- Only `.pdf` and `.docx` files are supported.
- Make sure your Gemini API key and PostgreSQL URL are correct in `.env`.

