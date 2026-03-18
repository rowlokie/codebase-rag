# 🔍 Codebase RAG — AI Code Intelligence

Query any GitHub repository using natural language. Powered by **Tree-sitter** AST parsing, **FAISS** vector search, **hybrid retrieval**, and **OpenAI**.

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green) ![FAISS](https://img.shields.io/badge/FAISS-1.8-orange)

## Architecture

```
User Query → Embed → FAISS + BM25 → Rerank → LLM → Structured Answer
                                                      ├── Explanation
                                                      ├── File references
                                                      └── Code snippets
```

## Quick Start

### 1. Install dependencies

```bash
cd "Codebase RAG"
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000** for the UI, or **http://localhost:8000/docs** for the interactive API docs.

## API Endpoints

| Endpoint       | Method | Description                                    |
|----------------|--------|------------------------------------------------|
| `/api/ingest`  | POST   | Clone a repo, parse, embed, and index          |
| `/api/query`   | POST   | Ask a natural-language question                |
| `/api/status`  | GET    | Index stats & ingestion status                 |
| `/api/graph`   | GET    | File/function dependency graph                 |

### Example: Ingest a repository

```bash
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/pallets/flask"}'
```

### Example: Query the codebase

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Flask handle routing?", "top_k": 5}'
```

### Sample response

```json
{
  "explanation": "Flask handles routing through the `@app.route()` decorator...",
  "file_references": ["src/flask/app.py", "src/flask/scaffold.py"],
  "code_snippets": [
    {
      "file_path": "src/flask/app.py",
      "function_name": "route",
      "code": "def route(self, rule, **options): ...",
      "start_line": 421,
      "end_line": 445,
      "relevance": "This is the main routing decorator"
    }
  ],
  "confidence": 0.92
}
```

## Project Structure

```
Codebase RAG/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py             # Settings & env vars
│   ├── models/schemas.py     # Pydantic data models
│   ├── ingestion/            # GitHub cloning & file walking
│   ├── parsing/              # Tree-sitter AST parsing & chunking
│   ├── embeddings/           # OpenAI embedding generation
│   ├── vectorstore/          # FAISS index management
│   ├── retrieval/            # Hybrid retrieval & reranking
│   ├── llm/                  # Prompt templates & LLM generation
│   ├── graph/                # Dependency graph builder
│   └── api/routes.py         # FastAPI endpoint definitions
├── tests/                    # Unit & integration tests
├── static/index.html         # Web UI
├── requirements.txt
└── .env.example
```

## How It Works

1. **Ingest** — Clone a GitHub repo and walk all supported files (`.py`, `.js`, `.ts`)
2. **Parse** — Extract functions, classes, and imports using Tree-sitter AST
3. **Chunk** — Build metadata-rich code chunks with file paths, imports, and line numbers
4. **Embed** — Generate vector embeddings via OpenAI `text-embedding-3-small`
5. **Index** — Store in FAISS for fast nearest-neighbor search
6. **Retrieve** — Hybrid search combining FAISS vector similarity + BM25 keywords
7. **Rerank** — Cross-encoder reranking for precision (`ms-marco-MiniLM`)
8. **Generate** — LLM produces a structured answer with code snippets and file references

## Running Tests

```bash
pytest tests/ -v
```

## Configuration

All settings are in `.env` (see `.env.example`):

| Variable          | Default                    | Description              |
|-------------------|----------------------------|--------------------------|
| `OPENAI_API_KEY`  | —                          | Required for embeddings & LLM |
| `EMBEDDING_MODEL` | `text-embedding-3-small`   | OpenAI embedding model   |
| `LLM_MODEL`       | `gpt-4o-mini`              | OpenAI chat model        |
| `TOP_K`           | `20`                       | Retrieval candidates     |
| `RERANK_TOP_K`    | `5`                        | Final results after reranking |
| `BM25_WEIGHT`     | `0.3`                      | Weight of BM25 in hybrid fusion |

## License

MIT
