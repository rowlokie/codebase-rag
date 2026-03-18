"""FastAPI route definitions for the Codebase RAG API."""

import logging
import time
from typing import Optional

from fastapi import APIRouter, HTTPException

from app.config import settings
from app.embeddings.embedder import EmbeddingService
from app.graph.dependency_graph import DependencyGraph
from app.ingestion.file_walker import walk_repository
from app.ingestion.github_loader import clone_repo, extract_repo_name
from app.llm.generator import generate_answer
from app.models.schemas import (
    GraphResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StatusResponse,
)
from app.parsing.ast_parser import parse_file
from app.parsing.chunker import build_chunks
from app.retrieval.reranker import rerank
from app.retrieval.retriever import HybridRetriever
from app.vectorstore.faiss_store import FAISSStore

logger = logging.getLogger(__name__)

router = APIRouter()

# ─── Global state (initialized on first use) ─────────────────────────────────
_faiss_store: Optional[FAISSStore] = None
_embedding_service: Optional[EmbeddingService] = None
_retriever: Optional[HybridRetriever] = None
_dep_graph: Optional[DependencyGraph] = None
_ingestion_status: dict = {"status": "idle", "message": "No ingestion started"}


def _get_store() -> FAISSStore:
    global _faiss_store
    if _faiss_store is None:
        _faiss_store = FAISSStore()
        _faiss_store.load()  # Try loading existing index
    return _faiss_store


def _get_embedder() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(
            faiss_store=_get_store(),
            embedding_service=_get_embedder(),
        )
    return _retriever


def _get_dep_graph() -> DependencyGraph:
    global _dep_graph
    if _dep_graph is None:
        _dep_graph = DependencyGraph()
    return _dep_graph


# ─── Endpoints ────────────────────────────────────────────────────────────────


@router.post("/ingest", response_model=IngestResponse)
async def ingest_repository(request: IngestRequest):
    """
    Clone a GitHub repository, parse it, generate embeddings,
    and index the chunks in FAISS.
    """
    global _ingestion_status

    _ingestion_status = {
        "status": "in_progress",
        "message": f"Ingesting {request.repo_url}...",
    }

    try:
        start_time = time.time()
        repo_name = extract_repo_name(request.repo_url)

        # Step 1: Clone
        _ingestion_status["message"] = "Cloning repository..."
        logger.info(f"Step 1/5: Cloning {request.repo_url}")
        repo_path = clone_repo(request.repo_url, request.branch)

        # Step 2: Walk files
        _ingestion_status["message"] = "Scanning files..."
        logger.info("Step 2/5: Walking repository files")
        files = walk_repository(repo_path)

        if not files:
            raise HTTPException(
                status_code=400,
                detail="No supported source files found in the repository.",
            )

        # Step 3: Parse & chunk
        _ingestion_status["message"] = f"Parsing {len(files)} files..."
        logger.info(f"Step 3/5: Parsing {len(files)} files")
        all_chunks = []
        dep_graph = _get_dep_graph()

        for file_info in files:
            ast_nodes = parse_file(
                file_info.path,
                file_info.language,
                file_info.content,
            )
            chunks = build_chunks(file_info, ast_nodes)
            all_chunks.extend(chunks)
            dep_graph.add_file(
                file_info.relative_path, ast_nodes, chunks
            )

        if not all_chunks:
            raise HTTPException(
                status_code=400,
                detail="No code chunks could be extracted.",
            )

        # Step 4: Embed
        _ingestion_status["message"] = (
            f"Generating embeddings for {len(all_chunks)} chunks..."
        )
        logger.info(f"Step 4/5: Embedding {len(all_chunks)} chunks")
        embedder = _get_embedder()
        embeddings = embedder.embed_chunks(all_chunks)

        # Step 5: Index in FAISS
        _ingestion_status["message"] = "Indexing in FAISS..."
        logger.info("Step 5/5: Indexing in FAISS")
        store = _get_store()
        store.add(embeddings, all_chunks, repo_name=repo_name)
        store.save()

        # Build BM25 index for hybrid retrieval
        retriever = _get_retriever()
        retriever.build_bm25_index()

        elapsed = time.time() - start_time
        _ingestion_status = {
            "status": "completed",
            "message": (
                f"Successfully ingested {repo_name}: "
                f"{len(files)} files, {len(all_chunks)} chunks "
                f"in {elapsed:.1f}s"
            ),
        }

        return IngestResponse(
            status="success",
            repo_name=repo_name,
            total_files=len(files),
            total_chunks=len(all_chunks),
            message=_ingestion_status["message"],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Ingestion failed")
        _ingestion_status = {
            "status": "failed",
            "message": f"Ingestion failed: {str(e)}",
        }
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
async def query_codebase(request: QueryRequest):
    """
    Answer a natural-language question about the indexed codebase.

    Pipeline: embed query → hybrid retrieve → rerank → LLM generate.
    """
    store = _get_store()
    if store.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No codebase indexed yet. Please ingest a repository first.",
        )

    try:
        # Step 1: Hybrid retrieval
        retriever = _get_retriever()
        candidates = retriever.retrieve(request.query, top_k=settings.top_k)

        if not candidates:
            return QueryResponse(
                explanation="No relevant code chunks found for your query.",
                query=request.query,
                confidence=0.0,
            )

        # Step 2: Rerank
        reranked = rerank(
            request.query,
            candidates,
            top_k=request.top_k,
        )

        # Step 3: Generate answer
        response = generate_answer(request.query, reranked)
        return response

    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status", response_model=StatusResponse)
async def get_status():
    """Get the current ingestion status and index statistics."""
    store = _get_store()
    return StatusResponse(
        indexed_repos=store.indexed_repos,
        total_chunks=store.size,
        faiss_index_size=store.size,
        status=_ingestion_status.get("status", "idle"),
    )


@router.get("/graph", response_model=GraphResponse)
async def get_dependency_graph():
    """Get the dependency graph of the indexed codebase."""
    dep_graph = _get_dep_graph()
    return dep_graph.to_graph_response()
