"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import settings

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("🚀 Codebase RAG starting up...")
    logger.info(f"   Embedding model : {settings.embedding_model}")
    logger.info(f"   LLM model       : {settings.llm_model}")
    logger.info(f"   Clone dir       : {settings.clone_dir}")
    logger.info(f"   FAISS index dir : {settings.faiss_index_dir}")

    # Ensure directories exist
    settings.clone_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)

    yield

    logger.info("👋 Codebase RAG shutting down")


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Codebase RAG",
    description=(
        "Query any GitHub repository using natural language. "
        "Powered by Tree-sitter AST parsing, FAISS vector search, "
        "hybrid retrieval, and OpenAI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(router, prefix="/api")

# Serve static frontend
import os
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
