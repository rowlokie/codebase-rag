"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str = ""

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # LLM
    llm_model: str = "gpt-4o-mini"

    # Retrieval
    top_k: int = 20
    rerank_top_k: int = 5
    bm25_weight: float = 0.3

    # Paths
    clone_dir: Path = Path("./data/repos")
    faiss_index_dir: Path = Path("./data/indices")

    # Chunking
    max_chunk_size: int = 1500  # characters

    # Supported extensions
    supported_extensions: list[str] = [
        ".py", ".js", ".ts", ".jsx", ".tsx",
    ]

    # Directories to skip during file walk
    skip_dirs: list[str] = [
        ".git", "node_modules", "__pycache__", "venv", ".venv",
        "env", ".env", "dist", "build", ".tox", ".mypy_cache",
        ".pytest_cache", "egg-info",
    ]


settings = Settings()
