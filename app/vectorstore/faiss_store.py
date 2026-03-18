"""FAISS vector store for code chunk embeddings."""

import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from app.config import settings
from app.models.schemas import CodeChunk

logger = logging.getLogger(__name__)


class SearchResult:
    """A single search result from FAISS."""

    def __init__(self, chunk: CodeChunk, score: float, rank: int):
        self.chunk = chunk
        self.score = score
        self.rank = rank

    def __repr__(self) -> str:
        return (
            f"SearchResult(name={self.chunk.name!r}, "
            f"score={self.score:.4f}, rank={self.rank})"
        )


class FAISSStore:
    """Manages a FAISS index with parallel chunk metadata."""

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim or settings.embedding_dim
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self.chunks: list[CodeChunk] = []
        self._repo_names: set[str] = set()

    @property
    def size(self) -> int:
        return self.index.ntotal

    @property
    def indexed_repos(self) -> list[str]:
        return sorted(self._repo_names)

    def add(
        self,
        embeddings: np.ndarray,
        chunks: list[CodeChunk],
        repo_name: str = "",
    ) -> None:
        """Add embeddings and their corresponding chunks to the index."""
        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Mismatch: {len(embeddings)} embeddings vs {len(chunks)} chunks"
            )

        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        self.index.add(embeddings)
        self.chunks.extend(chunks)

        if repo_name:
            self._repo_names.add(repo_name)

        logger.info(
            f"Added {len(chunks)} chunks to FAISS index "
            f"(total: {self.size})"
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
    ) -> list[SearchResult]:
        """Search for the top-k most similar chunks."""
        if self.size == 0:
            return []

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)

        k = min(top_k, self.size)
        scores, indices = self.index.search(query_embedding, k)

        results: list[SearchResult] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(SearchResult(
                chunk=self.chunks[idx],
                score=float(score),
                rank=rank,
            ))

        return results

    def save(self, path: Optional[Path] = None) -> None:
        """Persist the FAISS index and metadata to disk."""
        save_dir = path or settings.faiss_index_dir
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        index_path = save_dir / "index.faiss"
        meta_path = save_dir / "chunks.pkl"

        faiss.write_index(self.index, str(index_path))
        with open(meta_path, "wb") as f:
            pickle.dump(
                {"chunks": self.chunks, "repo_names": self._repo_names},
                f,
            )

        logger.info(f"Saved FAISS index ({self.size} vectors) to {save_dir}")

    def load(self, path: Optional[Path] = None) -> bool:
        """Load a FAISS index and metadata from disk. Returns True if successful."""
        load_dir = path or settings.faiss_index_dir
        load_dir = Path(load_dir)

        index_path = load_dir / "index.faiss"
        meta_path = load_dir / "chunks.pkl"

        if not index_path.exists() or not meta_path.exists():
            logger.info("No existing FAISS index found")
            return False

        self.index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            data = pickle.load(f)

        self.chunks = data["chunks"]
        self._repo_names = data.get("repo_names", set())
        self.dim = self.index.d

        logger.info(
            f"Loaded FAISS index ({self.size} vectors) from {load_dir}"
        )
        return True

    def clear(self) -> None:
        """Clear the index and all metadata."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks = []
        self._repo_names = set()
        logger.info("Cleared FAISS index")
