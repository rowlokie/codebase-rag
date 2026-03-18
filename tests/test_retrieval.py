"""Tests for the FAISS vector store and retrieval pipeline."""

import numpy as np
import pytest
from app.models.schemas import ChunkType, CodeChunk
from app.vectorstore.faiss_store import FAISSStore


def _make_chunk(name: str, code: str = "pass") -> CodeChunk:
    return CodeChunk(
        chunk_id=f"test_{name}",
        file_path=f"/repo/{name}.py",
        relative_path=f"{name}.py",
        language="python",
        chunk_type=ChunkType.FUNCTION,
        name=name,
        code=code,
        imports=[],
        start_line=1,
        end_line=1,
    )


class TestFAISSStore:
    def test_add_and_search(self):
        store = FAISSStore(dim=4)
        chunks = [_make_chunk("foo"), _make_chunk("bar")]
        embeddings = np.random.randn(2, 4).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        store.add(embeddings, chunks, repo_name="test_repo")

        assert store.size == 2
        assert "test_repo" in store.indexed_repos

        # Search
        query = np.random.randn(1, 4).astype(np.float32)
        query = query / np.linalg.norm(query)
        results = store.search(query, top_k=2)

        assert len(results) == 2
        assert results[0].rank == 0
        assert results[0].score >= results[1].score

    def test_empty_search(self):
        store = FAISSStore(dim=4)
        query = np.random.randn(1, 4).astype(np.float32)
        results = store.search(query, top_k=5)
        assert results == []

    def test_save_and_load(self, tmp_path):
        store = FAISSStore(dim=4)
        chunks = [_make_chunk("alpha")]
        embeddings = np.random.randn(1, 4).astype(np.float32)
        store.add(embeddings, chunks, repo_name="repo1")
        store.save(tmp_path)

        # Load into new store
        store2 = FAISSStore(dim=4)
        loaded = store2.load(tmp_path)
        assert loaded is True
        assert store2.size == 1
        assert store2.chunks[0].name == "alpha"

    def test_clear(self):
        store = FAISSStore(dim=4)
        embeddings = np.random.randn(3, 4).astype(np.float32)
        chunks = [_make_chunk(f"c{i}") for i in range(3)]
        store.add(embeddings, chunks)
        store.clear()
        assert store.size == 0
        assert store.chunks == []
