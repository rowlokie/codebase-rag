"""Hybrid retrieval combining FAISS vector search with BM25 keyword search."""

import logging
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.embeddings.embedder import EmbeddingService
from app.models.schemas import CodeChunk
from app.vectorstore.faiss_store import FAISSStore, SearchResult

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for BM25."""
    import re
    tokens = re.findall(r"[a-zA-Z_]\w*", text.lower())
    return tokens


class HybridRetriever:
    """
    Combines vector similarity search (FAISS) with keyword-based
    search (BM25) for better recall on code queries.
    """

    def __init__(
        self,
        faiss_store: FAISSStore,
        embedding_service: EmbeddingService,
        bm25_weight: Optional[float] = None,
    ):
        self.store = faiss_store
        self.embedder = embedding_service
        self.bm25_weight = bm25_weight or settings.bm25_weight
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_chunks: list[CodeChunk] = []

    def build_bm25_index(self) -> None:
        """Build the BM25 index from the current FAISS store's chunks."""
        if not self.store.chunks:
            logger.warning("No chunks to build BM25 index from")
            return

        self._bm25_chunks = self.store.chunks
        corpus = [_tokenize(chunk.to_embedding_text()) for chunk in self._bm25_chunks]
        self._bm25 = BM25Okapi(corpus)
        logger.info(f"Built BM25 index with {len(corpus)} documents")

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[SearchResult]:
        """
        Perform hybrid retrieval:
        1. FAISS vector search
        2. BM25 keyword search
        3. Score fusion
        """
        top_k = top_k or settings.top_k

        # ─── Vector search ─────────────────────────────────────────────
        query_embedding = self.embedder.embed_query(query)
        vector_results = self.store.search(query_embedding, top_k=top_k)

        # ─── BM25 search ──────────────────────────────────────────────
        bm25_scores: dict[str, float] = {}
        if self._bm25 is not None:
            query_tokens = _tokenize(query)
            raw_scores = self._bm25.get_scores(query_tokens)

            # Normalize BM25 scores to [0, 1]
            max_score = max(raw_scores) if len(raw_scores) > 0 else 1.0
            if max_score > 0:
                for i, score in enumerate(raw_scores):
                    chunk_id = self._bm25_chunks[i].chunk_id
                    bm25_scores[chunk_id] = score / max_score

        # ─── Score fusion ──────────────────────────────────────────────
        alpha = self.bm25_weight  # weight for BM25
        combined: dict[str, tuple[CodeChunk, float]] = {}

        # Normalize vector scores to [0, 1]
        if vector_results:
            max_vscore = max(r.score for r in vector_results)
            min_vscore = min(r.score for r in vector_results)
            score_range = max_vscore - min_vscore if max_vscore != min_vscore else 1.0

            for r in vector_results:
                norm_vscore = (r.score - min_vscore) / score_range
                bm25_s = bm25_scores.get(r.chunk.chunk_id, 0.0)
                fused = (1 - alpha) * norm_vscore + alpha * bm25_s
                combined[r.chunk.chunk_id] = (r.chunk, fused)

        # Add BM25-only results that weren't in vector results
        for chunk_id, bm25_s in bm25_scores.items():
            if chunk_id not in combined and bm25_s > 0.1:
                # Find the chunk
                for c in self._bm25_chunks:
                    if c.chunk_id == chunk_id:
                        combined[chunk_id] = (c, alpha * bm25_s)
                        break

        # Sort by fused score and return top-k
        sorted_results = sorted(
            combined.values(), key=lambda x: x[1], reverse=True
        )[:top_k]

        return [
            SearchResult(chunk=chunk, score=score, rank=rank)
            for rank, (chunk, score) in enumerate(sorted_results)
        ]
