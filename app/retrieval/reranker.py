"""Cross-encoder reranker for improving retrieval precision."""

import logging
from typing import Optional

from app.models.schemas import CodeChunk
from app.vectorstore.faiss_store import SearchResult

logger = logging.getLogger(__name__)

# Lazy-loaded cross-encoder model
_reranker = None


def _get_reranker():
    """Lazy-load the cross-encoder model."""
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Loaded cross-encoder reranker model")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed; reranking disabled"
            )
    return _reranker


def rerank(
    query: str,
    candidates: list[SearchResult],
    top_k: Optional[int] = None,
) -> list[SearchResult]:
    """
    Rerank candidate search results using a cross-encoder model.

    Falls back to returning candidates as-is if the model is unavailable.
    """
    if not candidates:
        return []

    top_k = top_k or 5

    model = _get_reranker()
    if model is None:
        logger.info("Reranker unavailable, returning candidates as-is")
        return candidates[:top_k]

    # Prepare pairs for the cross-encoder
    pairs = [
        (query, result.chunk.to_embedding_text())
        for result in candidates
    ]

    try:
        scores = model.predict(pairs)
    except Exception as e:
        logger.error(f"Reranking failed: {e}")
        return candidates[:top_k]

    # Attach reranker scores and sort
    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    reranked = [
        SearchResult(
            chunk=result.chunk,
            score=float(rerank_score),
            rank=rank,
        )
        for rank, (result, rerank_score) in enumerate(scored[:top_k])
    ]

    logger.debug(
        f"Reranked {len(candidates)} candidates → top {len(reranked)}"
    )
    return reranked
