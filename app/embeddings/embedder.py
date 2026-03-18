"""Embedding generation service with OpenAI backend."""

import logging
from typing import Optional

import numpy as np

from app.config import settings
from app.models.schemas import CodeChunk

logger = logging.getLogger(__name__)

# Singleton client
_client = None


def _get_openai_client():
    """Lazy-initialize the OpenAI client."""
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


class EmbeddingService:
    """Generate embeddings for code chunks using OpenAI."""

    def __init__(self, model: Optional[str] = None, dim: Optional[int] = None):
        self.model = model or settings.embedding_model
        self.dim = dim or settings.embedding_dim

    def embed_texts(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        """
        Embed a list of texts and return a numpy array of shape (n, dim).
        Processes in batches to avoid API limits.
        """
        all_embeddings: list[list[float]] = []
        client = _get_openai_client()

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            logger.info(
                f"Embedding batch {i // batch_size + 1} "
                f"({len(batch)} texts)..."
            )
            response = client.embeddings.create(
                model=self.model,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        embeddings = np.array(all_embeddings, dtype=np.float32)

        # L2 normalize for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

        return embeddings

    def embed_chunks(self, chunks: list[CodeChunk]) -> np.ndarray:
        """Embed a list of CodeChunk objects."""
        texts = [chunk.to_embedding_text() for chunk in chunks]
        return self.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string."""
        return self.embed_texts([query])
