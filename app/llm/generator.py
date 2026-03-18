"""LLM answer generation using OpenAI."""

import json
import logging
from typing import Optional

from app.config import settings
from app.llm.prompt_builder import (
    SYSTEM_PROMPT,
    build_query_prompt,
    format_chunks_for_prompt,
)
from app.models.schemas import CodeSnippet, QueryResponse
from app.vectorstore.faiss_store import SearchResult

logger = logging.getLogger(__name__)

_client = None


def _get_client():
    """Lazy-initialize the OpenAI client."""
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def generate_answer(
    query: str,
    results: list[SearchResult],
    model: Optional[str] = None,
) -> QueryResponse:
    """
    Generate a structured answer from retrieved code chunks via LLM.

    Pipeline: format chunks → build prompt → call LLM → parse JSON response.
    """
    model = model or settings.llm_model
    client = _get_client()

    # Format retrieved chunks for the prompt
    chunks_text = format_chunks_for_prompt(results)

    if not chunks_text.strip():
        return QueryResponse(
            explanation="No relevant code chunks were found for your query.",
            query=query,
            confidence=0.0,
        )

    user_message = build_query_prompt(query, chunks_text)

    logger.info(f"Generating answer for query: {query[:80]}...")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=2000,
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        data = json.loads(content)

        # Parse code snippets
        snippets = []
        for s in data.get("code_snippets", []):
            snippets.append(CodeSnippet(
                file_path=s.get("file_path", ""),
                function_name=s.get("function_name", ""),
                code=s.get("code", ""),
                start_line=s.get("start_line", 0),
                end_line=s.get("end_line", 0),
                relevance=s.get("relevance", ""),
            ))

        return QueryResponse(
            explanation=data.get("explanation", ""),
            file_references=data.get("file_references", []),
            code_snippets=snippets,
            confidence=float(data.get("confidence", 0.0)),
            query=query,
        )

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON response: {e}")
        # Return raw text as explanation
        return QueryResponse(
            explanation=content if content else "Failed to generate answer.",
            query=query,
            confidence=0.0,
        )
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        return QueryResponse(
            explanation=f"Error generating answer: {str(e)}",
            query=query,
            confidence=0.0,
        )
