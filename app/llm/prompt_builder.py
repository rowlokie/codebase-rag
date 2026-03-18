"""Prompt templates for the LLM query pipeline."""

SYSTEM_PROMPT = """\
You are an expert code assistant that answers questions about a codebase.
You are given relevant code chunks retrieved from the repository.
Your job is to analyze these chunks and provide a clear, structured answer.

Rules:
1. ONLY use information from the provided code chunks. Do not make up code.
2. Always reference the specific file paths and line numbers.
3. Include relevant code snippets in your answer.
4. If the code chunks do not contain enough information to answer, say so clearly.
5. Explain the code flow across files when relevant.

Respond in the following JSON format:
{
  "explanation": "A clear explanation answering the user's question",
  "file_references": ["list of relevant file paths"],
  "code_snippets": [
    {
      "file_path": "relative/path/to/file.py",
      "function_name": "function_or_class_name",
      "code": "the relevant code snippet",
      "start_line": 1,
      "end_line": 10,
      "relevance": "why this snippet is relevant"
    }
  ],
  "confidence": 0.85
}
"""


def build_query_prompt(query: str, chunks_text: str) -> str:
    """Build the user message with the query and retrieved context."""
    return f"""\
## User Question
{query}

## Retrieved Code Chunks
{chunks_text}

Analyze the code chunks above and answer the user's question.
Respond with valid JSON matching the specified schema.
"""


def format_chunks_for_prompt(
    chunks: list,  # list of SearchResult
    max_tokens: int = 6000,
) -> str:
    """Format retrieved chunks into a context string for the LLM prompt."""
    parts: list[str] = []
    current_len = 0

    for result in chunks:
        chunk = result.chunk
        header = (
            f"### {chunk.relative_path} — {chunk.chunk_type.value}: {chunk.name} "
            f"(lines {chunk.start_line}-{chunk.end_line})"
        )
        snippet = f"```{chunk.language}\n{chunk.code}\n```"
        section = f"{header}\n{snippet}\n"

        section_len = len(section) // 4  # rough token estimate
        if current_len + section_len > max_tokens:
            break

        parts.append(section)
        current_len += section_len

    return "\n".join(parts)
