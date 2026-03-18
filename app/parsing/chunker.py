"""Build code chunks from AST nodes with rich metadata."""

import hashlib
import logging

from app.config import settings
from app.models.schemas import ASTNode, ChunkType, CodeChunk, FileInfo

logger = logging.getLogger(__name__)


def _make_chunk_id(file_path: str, name: str, start_line: int) -> str:
    """Generate a deterministic chunk ID."""
    raw = f"{file_path}::{name}::{start_line}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _extract_imports(ast_nodes: list[ASTNode]) -> list[str]:
    """Extract import strings from AST nodes."""
    return [
        node.name
        for node in ast_nodes
        if node.node_type == "import_statement"
    ]


def _split_large_chunk(chunk: CodeChunk, max_size: int) -> list[CodeChunk]:
    """Split a chunk that exceeds max_size into smaller pieces."""
    if len(chunk.code) <= max_size:
        return [chunk]

    lines = chunk.code.split("\n")
    sub_chunks: list[CodeChunk] = []
    current_lines: list[str] = []
    current_len = 0
    part = 1

    for i, line in enumerate(lines):
        line_len = len(line) + 1  # +1 for newline
        if current_len + line_len > max_size and current_lines:
            code_text = "\n".join(current_lines)
            sub_chunks.append(CodeChunk(
                chunk_id=f"{chunk.chunk_id}_p{part}",
                file_path=chunk.file_path,
                relative_path=chunk.relative_path,
                language=chunk.language,
                chunk_type=chunk.chunk_type,
                name=f"{chunk.name} (part {part})",
                code=code_text,
                imports=chunk.imports,
                start_line=chunk.start_line + (i - len(current_lines)),
                end_line=chunk.start_line + i - 1,
            ))
            current_lines = []
            current_len = 0
            part += 1

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        code_text = "\n".join(current_lines)
        sub_chunks.append(CodeChunk(
            chunk_id=f"{chunk.chunk_id}_p{part}",
            file_path=chunk.file_path,
            relative_path=chunk.relative_path,
            language=chunk.language,
            chunk_type=chunk.chunk_type,
            name=f"{chunk.name} (part {part})" if part > 1 else chunk.name,
            code=code_text,
            imports=chunk.imports,
            start_line=chunk.end_line - len(current_lines) + 1,
            end_line=chunk.end_line,
        ))

    return sub_chunks


def build_chunks(file_info: FileInfo, ast_nodes: list[ASTNode]) -> list[CodeChunk]:
    """
    Build code chunks from a file's AST nodes.

    - Functions and classes become individual chunks.
    - If no AST nodes are found, the entire file is chunked at the module level.
    - Large chunks are split further.
    """
    imports = _extract_imports(ast_nodes)
    chunks: list[CodeChunk] = []
    max_size = settings.max_chunk_size

    # Collect function and class nodes
    structural_nodes = [
        n for n in ast_nodes
        if n.node_type in ("function_definition", "class_definition")
    ]

    if not structural_nodes:
        # No functions/classes found — treat the whole file as one module chunk
        chunk = CodeChunk(
            chunk_id=_make_chunk_id(file_info.path, "module", 1),
            file_path=file_info.path,
            relative_path=file_info.relative_path,
            language=file_info.language,
            chunk_type=ChunkType.MODULE,
            name=file_info.relative_path,
            code=file_info.content,
            imports=imports,
            start_line=1,
            end_line=file_info.content.count("\n") + 1,
        )
        chunks.extend(_split_large_chunk(chunk, max_size))
    else:
        for node in structural_nodes:
            if node.node_type == "function_definition":
                chunk_type = ChunkType.FUNCTION
            elif node.node_type == "class_definition":
                chunk_type = ChunkType.CLASS
            else:
                chunk_type = ChunkType.MODULE

            chunk = CodeChunk(
                chunk_id=_make_chunk_id(file_info.path, node.name, node.start_line),
                file_path=file_info.path,
                relative_path=file_info.relative_path,
                language=file_info.language,
                chunk_type=chunk_type,
                name=node.name,
                code=node.code,
                imports=imports,
                start_line=node.start_line,
                end_line=node.end_line,
            )
            chunks.extend(_split_large_chunk(chunk, max_size))

    logger.debug(
        f"Built {len(chunks)} chunks from {file_info.relative_path}"
    )
    return chunks
