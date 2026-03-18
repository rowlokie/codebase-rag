"""Pydantic models for API requests, responses, and internal data structures."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ─── Internal Data Models ─────────────────────────────────────────────────────


class ChunkType(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    MODULE = "module"
    METHOD = "method"


class FileInfo(BaseModel):
    """Represents a single source file discovered in a repository."""
    path: str
    relative_path: str
    language: str
    content: str
    size: int = 0


class ASTNode(BaseModel):
    """Represents a parsed AST element (function, class, import)."""
    name: str
    node_type: str  # function_definition, class_definition, import_statement
    code: str
    start_line: int
    end_line: int
    language: str
    docstring: Optional[str] = None


class CodeChunk(BaseModel):
    """A single chunk of code with rich metadata, ready for embedding."""
    chunk_id: str
    file_path: str
    relative_path: str
    language: str
    chunk_type: ChunkType
    name: str
    code: str
    imports: list[str] = Field(default_factory=list)
    start_line: int
    end_line: int
    summary: str = ""  # auto-generated summary for embedding

    def to_embedding_text(self) -> str:
        """Build the text that will be embedded."""
        parts = [
            f"File: {self.relative_path}",
            f"Type: {self.chunk_type.value}",
            f"Name: {self.name}",
            f"Language: {self.language}",
        ]
        if self.imports:
            parts.append(f"Imports: {', '.join(self.imports[:10])}")
        parts.append(f"Code:\n{self.code}")
        return "\n".join(parts)


# ─── API Schemas ──────────────────────────────────────────────────────────────


class IngestRequest(BaseModel):
    repo_url: str = Field(..., description="GitHub repository URL to ingest")
    branch: str = Field(default="main", description="Branch to clone")


class IngestResponse(BaseModel):
    status: str
    repo_name: str
    total_files: int
    total_chunks: int
    message: str


class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language question about the codebase")
    repo_name: Optional[str] = Field(default=None, description="Specific repo to query")
    top_k: int = Field(default=5, ge=1, le=20)


class CodeSnippet(BaseModel):
    file_path: str
    function_name: str
    code: str
    start_line: int
    end_line: int
    relevance: str = ""


class QueryResponse(BaseModel):
    explanation: str
    file_references: list[str] = Field(default_factory=list)
    code_snippets: list[CodeSnippet] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    query: str = ""


class StatusResponse(BaseModel):
    indexed_repos: list[str] = Field(default_factory=list)
    total_chunks: int = 0
    faiss_index_size: int = 0
    status: str = "ready"


class GraphRequest(BaseModel):
    repo_name: Optional[str] = None
    file_path: Optional[str] = None


class GraphNode(BaseModel):
    id: str
    label: str
    type: str  # file, function, class


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str  # imports, calls


class GraphResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
