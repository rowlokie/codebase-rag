"""Tests for the code chunker module."""

import pytest
from app.models.schemas import ASTNode, ChunkType, FileInfo
from app.parsing.chunker import build_chunks


@pytest.fixture
def sample_file_info():
    return FileInfo(
        path="/repo/app/utils.py",
        relative_path="app/utils.py",
        language="python",
        content=(
            "import os\n"
            "from pathlib import Path\n\n"
            "def helper():\n"
            "    return 42\n\n"
            "class Config:\n"
            "    x = 1\n"
        ),
        size=100,
    )


@pytest.fixture
def sample_ast_nodes():
    return [
        ASTNode(
            name="import os",
            node_type="import_statement",
            code="import os",
            start_line=1, end_line=1,
            language="python",
        ),
        ASTNode(
            name="from pathlib import Path",
            node_type="import_statement",
            code="from pathlib import Path",
            start_line=2, end_line=2,
            language="python",
        ),
        ASTNode(
            name="helper",
            node_type="function_definition",
            code="def helper():\n    return 42",
            start_line=4, end_line=5,
            language="python",
        ),
        ASTNode(
            name="Config",
            node_type="class_definition",
            code="class Config:\n    x = 1",
            start_line=7, end_line=8,
            language="python",
        ),
    ]


class TestBuildChunks:
    def test_creates_chunks_for_functions_and_classes(
        self, sample_file_info, sample_ast_nodes
    ):
        chunks = build_chunks(sample_file_info, sample_ast_nodes)
        # Should have function + class chunks
        assert len(chunks) >= 2
        types = {c.chunk_type for c in chunks}
        assert ChunkType.FUNCTION in types
        assert ChunkType.CLASS in types

    def test_chunks_have_imports(self, sample_file_info, sample_ast_nodes):
        chunks = build_chunks(sample_file_info, sample_ast_nodes)
        for chunk in chunks:
            assert len(chunk.imports) == 2

    def test_chunks_have_metadata(self, sample_file_info, sample_ast_nodes):
        chunks = build_chunks(sample_file_info, sample_ast_nodes)
        for chunk in chunks:
            assert chunk.file_path == "/repo/app/utils.py"
            assert chunk.relative_path == "app/utils.py"
            assert chunk.language == "python"
            assert chunk.chunk_id  # non-empty

    def test_module_fallback_for_no_functions(self, sample_file_info):
        # No AST nodes → module-level chunk
        chunks = build_chunks(sample_file_info, [])
        assert len(chunks) >= 1
        assert chunks[0].chunk_type == ChunkType.MODULE

    def test_embedding_text_contains_metadata(
        self, sample_file_info, sample_ast_nodes
    ):
        chunks = build_chunks(sample_file_info, sample_ast_nodes)
        text = chunks[0].to_embedding_text()
        assert "app/utils.py" in text
        assert "python" in text

    def test_large_chunk_splitting(self, sample_file_info):
        """Large code should be split into multiple chunks."""
        big_code = "x = 1\n" * 500
        big_node = ASTNode(
            name="big_function",
            node_type="function_definition",
            code=f"def big_function():\n{big_code}",
            start_line=1, end_line=501,
            language="python",
        )
        chunks = build_chunks(sample_file_info, [big_node])
        assert len(chunks) > 1  # Should be split
