"""AST-based source code parser using Tree-sitter."""

import logging
from typing import Optional

from app.models.schemas import ASTNode
from app.parsing.language_config import get_language_config

logger = logging.getLogger(__name__)

# Lazy-loaded parsers
_parsers: dict = {}


def _get_parser(language: str):
    """Get or create a Tree-sitter parser for the given language."""
    if language in _parsers:
        return _parsers[language]

    try:
        import tree_sitter_python
        import tree_sitter_javascript
        from tree_sitter import Language, Parser

        lang_modules = {
            "python": tree_sitter_python,
            "javascript": tree_sitter_javascript,
            "typescript": tree_sitter_javascript,  # Partial TS support via JS parser
        }

        module = lang_modules.get(language)
        if module is None:
            logger.warning(f"No Tree-sitter grammar for '{language}'")
            return None

        lang = Language(module.language())
        parser = Parser(lang)
        _parsers[language] = parser
        return parser

    except ImportError as e:
        logger.warning(f"Tree-sitter not available ({e}), using fallback parser")
        return None
    except Exception as e:
        logger.error(f"Failed to init Tree-sitter parser for '{language}': {e}")
        return None


def _extract_node_name(node, source_bytes: bytes) -> str:
    """Extract the name of a function/class node."""
    for child in node.children:
        if child.type in ("identifier", "property_identifier"):
            return source_bytes[child.start_byte:child.end_byte].decode("utf-8")
    return "<anonymous>"


def _extract_docstring(node, source_bytes: bytes, language: str) -> Optional[str]:
    """Extract docstring from a function/class if present."""
    if language == "python":
        body = None
        for child in node.children:
            if child.type == "block":
                body = child
                break
        if body and body.children:
            first_stmt = body.children[0]
            if first_stmt.type == "expression_statement":
                for c in first_stmt.children:
                    if c.type == "string":
                        raw = source_bytes[c.start_byte:c.end_byte].decode("utf-8")
                        return raw.strip("\"'").strip()
    return None


def parse_file(file_path: str, language: str, content: str) -> list[ASTNode]:
    """
    Parse a source file and extract functions, classes, and imports.

    Falls back to regex-based extraction if Tree-sitter is unavailable.
    """
    parser = _get_parser(language)
    if parser is None:
        return _fallback_parse(file_path, language, content)

    config = get_language_config(language)
    if config is None:
        return _fallback_parse(file_path, language, content)

    source_bytes = content.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    nodes: list[ASTNode] = []

    function_types = set(config["function_types"])
    class_types = set(config["class_types"])
    import_types = set(config["import_types"])

    def _walk(node):
        """Recursively walk the AST tree."""
        if node.type in function_types:
            name = _extract_node_name(node, source_bytes)
            code = source_bytes[node.start_byte:node.end_byte].decode("utf-8")
            docstring = _extract_docstring(node, source_bytes, language)
            nodes.append(ASTNode(
                name=name,
                node_type="function_definition",
                code=code,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                language=language,
                docstring=docstring,
            ))
        elif node.type in class_types:
            name = _extract_node_name(node, source_bytes)
            code = source_bytes[node.start_byte:node.end_byte].decode("utf-8")
            docstring = _extract_docstring(node, source_bytes, language)
            nodes.append(ASTNode(
                name=name,
                node_type="class_definition",
                code=code,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                language=language,
                docstring=docstring,
            ))
        elif node.type in import_types:
            code = source_bytes[node.start_byte:node.end_byte].decode("utf-8")
            nodes.append(ASTNode(
                name=code.strip(),
                node_type="import_statement",
                code=code,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                language=language,
            ))

        for child in node.children:
            _walk(child)

    _walk(root)
    logger.debug(f"Parsed {file_path}: {len(nodes)} AST nodes")
    return nodes


# ─── Fallback Regex Parser ────────────────────────────────────────────────────

import re

_PYTHON_FUNC_RE = re.compile(
    r"^((?:async\s+)?def\s+(\w+)\s*\(.*?\)\s*(?:->.*?)?:\s*\n(?:(?:[ \t]+.*\n)*))",
    re.MULTILINE,
)
_PYTHON_CLASS_RE = re.compile(
    r"^(class\s+(\w+)\s*(?:\(.*?\))?\s*:\s*\n(?:(?:[ \t]+.*\n)*))",
    re.MULTILINE,
)
_PYTHON_IMPORT_RE = re.compile(
    r"^((?:from\s+\S+\s+)?import\s+.+)$", re.MULTILINE
)

_JS_FUNC_RE = re.compile(
    r"(?:(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\([^)]*\)\s*\{)",
    re.MULTILINE,
)
_JS_CLASS_RE = re.compile(
    r"(?:(?:export\s+)?class\s+(\w+)(?:\s+extends\s+\w+)?\s*\{)",
    re.MULTILINE,
)
_JS_IMPORT_RE = re.compile(
    r"^(import\s+.+)$", re.MULTILINE
)


def _fallback_parse(file_path: str, language: str, content: str) -> list[ASTNode]:
    """Simple regex-based fallback parser."""
    nodes: list[ASTNode] = []
    lines = content.split("\n")

    if language == "python":
        for m in _PYTHON_IMPORT_RE.finditer(content):
            line_no = content[:m.start()].count("\n") + 1
            nodes.append(ASTNode(
                name=m.group(1).strip(),
                node_type="import_statement",
                code=m.group(1),
                start_line=line_no,
                end_line=line_no,
                language=language,
            ))
        for m in _PYTHON_FUNC_RE.finditer(content):
            start = content[:m.start()].count("\n") + 1
            end = start + m.group(1).count("\n")
            nodes.append(ASTNode(
                name=m.group(2),
                node_type="function_definition",
                code=m.group(1).rstrip(),
                start_line=start,
                end_line=end,
                language=language,
            ))
        for m in _PYTHON_CLASS_RE.finditer(content):
            start = content[:m.start()].count("\n") + 1
            end = start + m.group(1).count("\n")
            nodes.append(ASTNode(
                name=m.group(2),
                node_type="class_definition",
                code=m.group(1).rstrip(),
                start_line=start,
                end_line=end,
                language=language,
            ))
    elif language in ("javascript", "typescript"):
        for m in _JS_IMPORT_RE.finditer(content):
            line_no = content[:m.start()].count("\n") + 1
            nodes.append(ASTNode(
                name=m.group(1).strip(),
                node_type="import_statement",
                code=m.group(1),
                start_line=line_no,
                end_line=line_no,
                language=language,
            ))
        for m in _JS_FUNC_RE.finditer(content):
            start = content[:m.start()].count("\n") + 1
            nodes.append(ASTNode(
                name=m.group(1),
                node_type="function_definition",
                code=m.group(0),
                start_line=start,
                end_line=start,
                language=language,
            ))
        for m in _JS_CLASS_RE.finditer(content):
            start = content[:m.start()].count("\n") + 1
            nodes.append(ASTNode(
                name=m.group(1),
                node_type="class_definition",
                code=m.group(0),
                start_line=start,
                end_line=start,
                language=language,
            ))

    logger.debug(f"Fallback parsed {file_path}: {len(nodes)} nodes")
    return nodes
