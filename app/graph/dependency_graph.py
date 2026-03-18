"""Dependency graph builder from import analysis."""

import logging
import re
from collections import defaultdict
from pathlib import Path

from app.models.schemas import (
    ASTNode,
    CodeChunk,
    GraphEdge,
    GraphNode,
    GraphResponse,
)

logger = logging.getLogger(__name__)


class DependencyGraph:
    """
    Builds and queries a dependency graph from parsed code chunks.
    Tracks which files import which other files/modules.
    """

    def __init__(self):
        # file_path → set of imported module names
        self._imports: dict[str, set[str]] = defaultdict(set)
        # module_name → file_path (reverse mapping)
        self._module_to_file: dict[str, str] = {}
        # file_path → set of defined names (functions, classes)
        self._definitions: dict[str, set[str]] = defaultdict(set)
        # All file paths
        self._files: set[str] = set()

    def add_file(
        self,
        relative_path: str,
        ast_nodes: list[ASTNode],
        chunks: list[CodeChunk],
    ) -> None:
        """Register a file and its AST nodes in the dependency graph."""
        self._files.add(relative_path)

        # Map file to a module name (e.g., "app/config.py" → "app.config")
        module_name = self._path_to_module(relative_path)
        self._module_to_file[module_name] = relative_path

        # Collect definitions
        for node in ast_nodes:
            if node.node_type in ("function_definition", "class_definition"):
                self._definitions[relative_path].add(node.name)

        # Collect imports
        for node in ast_nodes:
            if node.node_type == "import_statement":
                imported = self._parse_import(node.code, node.language)
                self._imports[relative_path].update(imported)

    def _path_to_module(self, path: str) -> str:
        """Convert a file path to a Python-style module path."""
        p = path.replace("/", ".").replace("\\", ".")
        if p.endswith(".py"):
            p = p[:-3]
        elif p.endswith(".js") or p.endswith(".ts"):
            p = p[:-3]
        elif p.endswith(".jsx") or p.endswith(".tsx"):
            p = p[:-4]
        return p

    def _parse_import(self, import_code: str, language: str) -> list[str]:
        """Extract module names from an import statement."""
        modules: list[str] = []

        if language == "python":
            # "from X import Y" → X
            m = re.match(r"from\s+([\w.]+)\s+import", import_code)
            if m:
                modules.append(m.group(1))
            else:
                # "import X, Y, Z"
                m = re.match(r"import\s+(.+)", import_code)
                if m:
                    for part in m.group(1).split(","):
                        name = part.strip().split(" as ")[0].strip()
                        if name:
                            modules.append(name)
        elif language in ("javascript", "typescript"):
            # "import ... from 'X'" or "import 'X'"
            m = re.search(r"""(?:from\s+)?['"]([^'"]+)['"]""", import_code)
            if m:
                modules.append(m.group(1))

        return modules

    def get_dependencies(self, file_path: str) -> list[str]:
        """Get files that a given file depends on (imports from)."""
        imported_modules = self._imports.get(file_path, set())
        deps: list[str] = []

        for mod in imported_modules:
            # Try to resolve to a known file
            resolved = self._module_to_file.get(mod)
            if resolved:
                deps.append(resolved)
            else:
                # Try partial matching
                for known_mod, known_file in self._module_to_file.items():
                    if known_mod.endswith(mod) or mod.endswith(known_mod):
                        deps.append(known_file)
                        break

        return sorted(set(deps))

    def get_dependents(self, file_path: str) -> list[str]:
        """Get files that depend on (import from) a given file."""
        module = self._path_to_module(file_path)
        dependents: list[str] = []

        for fp, imports in self._imports.items():
            for imp in imports:
                if imp == module or module.endswith(imp) or imp.endswith(module):
                    dependents.append(fp)
                    break

        return sorted(set(dependents))

    def to_graph_response(self) -> GraphResponse:
        """Convert the dependency graph to a GraphResponse for the API."""
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        seen_nodes: set[str] = set()

        for file_path in self._files:
            if file_path not in seen_nodes:
                nodes.append(GraphNode(
                    id=file_path,
                    label=Path(file_path).name,
                    type="file",
                ))
                seen_nodes.add(file_path)

            # Add definition nodes
            for name in self._definitions.get(file_path, []):
                node_id = f"{file_path}::{name}"
                if node_id not in seen_nodes:
                    nodes.append(GraphNode(
                        id=node_id,
                        label=name,
                        type="function",
                    ))
                    seen_nodes.add(node_id)
                    edges.append(GraphEdge(
                        source=file_path,
                        target=node_id,
                        relation="defines",
                    ))

            # Add import edges
            for dep in self.get_dependencies(file_path):
                edges.append(GraphEdge(
                    source=file_path,
                    target=dep,
                    relation="imports",
                ))

        return GraphResponse(nodes=nodes, edges=edges)
