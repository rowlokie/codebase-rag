"""Language-specific Tree-sitter configuration for AST parsing."""

# Node types to extract for each language
LANGUAGE_QUERIES: dict[str, dict] = {
    "python": {
        "function_types": ["function_definition"],
        "class_types": ["class_definition"],
        "import_types": ["import_statement", "import_from_statement"],
        "name_field": "name",
    },
    "javascript": {
        "function_types": [
            "function_declaration",
            "arrow_function",
            "method_definition",
        ],
        "class_types": ["class_declaration"],
        "import_types": ["import_statement"],
        "name_field": "name",
    },
    "typescript": {
        "function_types": [
            "function_declaration",
            "arrow_function",
            "method_definition",
        ],
        "class_types": ["class_declaration"],
        "import_types": ["import_statement"],
        "name_field": "name",
    },
}


def get_language_config(language: str) -> dict | None:
    """Return the Tree-sitter query configuration for a language."""
    return LANGUAGE_QUERIES.get(language)
