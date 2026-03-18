"""Tests for the AST parser module."""

import pytest
from app.parsing.ast_parser import parse_file


SAMPLE_PYTHON = '''
import os
from pathlib import Path

def greet(name: str) -> str:
    """Say hello."""
    return f"Hello, {name}!"

class Calculator:
    """A simple calculator."""
    
    def add(self, a: int, b: int) -> int:
        return a + b
    
    def subtract(self, a: int, b: int) -> int:
        return a - b
'''

SAMPLE_JAVASCRIPT = '''
import React from 'react';
import { useState } from 'react';

function App() {
    return <div>Hello</div>;
}

class UserService {
    constructor() {
        this.users = [];
    }
    
    getUser(id) {
        return this.users.find(u => u.id === id);
    }
}

export default App;
'''


class TestPythonParsing:
    def test_extracts_functions(self):
        nodes = parse_file("test.py", "python", SAMPLE_PYTHON)
        func_nodes = [n for n in nodes if n.node_type == "function_definition"]
        func_names = {n.name for n in func_nodes}
        assert "greet" in func_names

    def test_extracts_classes(self):
        nodes = parse_file("test.py", "python", SAMPLE_PYTHON)
        class_nodes = [n for n in nodes if n.node_type == "class_definition"]
        class_names = {n.name for n in class_nodes}
        assert "Calculator" in class_names

    def test_extracts_imports(self):
        nodes = parse_file("test.py", "python", SAMPLE_PYTHON)
        import_nodes = [n for n in nodes if n.node_type == "import_statement"]
        assert len(import_nodes) >= 2

    def test_line_numbers_are_positive(self):
        nodes = parse_file("test.py", "python", SAMPLE_PYTHON)
        for node in nodes:
            assert node.start_line > 0
            assert node.end_line >= node.start_line


class TestJavaScriptParsing:
    def test_extracts_functions(self):
        nodes = parse_file("test.js", "javascript", SAMPLE_JAVASCRIPT)
        func_nodes = [n for n in nodes if n.node_type == "function_definition"]
        func_names = {n.name for n in func_nodes}
        assert "App" in func_names

    def test_extracts_classes(self):
        nodes = parse_file("test.js", "javascript", SAMPLE_JAVASCRIPT)
        class_nodes = [n for n in nodes if n.node_type == "class_definition"]
        class_names = {n.name for n in class_nodes}
        assert "UserService" in class_names

    def test_extracts_imports(self):
        nodes = parse_file("test.js", "javascript", SAMPLE_JAVASCRIPT)
        import_nodes = [n for n in nodes if n.node_type == "import_statement"]
        assert len(import_nodes) >= 1


class TestEdgeCases:
    def test_empty_file(self):
        nodes = parse_file("empty.py", "python", "")
        assert nodes == []

    def test_unsupported_language(self):
        nodes = parse_file("test.rs", "rust", "fn main() {}")
        # Should return something (fallback or empty)
        assert isinstance(nodes, list)
