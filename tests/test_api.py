"""Tests for the FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.main import app


client = TestClient(app)


class TestStatusEndpoint:
    def test_status_returns_200(self):
        response = client.get("/api/status")
        assert response.status_code == 200
        data = response.json()
        assert "total_chunks" in data
        assert "status" in data

    def test_status_has_correct_schema(self):
        response = client.get("/api/status")
        data = response.json()
        assert isinstance(data["indexed_repos"], list)
        assert isinstance(data["total_chunks"], int)
        assert isinstance(data["faiss_index_size"], int)


class TestQueryEndpoint:
    def test_query_without_index_returns_400(self):
        response = client.post(
            "/api/query",
            json={"query": "How does it work?"},
        )
        # Should fail because no repo is indexed
        assert response.status_code == 400

    def test_query_validates_input(self):
        response = client.post(
            "/api/query",
            json={},  # Missing required 'query' field
        )
        assert response.status_code == 422


class TestIngestEndpoint:
    def test_ingest_validates_input(self):
        response = client.post(
            "/api/ingest",
            json={},  # Missing required 'repo_url'
        )
        assert response.status_code == 422


class TestGraphEndpoint:
    def test_graph_returns_200(self):
        response = client.get("/api/graph")
        assert response.status_code == 200
        data = response.json()
        assert "nodes" in data
        assert "edges" in data
