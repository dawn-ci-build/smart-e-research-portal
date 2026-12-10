
import pytest
from fastapi.testclient import TestClient

def test_health_check(client: TestClient):
    """Test the health check endpoint."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "reranking" in data["features"]

def test_index_page(client: TestClient):
    """Test that the index page loads."""
    response = client.get("/")
    assert response.status_code == 200
    assert "html" in response.headers["content-type"]

def test_unauthorized_access(client: TestClient):
    """Test that protected endpoints return 401 without a token."""
    protected_endpoints = [
        "/api/me",
        "/api/library",
        "/api/stats",
        "/api/analytics"
    ]
    for endpoint in protected_endpoints:
        response = client.get(endpoint)
        assert response.status_code == 401
