"""Backend health-check and CORS tests for Module 1."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_root_endpoint_returns_service_metadata() -> None:
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "VerifyCart AI"
    assert payload["health"] == "/api/health"
    assert payload["docs"] == "/docs"


def test_health_endpoints_return_runtime_and_database_status() -> None:
    for endpoint in ("/health", "/api/health"):
        response = client.get(endpoint)
        assert response.status_code == 200

        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["service"] == "VerifyCart AI"
        assert "timestamp_utc" in payload

        compute = payload["compute"]
        assert compute["compute_device"] in ("mps", "cpu")
        assert isinstance(compute["mps_available"], bool)
        assert compute["pytorch_version"]
        assert compute["sklearn_version"]

        database = payload["database"]
        assert database["status"] in ("connected", "unavailable")
        assert database["dialect"] == "postgresql"
        assert "change_me_in_local_env" not in database["detail"]


def test_cors_allows_local_frontend_origin() -> None:
    response = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:5173"},
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
