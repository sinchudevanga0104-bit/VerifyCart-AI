"""Module 15 tests for container, cloud deployment configs, and production settings."""

import json
from pathlib import Path
from pydantic import ValidationError
import pytest
import yaml

from backend.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deployment_artifacts_exist_and_parse_cleanly() -> None:
    required_files = (
        REPO_ROOT / ".dockerignore",
        REPO_ROOT / "backend" / "Dockerfile",
        REPO_ROOT / "frontend" / "Dockerfile",
        REPO_ROOT / "frontend" / "nginx.conf",
        REPO_ROOT / "frontend" / "vercel.json",
        REPO_ROOT / "frontend" / ".env.example",
        REPO_ROOT / "docker-compose.yml",
        REPO_ROOT / "render.yaml",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / "docs" / "DEPLOYMENT.md",
    )
    for file_path in required_files:
        assert file_path.exists(), f"Missing deployment artifact: {file_path}"

    vercel_cfg = json.loads((REPO_ROOT / "frontend" / "vercel.json").read_text(encoding="utf-8"))
    assert any(
        rule.get("destination") == "/index.html"
        for rule in vercel_cfg.get("rewrites", [])
    )

    compose_cfg = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert "postgres" in compose_cfg["services"]
    assert "backend" in compose_cfg["services"]
    assert "frontend" in compose_cfg["services"]
    assert "fullstack" in compose_cfg["services"]["backend"]["profiles"]

    render_cfg = yaml.safe_load((REPO_ROOT / "render.yaml").read_text(encoding="utf-8"))
    assert render_cfg["services"][0]["runtime"] == "docker"
    assert render_cfg["services"][0]["healthCheckPath"] == "/health"
    assert render_cfg["databases"][0]["databaseName"] == "verifycart_db"

    ci_cfg = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    assert "frontend-build" in ci_cfg["jobs"]
    assert "backend-tests" in ci_cfg["jobs"]


def test_production_settings_normalize_postgres_url_and_guard_secrets() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="production",
            jwt_secret_key="change_me_short_secret",
        )

    prod = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="S" * 40,
        database_url="postgres://user:pass@db.example.com:5432/verifycart_db",
        cors_origins=["https://verifycart-ai.vercel.app/"],
    )
    assert prod.database_url.startswith("postgresql+psycopg://")
    assert prod.cors_origins == ["https://verifycart-ai.vercel.app"]


def test_gitignore_protects_secrets_uploads_datasets_and_models() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_pattern in (".env", ".venv/", "uploads/", "datasets/raw/*", "models/*", "mlruns/"):
        assert required_pattern in gitignore
