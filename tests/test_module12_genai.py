"""Module 12 tests for grounded Gemini explanations, complaint drafting, and chatbot."""

from collections.abc import Generator
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from backend.services import genai_service
from backend.services.genai_service import mask_pii_text


@pytest.fixture()
def ai_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[TestClient, None, None]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "gemini_api_key", "")
    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _create_user_and_verification(
    client: TestClient, *, email: str, name: str
) -> tuple[dict[str, str], int, int]:
    reg = client.post(
        "/api/register",
        json={"full_name": name, "email": email, "password": "StrongPassword1"},
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    img = Image.new("RGB", (64, 64), (100, 140, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    ver_resp = client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "orderId": "ORD-1201",
                    "category": "Headphones",
                    "productName": "Sony WH-1000XM5",
                    "brand": "Sony",
                    "colour": "Black",
                    "expectedAccessories": ["Headphones", "USB-C Cable"],
                }
            )
        },
        files=[("images", ("item.png", io.BytesIO(buf.getvalue()), "image/png"))],
    )
    assert ver_resp.status_code == 202
    data = ver_resp.json()
    return headers, data["verification_id"], data["report_id"]


def test_pii_masking_sanitizes_emails_and_phones() -> None:
    raw = "Reach alice.smith@example.com or +91 98765-43210 for delivery."
    masked = mask_pii_text(raw)
    assert "alice.smith@example.com" not in masked
    assert "98765-43210" not in masked
    assert "[MASKED_EMAIL]" in masked
    assert "[MASKED_PHONE]" in masked


def test_grounded_fallback_explain_complaint_chat_and_ownership(
    ai_client: TestClient,
) -> None:
    headers_a, ver_id, report_id = _create_user_and_verification(
        ai_client, email="ananya@example.com", name="Ananya"
    )
    headers_b, _other_ver, _other_rep = _create_user_and_verification(
        ai_client, email="kabir@example.com", name="Kabir"
    )

    exp_resp = ai_client.post(
        "/api/ai/explain",
        headers=headers_a,
        json={"verification_id": ver_id, "language": "English", "save_to_report": True},
    )
    assert exp_resp.status_code == 200
    assert exp_resp.json()["source"] == "deterministic_fallback"
    assert "Sony WH-1000XM5" in exp_resp.json()["explanation"]

    comp_resp = ai_client.post(
        "/api/ai/complaint",
        headers=headers_a,
        json={"verification_id": ver_id, "language": "English", "tone": "formal"},
    )
    assert comp_resp.status_code == 200
    comp_data = comp_resp.json()
    assert comp_data["source"] == "deterministic_fallback"
    assert "ORD-1201" in comp_data["subject"]
    assert "[MASKED_ADDRESS]" in comp_data["body"]

    chat_resp = ai_client.post(
        "/api/ai/chat",
        headers=headers_a,
        json={
            "verification_id": ver_id,
            "question": "Are any accessories missing?",
            "language": "English",
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["source"] == "deterministic_fallback"
    assert "accessory" in chat_resp.json()["answer"].lower()

    # Persisted complaint draft appears on private report
    rep = ai_client.get(f"/api/reports/{report_id}", headers=headers_a)
    assert rep.status_code == 200
    assert rep.json()["verification_result"]["complaint_draft"]["subject"] == comp_data["subject"]

    # Another user cannot invoke AI routes on Ananya's verification
    assert (
        ai_client.post(
            "/api/ai/explain",
            headers=headers_b,
            json={"verification_id": ver_id},
        ).status_code
        == 403
    )
    assert (
        ai_client.post(
            "/api/ai/complaint",
            headers=headers_b,
            json={"verification_id": ver_id},
        ).status_code
        == 403
    )
    assert (
        ai_client.post(
            "/api/ai/chat",
            headers=headers_b,
            json={"verification_id": ver_id, "question": "Status?"},
        ).status_code
        == 403
    )


def test_gemini_sdk_path_multilingual_and_complaint_parsing(
    monkeypatch: pytest.MonkeyPatch,
    ai_client: TestClient,
) -> None:
    headers_a, ver_id, report_id = _create_user_and_verification(
        ai_client, email="dev@example.com", name="Dev"
    )

    def _fake_call_gemini(prompt: str) -> str:
        if "Draft a " in prompt:
            return "Subject: Return Request for Order ORD-1201\n\nPlease inspect the missing accessory."
        return "प्राप्त उत्पाद का सारांश: मॉडल की पुष्टि प्रतीक्षारत है।"

    monkeypatch.setattr(genai_service, "_call_gemini", _fake_call_gemini)

    exp_resp = ai_client.post(
        "/api/ai/explain",
        headers=headers_a,
        json={"verification_id": ver_id, "language": "Hindi"},
    )
    assert exp_resp.status_code == 200
    assert exp_resp.json()["source"] == "gemini"
    assert exp_resp.json()["language"] == "Hindi"

    comp_resp = ai_client.post(
        "/api/ai/complaint",
        headers=headers_a,
        json={"verification_id": ver_id, "language": "English"},
    )
    assert comp_resp.status_code == 200
    assert comp_resp.json()["source"] == "gemini"
    assert comp_resp.json()["subject"] == "Return Request for Order ORD-1201"
    assert "missing accessory" in comp_resp.json()["body"]

    rep = ai_client.get(f"/api/reports/{report_id}", headers=headers_a)
    assert rep.status_code == 200
    assert rep.json()["summary_text"] == exp_resp.json()["explanation"]
