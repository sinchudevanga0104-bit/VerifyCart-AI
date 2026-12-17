"""Module 3 backend API, database model, upload validation, and private report tests."""

from collections.abc import Generator
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401


@pytest.fixture()
def api_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[TestClient, None, None]:
    """Provide a TestClient backed by an isolated test DB and temp upload directory."""
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _register_and_headers(
    client: TestClient, *, email: str, full_name: str, password: str = "StrongPass123"
) -> dict[str, str]:
    resp = client.post(
        "/api/register",
        json={"full_name": full_name, "email": email, "password": password},
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_all_six_tables_compile_cleanly_for_postgresql_ddl() -> None:
    expected_tables = {
        "users",
        "orders",
        "product_images",
        "verification_results",
        "detected_defects",
        "reports",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))

    pg_dialect = postgresql.dialect()
    for table_name in expected_tables:
        ddl = str(CreateTable(Base.metadata.tables[table_name]).compile(dialect=pg_dialect))
        assert f"CREATE TABLE {table_name}" in ddl


def test_register_login_duplicate_and_unauthorized_rejection(
    api_client: TestClient,
) -> None:
    register_resp = api_client.post(
        "/api/register",
        json={
            "full_name": "Aarav Sharma",
            "email": "Aarav@Example.com",
            "password": "Password123!",
        },
    )
    assert register_resp.status_code == 201
    body = register_resp.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "aarav@example.com"
    assert "hashed_password" not in body["user"]

    dup_resp = api_client.post(
        "/register",
        json={
            "full_name": "Aarav Duplicate",
            "email": "aarav@example.com",
            "password": "Password123!",
        },
    )
    assert dup_resp.status_code == 409

    login_resp = api_client.post(
        "/api/login",
        json={"email": "aarav@example.com", "password": "Password123!"},
    )
    assert login_resp.status_code == 200
    assert login_resp.json()["access_token"]

    bad_login = api_client.post(
        "/login",
        json={"email": "aarav@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    assert api_client.get("/api/history").status_code == 401
    assert api_client.get("/api/reports/1").status_code == 401


def test_upload_validation_rejects_bad_mime_empty_and_oversized_files(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _register_and_headers(
        api_client, email="validator@example.com", full_name="Validator"
    )

    bad_mime = api_client.post(
        "/api/orders/extract",
        headers=headers,
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_mime.status_code == 415

    empty_file = api_client.post(
        "/api/orders/extract",
        headers=headers,
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty_file.status_code == 400

    settings = get_settings()
    monkeypatch.setattr(settings, "max_image_size_bytes", 32)
    oversized_image = api_client.post(
        "/api/verify/product",
        headers=headers,
        files=[("images", ("big.png", b"x" * 64, "image/png"))],
    )
    assert oversized_image.status_code == 413

    monkeypatch.setattr(settings, "max_video_size_bytes", 32)
    oversized_video = api_client.post(
        "/api/verify/video",
        headers=headers,
        files={"video": ("unbox.mp4", b"v" * 64, "video/mp4")},
    )
    assert oversized_video.status_code == 413


def test_order_verification_history_and_private_report_access(
    api_client: TestClient,
) -> None:
    user_a_headers = _register_and_headers(
        api_client, email="alice@example.com", full_name="Alice"
    )
    user_b_headers = _register_and_headers(
        api_client, email="bob@example.com", full_name="Bob"
    )

    img = Image.new("RGB", (600, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    draw.text((24, 24), "Product: Sony WH-1000XM5", fill=(0, 0, 0), font=font)
    draw.text((24, 72), "Brand: Sony", fill=(0, 0, 0), font=font)
    draw.text((24, 120), "Price: Rs. 24,990", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    extract_resp = api_client.post(
        "/api/orders/extract",
        headers=user_a_headers,
        files={"file": ("invoice.png", buf.read(), "image/png")},
    )
    assert extract_resp.status_code == 200
    extract_data = extract_resp.json()
    assert extract_data["ocr_status"] == "extracted"
    assert extract_data["extracted"]["brand"] == "Sony"
    order_id = extract_data["order_id"]

    order_payload = json.dumps(
        {
            "orderId": "ORD-9001",
            "category": "Headphones",
            "productName": "Sony WH-1000XM5",
            "brand": "Sony",
            "colour": "Black",
            "quantity": 1,
            "price": "₹24,990",
            "expectedAccessories": ["Headphones", "Carrying Case", "USB-C Cable"],
        }
    )
    verify_resp = api_client.post(
        "/api/verify/product",
        headers=user_a_headers,
        data={"order_id": str(order_id), "order_details": order_payload},
        files=[
            ("images", ("front.png", b"\x89PNG\r\n\x1a\nimg1", "image/png")),
            ("images", ("box.jpg", b"\xff\xd8\xff\xe0img2", "image/jpeg")),
            ("video", ("unbox.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")),
        ],
    )
    assert verify_resp.status_code == 202
    verify_data = verify_resp.json()
    assert verify_data["decision"] == "pending_inference"
    assert verify_data["similarity_score"] is None
    assert verify_data["defects"] == []
    assert len(verify_data["uploaded_media"]) == 3

    verification_id = verify_data["verification_id"]
    report_id = verify_data["report_id"]

    # Standalone Module 8-10 endpoints accept validated uploads cleanly
    dmg_resp = api_client.post(
        "/verify/damage",
        headers=user_a_headers,
        data={"verification_id": str(verification_id)},
        files=[("images", ("corner.png", b"\x89PNG\r\n\x1a\ncorner", "image/png"))],
    )
    assert dmg_resp.status_code == 202
    assert dmg_resp.json()["status"] in ("model_not_trained", "predicted")

    acc_resp = api_client.post(
        "/verify/accessories",
        headers=user_a_headers,
        data={"expected_accessories": json.dumps(["USB-C Cable"])},
        files=[("images", ("acc.png", b"\x89PNG\r\n\x1a\nacc", "image/png"))],
    )
    assert acc_resp.status_code == 202
    assert acc_resp.json()["status"] in ("model_not_trained", "predicted")

    # Owner history & private report access succeed
    history_a = api_client.get("/api/history", headers=user_a_headers)
    assert history_a.status_code == 200
    assert len(history_a.json()) == 1
    assert history_a.json()[0]["report_id"] == report_id
    assert history_a.json()[0]["product_name"] == "Sony WH-1000XM5"

    report_a = api_client.get(f"/api/reports/{report_id}", headers=user_a_headers)
    assert report_a.status_code == 200
    assert report_a.json()["masked_pii"] is True
    assert report_a.json()["order_details"]["brand"] == "Sony"

    # Another user cannot view User A's history, report, or attach media to it
    history_b = api_client.get("/api/history", headers=user_b_headers)
    assert history_b.status_code == 200
    assert history_b.json() == []

    forbidden_report = api_client.get(
        f"/api/reports/{report_id}", headers=user_b_headers
    )
    assert forbidden_report.status_code == 403

    forbidden_attach = api_client.post(
        "/api/verify/damage",
        headers=user_b_headers,
        data={"verification_id": str(verification_id)},
        files=[("images", ("intrude.png", b"\x89PNG\r\n\x1a\nx", "image/png"))],
    )
    assert forbidden_attach.status_code == 403

    missing_report = api_client.get("/api/reports/999999", headers=user_a_headers)
    assert missing_report.status_code == 404
