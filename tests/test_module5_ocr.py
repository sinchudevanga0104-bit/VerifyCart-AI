"""Module 5 tests for PaddleOCR extraction, invoice parsing, and order API."""

from collections.abc import Generator
import io
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from ml.ocr.invoice_parser import parse_order_lines
from ml.ocr.ocr_engine import extract_order_from_file


def _render_invoice_image(lines: list[str]) -> Image.Image:
    height = max(240, 60 + len(lines) * 48)
    img = Image.new("RGB", (760, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    for idx, line in enumerate(lines):
        draw.text((30, 30 + idx * 44), line, fill=(10, 10, 10), font=font)
    return img


@pytest.fixture()
def ocr_client(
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
    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_parse_order_lines_labeled_and_unlabeled_formats() -> None:
    labeled = parse_order_lines(
        [
            "Order ID: ORD-778899",
            "Product: Headphones",
            "Brand: Sony",
            "Colour: Black",
            "Quantity: 1",
            "Price: ₹4,999",
        ]
    )
    assert labeled.order_id == "ORD-778899"
    assert labeled.product == "Headphones"
    assert labeled.category == "Headphones"
    assert labeled.brand == "Sony"
    assert labeled.colour == "Black"
    assert labeled.quantity == 1
    assert labeled.price == "₹4,999"

    unstructured = parse_order_lines(
        [
            "Order Confirmation",
            "Order #AMZ-402-99182",
            "Apple iPhone 15 (Blue) - Qty: 2",
            "Includes: USB-C Cable, SIM Ejector Pin",
            "Total Paid: $1,598.00",
        ]
    )
    assert unstructured.order_id == "AMZ-402-99182"
    assert unstructured.brand == "Apple"
    assert unstructured.colour == "Blue"
    assert unstructured.category == "Smartphone"
    assert unstructured.quantity == 2
    assert unstructured.price == "$1,598.00"
    assert unstructured.expected_accessories == ["USB-C Cable", "SIM Ejector Pin"]

    empty = parse_order_lines([])
    assert empty.product is None
    assert empty.quantity is None
    assert empty.price is None


def test_real_paddleocr_extracts_invoice_image_and_pdf(tmp_path: Path) -> None:
    sample_lines = [
        "Order ID: ORD-55201",
        "Product: Sony Wireless Headphones",
        "Brand: Sony",
        "Colour: Black",
        "Quantity: 1",
        "Price: Rs. 4,999",
    ]
    img = _render_invoice_image(sample_lines)

    png_path = tmp_path / "invoice.png"
    img.save(png_path, format="PNG")
    png_output = extract_order_from_file(png_path)
    assert png_output.raw.mean_confidence > 0.7
    assert png_output.parsed.brand == "Sony"
    assert png_output.parsed.colour == "Black"
    assert png_output.parsed.category == "Headphones"
    assert png_output.parsed.quantity == 1
    assert png_output.parsed.price is not None and "4,999" in png_output.parsed.price

    pdf_path = tmp_path / "invoice.pdf"
    img.save(pdf_path, format="PDF", resolution=150.0)
    pdf_output = extract_order_from_file(pdf_path)
    assert pdf_output.raw.mean_confidence > 0.7
    assert pdf_output.parsed.brand == "Sony"
    assert pdf_output.parsed.category == "Headphones"


def test_orders_extract_and_patch_endpoints(ocr_client: TestClient) -> None:
    reg_a = ocr_client.post(
        "/api/register",
        json={
            "full_name": "Neha",
            "email": "neha@example.com",
            "password": "StrongPassword1",
        },
    )
    assert reg_a.status_code == 201
    headers_a = {"Authorization": f"Bearer {reg_a.json()['access_token']}"}

    reg_b = ocr_client.post(
        "/api/register",
        json={
            "full_name": "Rohan",
            "email": "rohan@example.com",
            "password": "StrongPassword1",
        },
    )
    headers_b = {"Authorization": f"Bearer {reg_b.json()['access_token']}"}

    # 1. Valid invoice PNG extracts structured JSON
    img = _render_invoice_image(
        [
            "Order ID: INV-90812",
            "Product: Anker USB-C Charger 65W",
            "Brand: Anker",
            "Colour: White",
            "Quantity: 2",
            "Price: Rs. 2,499",
        ]
    )
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    extract_resp = ocr_client.post(
        "/api/orders/extract",
        headers=headers_a,
        files={"file": ("anker.png", png_buf.getvalue(), "image/png")},
    )
    assert extract_resp.status_code == 200
    body = extract_resp.json()
    assert body["ocr_status"] == "extracted"
    assert body["ocr_confidence"] > 0.7
    assert body["extracted"]["brand"] == "Anker"
    assert body["extracted"]["colour"] == "White"
    assert body["extracted"]["category"] == "Charger"
    assert body["extracted"]["quantity"] == 2

    order_id = body["order_id"]

    # 2. User corrects details and adds expected accessories manually
    patch_resp = ocr_client.patch(
        f"/api/orders/{order_id}",
        headers=headers_a,
        json={
            "orderId": "INV-90812",
            "category": "Charger",
            "productName": "Anker Nano II 65W GaN Charger",
            "brand": "Anker",
            "colour": "White",
            "quantity": 2,
            "price": "₹2,499",
            "expectedAccessories": ["65W Adapter", "USB-C Cable"],
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["extracted"]["expected_accessories"] == [
        "65W Adapter",
        "USB-C Cable",
    ]

    # Another user cannot modify Neha's order
    forbidden = ocr_client.patch(
        f"/api/orders/{order_id}",
        headers=headers_b,
        json={"category": "Charger", "quantity": 1},
    )
    assert forbidden.status_code == 403

    # 3. Blank image returns honest no_text_detected status
    blank = Image.new("RGB", (300, 120), (255, 255, 255))
    blank_buf = io.BytesIO()
    blank.save(blank_buf, format="PNG")
    blank_resp = ocr_client.post(
        "/api/orders/extract",
        headers=headers_a,
        files={"file": ("blank.png", blank_buf.getvalue(), "image/png")},
    )
    assert blank_resp.status_code == 200
    assert blank_resp.json()["ocr_status"] == "no_text_detected"
    assert blank_resp.json()["extracted"] is None

    # 4. Corrupt image bytes return 422 cleanly
    corrupt_resp = ocr_client.post(
        "/api/orders/extract",
        headers=headers_a,
        files={"file": ("broken.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")},
    )
    assert corrupt_resp.status_code == 422
