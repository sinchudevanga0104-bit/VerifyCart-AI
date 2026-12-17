"""Module 13 tests for server-side PDF evidence reports, PII masking, and review updates."""

from collections.abc import Generator
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import pypdfium2 as pdfium
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from backend.models import DetectedDefect, Order, ProductImage, Report, User, VerificationResult
from backend.services.pdf_report_service import (
    generate_verification_pdf,
    mask_report_pii,
)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        chunks: list[str] = []
        for idx in range(len(pdf)):
            page = pdf[idx]
            textpage = page.get_textpage()
            chunks.append(textpage.get_text_range())
            textpage.close()
            page.close()
        return "\n".join(chunks)
    finally:
        pdf.close()


@pytest.fixture()
def pdf_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[tuple[TestClient, sessionmaker[Session], Path], None, None]:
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

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(upload_dir))
    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            yield client, TestingSessionLocal, upload_dir
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_mask_report_pii_sanitizes_addresses_emails_and_phones() -> None:
    raw = (
        "Order ORD-1300 for Sony WH-1000XM5.\n"
        "Buyer Email: buyer.private@example.com\n"
        "Phone: +91-9876543210\n"
        "Shipping Address: 221B Baker Street, Apt 4B, Bengaluru"
    )
    masked = mask_report_pii(raw)
    assert "buyer.private@example.com" not in masked
    assert "9876543210" not in masked
    assert "221B Baker Street" not in masked
    assert "[MASKED_EMAIL]" in masked
    assert "[MASKED_PHONE]" in masked
    assert "[MASKED_ADDRESS]" in masked
    assert "Sony WH-1000XM5" in masked


def test_generate_verification_pdf_embeds_defects_video_frames_and_masks_pii(
    pdf_client: tuple[TestClient, sessionmaker[Session], Path],
) -> None:
    _client, SessionLocal, upload_dir = pdf_client

    product_img_rel = "sample_item.png"
    Image.new("RGB", (96, 96), (60, 120, 180)).save(
        upload_dir / product_img_rel, format="PNG"
    )
    video_frame_path = upload_dir / "keyframe_001.png"
    Image.new("RGB", (96, 96), (180, 90, 60)).save(video_frame_path, format="PNG")

    with SessionLocal() as db:
        user = User(
            full_name="Test Owner",
            email="owner.direct@example.com",
            hashed_password="hashed-password-placeholder",
        )
        db.add(user)
        db.flush()

        order = Order(
            user_id=user.id,
            order_reference="ORD-1301",
            category="Headphones",
            product_name="Sony WH-1000XM5",
            brand="Sony",
            colour="Black",
            quantity=1,
            price="29990",
            expected_accessories=["Headphones", "USB-C Cable"],
        )
        db.add(order)
        db.flush()

        verification = VerificationResult(
            user_id=user.id,
            order_id=order.id,
            decision="visible_damage_suspected",
            similarity_score=0.912,
            category_match=True,
            accessories_status={
                "missing_accessories": ["USB-C Cable"],
                "detected_accessories": ["Headphones"],
            },
            video_summary={
                "status": "analyzed",
                "evidence_frames": [
                    {
                        "filename": "keyframe_001.png",
                        "timestamp_label": "00:15",
                        "image_path": str(video_frame_path),
                    }
                ],
                "observations": [
                    {
                        "evidence_frame": "keyframe_001.png",
                        "observation": "Visible crack near headband hinge",
                    }
                ],
            },
            pipeline_status={"damage_detection": "completed"},
            explanation="Crack localized on left hinge.",
        )
        db.add(verification)
        db.flush()

        media = ProductImage(
            user_id=user.id,
            order_id=order.id,
            verification_id=verification.id,
            media_type="image",
            file_path=product_img_rel,
            original_filename="received_headset.png",
            content_type="image/png",
            file_size=512,
        )
        db.add(media)
        db.flush()

        defect = DetectedDefect(
            verification_id=verification.id,
            product_image_id=media.id,
            defect_type="crack",
            confidence=0.87,
            bbox_json={"xyxy": [10, 12, 72, 68]},
            source_model="yolo_damage",
        )
        db.add(defect)

        report = Report(
            verification_id=verification.id,
            user_id=user.id,
            report_code="VC-TEST-1301",
            summary_text=(
                "Customer confirmed crack. Reply to customer.private@example.com "
                "or +91-9876543210. Delivery Address: 42 MG Road, Bengaluru."
            ),
            masked_pii=True,
            report_payload={
                "product_recognition": {
                    "predicted_category": "Headphones",
                    "confidence": 0.94,
                },
                "product_matching": {
                    "similarity_score": 0.912,
                    "calibrated_threshold": 0.72,
                    "is_match": True,
                },
                "damage_detection": {"status": "completed", "max_damage_confidence": 0.87},
                "decision_engine": {"status": "completed", "confidence": 0.89},
                "complaint_draft": {
                    "subject": "Damage report for ORD-1301",
                    "body": "Please replace damaged headphones.",
                },
            },
        )
        db.add(report)
        db.commit()
        db.refresh(report)

        loaded = db.get(Report, report.id)
        assert loaded is not None
        pdf_bytes = generate_verification_pdf(loaded, upload_dir=upload_dir)

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1500
    extracted = _extract_pdf_text(pdf_bytes)
    assert "VC-TEST-1301" in extracted
    assert "ORD-1301" in extracted
    assert "Sony WH-1000XM5" in extracted
    assert "Limitations:" in extracted
    assert "crack" in extracted.lower()
    assert "USB-C Cable" in extracted
    assert "00:15" in extracted
    assert "[MASKED_EMAIL]" in extracted
    assert "[MASKED_PHONE]" in extracted
    assert "[MASKED_ADDRESS]" in extracted
    assert "customer.private@example.com" not in extracted
    assert "9876543210" not in extracted
    assert "42 MG Road" not in extracted


def test_pdf_download_and_customer_review_endpoints_enforce_private_access(
    pdf_client: tuple[TestClient, sessionmaker[Session], Path],
) -> None:
    client, _SessionLocal, _upload_dir = pdf_client

    reg_owner = client.post(
        "/api/register",
        json={
            "full_name": "Riya Verma",
            "email": "riya@example.com",
            "password": "StrongPassword1",
        },
    )
    assert reg_owner.status_code == 201
    owner_headers = {"Authorization": f"Bearer {reg_owner.json()['access_token']}"}

    reg_other = client.post(
        "/api/register",
        json={
            "full_name": "Other User",
            "email": "other@example.com",
            "password": "StrongPassword1",
        },
    )
    assert reg_other.status_code == 201
    other_headers = {"Authorization": f"Bearer {reg_other.json()['access_token']}"}

    img = Image.new("RGB", (64, 64), (110, 150, 210))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    ver_resp = client.post(
        "/api/verify/product",
        headers=owner_headers,
        data={
            "order_details": json.dumps(
                {
                    "orderId": "ORD-1302",
                    "category": "Smartphone",
                    "productName": "Pixel 9 Pro",
                    "brand": "Google",
                    "colour": "Obsidian",
                    "expectedAccessories": ["Smartphone", "USB-C Cable"],
                }
            )
        },
        files=[("images", ("pixel.png", io.BytesIO(buf.getvalue()), "image/png"))],
    )
    assert ver_resp.status_code == 202
    report_id = ver_resp.json()["report_id"]

    # Unauthenticated & non-owner checks + missing report
    assert client.get(f"/api/reports/{report_id}/pdf").status_code == 401
    assert (
        client.get(f"/api/reports/{report_id}/pdf", headers=other_headers).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/reports/{report_id}/review",
            headers=other_headers,
            json={"summary_text": "Unauthorized edit"},
        ).status_code
        == 403
    )
    assert (
        client.get("/api/reports/999999/pdf", headers=owner_headers).status_code == 404
    )

    # Save customer-reviewed summary and complaint edits (with PII masking check)
    review_resp = client.patch(
        f"/api/reports/{report_id}/review",
        headers=owner_headers,
        json={
            "summary_text": (
                "Customer confirmed box seal was broken. Reach riya.private@example.com."
            ),
            "complaint_subject": "Replacement Request - ORD-1302",
            "complaint_body": "Shipping Address: 18 Park Street, Kolkata. Requesting replacement.",
        },
    )
    assert review_resp.status_code == 200
    review_body = review_resp.json()
    assert "riya.private@example.com" not in (review_body["summary_text"] or "")
    assert "[MASKED_EMAIL]" in (review_body["summary_text"] or "")
    complaint_draft = review_body["verification_result"]["complaint_draft"]
    assert complaint_draft["subject"] == "Replacement Request - ORD-1302"
    assert complaint_draft["customer_reviewed"] is True
    assert "[MASKED_ADDRESS]" in complaint_draft["body"]

    # Persisted on GET /api/reports/{id}
    detail_resp = client.get(f"/api/reports/{report_id}", headers=owner_headers)
    assert detail_resp.status_code == 200
    assert (
        "Customer confirmed box seal was broken."
        in (detail_resp.json()["summary_text"] or "")
    )

    # Download official PDF as owner
    pdf_resp = client.get(f"/api/reports/{report_id}/pdf", headers=owner_headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert "_evidence_report.pdf" in pdf_resp.headers.get("content-disposition", "")
    assert pdf_resp.content.startswith(b"%PDF-")

    extracted = _extract_pdf_text(pdf_resp.content)
    assert "Pixel 9 Pro" in extracted
    assert "Replacement Request - ORD-1302" in extracted
    assert "Customer confirmed box seal was broken." in extracted
    assert "riya.private@example.com" not in extracted
    assert "18 Park Street" not in extracted
