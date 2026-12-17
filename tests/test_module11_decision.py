"""Module 11 tests for 8-feature extraction, XGBoost vs LogReg, rules, and API."""

from collections.abc import Generator
import csv
import io
import json
from pathlib import Path
import random
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from ml.decision_engine.features import (
    DECISION_CLASSES,
    DecisionFeatures,
    FEATURE_NAMES,
    compute_colour_match,
    compute_image_quality_score,
    compute_model_number_match,
)
from ml.decision_engine.predictor import predict_verification_decision
from ml.decision_engine.train import train_decision_engine


def _write_synthetic_cases_csv(csv_path: Path) -> None:
    rng = random.Random(42)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*FEATURE_NAMES, "label"])

        for _ in range(18):
            # Product matched
            writer.writerow(
                [
                    round(rng.uniform(0.75, 0.96), 3),
                    round(rng.uniform(0.28, 0.42), 3),
                    1.0,
                    1.0,
                    1.0,
                    round(rng.uniform(0.0, 0.15), 3),
                    1.0,
                    round(rng.uniform(0.65, 0.98), 3),
                    "Product matched",
                ]
            )
            # Product mismatched
            writer.writerow(
                [
                    round(rng.uniform(0.10, 0.45), 3),
                    round(rng.uniform(0.05, 0.18), 3),
                    0.0,
                    0.0,
                    0.0,
                    round(rng.uniform(0.0, 0.2), 3),
                    round(rng.uniform(0.5, 1.0), 3),
                    round(rng.uniform(0.6, 0.95), 3),
                    "Product mismatched",
                ]
            )
            # Visible damage suspected
            writer.writerow(
                [
                    round(rng.uniform(0.65, 0.9), 3),
                    round(rng.uniform(0.25, 0.38), 3),
                    1.0,
                    1.0,
                    1.0,
                    round(rng.uniform(0.72, 0.97), 3),
                    1.0,
                    round(rng.uniform(0.65, 0.95), 3),
                    "Visible damage suspected",
                ]
            )
            # Accessories require review
            writer.writerow(
                [
                    round(rng.uniform(0.72, 0.92), 3),
                    round(rng.uniform(0.26, 0.38), 3),
                    1.0,
                    1.0,
                    1.0,
                    round(rng.uniform(0.0, 0.18), 3),
                    round(rng.uniform(0.2, 0.6), 3),
                    round(rng.uniform(0.65, 0.95), 3),
                    "Accessories require review",
                ]
            )
            # Insufficient evidence
            writer.writerow(
                [
                    0.0,
                    0.0,
                    0.5,
                    0.5,
                    0.5,
                    0.0,
                    round(rng.uniform(0.0, 1.0), 3),
                    round(rng.uniform(0.02, 0.18), 3),
                    "Insufficient evidence",
                ]
            )


@pytest.fixture()
def decision_client(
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


def test_image_quality_and_token_matchers(tmp_path: Path) -> None:
    crisp = tmp_path / "crisp.png"
    img = Image.new("RGB", (240, 240), (160, 175, 195))
    draw = ImageDraw.Draw(img)
    for step in range(0, 240, 20):
        draw.rectangle([step, 0, step + 10, 240], fill=(40, 60, 90))
    img.save(crisp, format="PNG")

    dark_blur = tmp_path / "dark_blur.png"
    img.resize((64, 64)).filter(ImageFilter.GaussianBlur(8)).point(
        lambda p: int(p * 0.1)
    ).save(dark_blur, format="PNG")

    crisp_score = compute_image_quality_score([crisp])
    dark_score = compute_image_quality_score([dark_blur])
    assert crisp_score > 0.65
    assert dark_score < 0.25
    assert compute_image_quality_score([]) == 0.0

    assert compute_model_number_match("Sony WH-1000XM5", "WH-1000XM5 Wireless") == 1.0
    assert compute_model_number_match("Sony WH-1000XM5", "Apple A2968") == 0.0
    assert compute_model_number_match("Headphones", None) == 0.5

    assert compute_colour_match("Black", "Matte Black") == 1.0
    assert compute_colour_match("Black", "Silver") == 0.0
    assert compute_colour_match("Black", None) == 0.5


def test_decision_predictor_honest_when_checkpoint_missing(tmp_path: Path) -> None:
    features = DecisionFeatures(0.8, 0.3, 1.0, 1.0, 1.0, 0.0, 1.0, 0.85)
    out = predict_verification_decision(
        features,
        checkpoint_path=tmp_path / "missing_xgb.joblib",
    )
    assert out.status == "model_not_trained"
    assert out.decision == "pending_inference"
    assert out.confidence is None


def test_xgboost_vs_logreg_training_and_validation_rules(tmp_path: Path) -> None:
    csv_path = tmp_path / "verification_cases.csv"
    _write_synthetic_cases_csv(csv_path)

    xgb_ckpt = tmp_path / "models" / "decision_engine_xgb.joblib"
    summary = train_decision_engine(
        cases_csv_path=csv_path,
        xgb_checkpoint_path=xgb_ckpt,
        seed=42,
    )
    assert xgb_ckpt.exists()
    assert xgb_ckpt.with_name("decision_engine_logreg.joblib").exists()
    assert xgb_ckpt.with_name("decision_engine_comparison.json").exists()
    assert set(summary["class_names"]) == set(DECISION_CLASSES)
    assert summary["xgboost"]["test_metrics"]["macro_f1"] >= 0.8
    assert summary["logistic_regression"]["test_metrics"]["macro_f1"] >= 0.8
    assert len(summary["xgboost"]["feature_importances"]) == 8

    # 1. Clean matched sample -> Product matched
    matched_pred = predict_verification_decision(
        DecisionFeatures(0.88, 0.34, 1.0, 1.0, 1.0, 0.02, 1.0, 0.85),
        checkpoint_path=xgb_ckpt,
        upstream_models_ready=True,
    )
    assert matched_pred.status == "predicted"
    assert matched_pred.decision == "Product matched"
    assert matched_pred.confidence > 0.5

    # 2. Low image quality guard forces Insufficient evidence
    low_q_pred = predict_verification_decision(
        DecisionFeatures(0.88, 0.34, 1.0, 1.0, 1.0, 0.02, 1.0, 0.05),
        checkpoint_path=xgb_ckpt,
        upstream_models_ready=True,
    )
    assert low_q_pred.decision == "Insufficient evidence"
    assert any("low_image_quality_guard" in r for r in low_q_pred.applied_rules)

    # 3. Missing upstream vision models guard prevents false Product matched
    incomplete_pred = predict_verification_decision(
        DecisionFeatures(0.88, 0.34, 1.0, 1.0, 1.0, 0.02, 1.0, 0.85),
        checkpoint_path=xgb_ckpt,
        upstream_models_ready=False,
    )
    assert incomplete_pred.decision == "Insufficient evidence"
    assert any("incomplete_upstream_models_guard" in r for r in incomplete_pred.applied_rules)


def test_decision_engine_api_and_report_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision_client: TestClient,
) -> None:
    csv_path = tmp_path / "cases.csv"
    _write_synthetic_cases_csv(csv_path)
    xgb_ckpt = tmp_path / "models" / "decision_engine_xgb.joblib"
    train_decision_engine(cases_csv_path=csv_path, xgb_checkpoint_path=xgb_ckpt)

    settings = get_settings()
    monkeypatch.setattr(settings, "decision_engine_checkpoint", str(xgb_ckpt))

    reg = decision_client.post(
        "/api/register",
        json={
            "full_name": "Priya",
            "email": "priya@example.com",
            "password": "StrongPassword1",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    img = Image.new("RGB", (240, 240), (180, 190, 200))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 200, 200], fill=(30, 40, 70))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    resp = decision_client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "category": "Smartphone",
                    "productName": "Phone X1",
                    "colour": "Black",
                }
            )
        },
        files=[("images", ("front.png", io.BytesIO(buf.getvalue()), "image/png"))],
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["decision_status"] == "predicted"
    # Upstream vision models are untrained in this isolated client, so safety guard applies
    assert body["decision"] == "Insufficient evidence"
    assert body["pipeline_status"]["decision_engine"] == "predicted"
    assert len(body["decision_features"]) == 8
    assert body["decision_features"]["image_quality"] > 0.0

    rep_resp = decision_client.get(f"/api/reports/{body['report_id']}", headers=headers)
    assert rep_resp.status_code == 200
    ver_res = rep_resp.json()["verification_result"]
    assert ver_res["decision"] == "Insufficient evidence"
    assert ver_res["decision_status"] == "predicted"
    assert len(ver_res["decision_features"]) == 8
