"""Module 7 tests for OpenCLIP embeddings, threshold calibration, and pair matching."""

from collections.abc import Generator
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from ml.datasets.prepare_dataset import prepare_dataset
from ml.product_matching.clip_encoder import (
    build_product_description,
    compute_pair_features,
    cosine_similarity,
)
from ml.product_matching.pairs import build_split_pairs
from ml.product_matching.predictor import predict_product_similarity
from ml.product_matching.thresholding import calibrate_threshold_from_validation
from ml.product_matching.train import train_pair_matcher


def _draw_item(
    path: Path, *, category: str, variant: int, size: tuple[int, int] = (96, 96)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    shift_x = (variant * 9) % 24 - 12
    shift_y = (variant * 7) % 20 - 10
    if category == "smartphones":
        img = Image.new("RGB", size, (25, 50, 110))
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [w // 4 + shift_x, h // 8 + shift_y, 3 * w // 4 + shift_x, 7 * h // 8 + shift_y],
            fill=(220, 235, 250),
        )
        draw.line([(0, (variant * 13) % h), (w, h - ((variant * 11) % h))], fill=(90, 200, 255), width=2)
    else:
        img = Image.new("RGB", size, (190, 75, 45))
        draw = ImageDraw.Draw(img)
        draw.arc(
            [w // 5 + shift_x, h // 6 + shift_y, 4 * w // 5 + shift_x, 4 * h // 5 + shift_y],
            start=180,
            end=360,
            fill=(250, 240, 200),
            width=6,
        )
        draw.ellipse([w // 8 + shift_x, h // 2 + shift_y, 3 * w // 8 + shift_x, 4 * h // 5 + shift_y], fill=(25, 25, 25))
        draw.ellipse([5 * w // 8 + shift_x, h // 2 + shift_y, 7 * w // 8 + shift_x, 4 * h // 5 + shift_y], fill=(25, 25, 25))
    img.save(path, format="PNG")


@pytest.fixture()
def matching_client(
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


def test_cosine_similarity_and_pair_features() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)

    assert pytest.approx(cosine_similarity(a, a), abs=1e-6) == 1.0
    assert pytest.approx(cosine_similarity(a, b), abs=1e-6) == 0.0
    assert pytest.approx(cosine_similarity(a, -a), abs=1e-6) == -1.0
    assert cosine_similarity(a, zero) == 0.0

    feats = compute_pair_features(a, b)
    assert feats.shape == (6,)
    assert np.all(np.isfinite(feats))

    desc = build_product_description(
        product_name="WH-1000XM5",
        brand="Sony",
        colour="Black",
        category="Headphones",
    )
    assert "Sony" in desc and "Black" in desc and "WH-1000XM5" in desc


def test_validation_threshold_calibration() -> None:
    y_val = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.85, 0.72, 0.68, 0.35, 0.22, 0.15], dtype=np.float32)
    threshold, metrics = calibrate_threshold_from_validation(y_val, scores)
    assert 0.35 < threshold <= 0.68
    assert metrics["f1_score"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_predictor_honest_when_matcher_checkpoint_missing(tmp_path: Path) -> None:
    sample = tmp_path / "img.png"
    _draw_item(sample, category="smartphones", variant=0)

    out = predict_product_similarity(
        [sample],
        matcher_checkpoint_path=tmp_path / "missing_matcher.joblib",
        product_name="iPhone 15",
    )
    assert out.status == "model_not_trained"
    assert out.similarity_score is None
    assert out.is_match is None


def test_end_to_end_clip_pair_training_calibration_and_api_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    matching_client: TestClient,
) -> None:
    raw_dir = tmp_path / "raw"
    for category in ("smartphones", "headphones"):
        for unit in range(7):
            for shot in range(2):
                p = raw_dir / category / f"{category}_{unit}" / f"shot_{shot}.png"
                _draw_item(p, category=category, variant=unit * 5 + shot)

    prep = prepare_dataset(
        raw_dir=raw_dir,
        output_dir=tmp_path / "processed",
        annotations_dir=tmp_path / "annotations",
        image_size=64,
        augment_train=0,
        max_hamming_distance=0,
        seed=42,
    )
    manifest_path = Path(prep["manifest_path"])

    train_pairs = build_split_pairs(manifest_path, "train")
    val_pairs = build_split_pairs(manifest_path, "val")
    assert any(p.label == 1 for p in train_pairs)
    assert any(p.label == 0 for p in train_pairs)
    assert any(p.label == 1 for p in val_pairs)
    assert any(p.label == 0 for p in val_pairs)

    checkpoint_path = tmp_path / "models" / "clip_pair_matcher.joblib"
    summary = train_pair_matcher(
        manifest_path=manifest_path,
        checkpoint_path=checkpoint_path,
        clip_model_name="ViT-B-32",
        clip_pretrained=None,
        seed=42,
    )
    assert checkpoint_path.exists()
    assert checkpoint_path.with_name("clip_pair_matcher_metrics.json").exists()
    assert 0.1 <= summary["calibrated_prob_threshold"] <= 0.9
    assert summary["calibrated_text_threshold"] is not None
    assert "f1_score" in summary["val_metrics"]
    assert "f1_score" in summary["test_metrics"]

    settings = get_settings()
    monkeypatch.setattr(settings, "clip_matcher_checkpoint", str(checkpoint_path))

    reg = matching_client.post(
        "/api/register",
        json={
            "full_name": "Meera",
            "email": "meera@example.com",
            "password": "StrongPassword1",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    rec_img = tmp_path / "received.png"
    ref_img = tmp_path / "reference.png"
    _draw_item(rec_img, category="smartphones", variant=1)
    _draw_item(ref_img, category="smartphones", variant=2)

    # 1. With reference image (image + text mode)
    resp_with_ref = matching_client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "category": "Smartphone",
                    "productName": "Smartphone Pro",
                    "brand": "Sony",
                    "colour": "Blue",
                }
            )
        },
        files=[
            ("images", ("received.png", io.BytesIO(rec_img.read_bytes()), "image/png")),
            ("reference_image", ("reference.png", io.BytesIO(ref_img.read_bytes()), "image/png")),
        ],
    )
    assert resp_with_ref.status_code == 202
    data_ref = resp_with_ref.json()
    assert data_ref["similarity_status"] == "predicted"
    assert -1.0 <= data_ref["similarity_score"] <= 1.0
    assert -1.0 <= data_ref["text_similarity_score"] <= 1.0
    assert 0.0 <= data_ref["match_probability"] <= 1.0
    assert data_ref["calibrated_threshold"] == summary["calibrated_prob_threshold"]
    assert isinstance(data_ref["is_product_match"], bool)

    # 2. Without reference image (image-to-order text mode)
    resp_text_only = matching_client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "category": "Headphones",
                    "productName": "Wireless Headphones",
                }
            )
        },
        files=[
            ("images", ("received.png", io.BytesIO(rec_img.read_bytes()), "image/png")),
        ],
    )
    assert resp_text_only.status_code == 202
    data_txt = resp_text_only.json()
    assert data_txt["similarity_status"] == "predicted"
    assert data_txt["match_probability"] is None
    assert data_txt["calibrated_threshold"] == summary["calibrated_text_threshold"]

    report_resp = matching_client.get(
        f"/api/reports/{data_ref['report_id']}",
        headers=headers,
    )
    assert report_resp.status_code == 200
    ver_res = report_resp.json()["verification_result"]
    assert ver_res["similarity_score"] == data_ref["similarity_score"]
    assert ver_res["match_probability"] == data_ref["match_probability"]
