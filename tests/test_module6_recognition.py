"""Module 6 tests for CNN product category training, unseen evaluation, and inference."""

from collections.abc import Generator
import io
import json
from pathlib import Path
from fastapi.testclient import TestClient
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
from ml.product_recognition.evaluate import evaluate_checkpoint
from ml.product_recognition.predictor import (
    categories_match,
    predict_product_categories,
)
from ml.product_recognition.train import train_product_classifier


def _draw_category_sample(
    path: Path, *, category: str, variant: int, size: tuple[int, int] = (96, 96)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    shift_x = (variant * 7) % 24 - 12
    shift_y = (variant * 5) % 20 - 10
    if category == "smartphones":
        img = Image.new("RGB", size, (25 + variant * 4, 45, 95))
        draw = ImageDraw.Draw(img)
        draw.rectangle(
            [w // 4 + shift_x, h // 8 + shift_y, 3 * w // 4 + shift_x, 7 * h // 8 + shift_y],
            fill=(210, 230, 250),
        )
        draw.rectangle(
            [w // 3 + shift_x, h // 5 + shift_y, 2 * w // 3 + shift_x, 4 * h // 5 + shift_y],
            fill=(20, 30, 50),
        )
        draw.line([(0, (variant * 11) % h), (w, h - ((variant * 9) % h))], fill=(120, 200, 255), width=2)
    else:
        img = Image.new("RGB", size, (185, 70 + variant * 4, 40))
        draw = ImageDraw.Draw(img)
        draw.arc(
            [w // 5 + shift_x, h // 6 + shift_y, 4 * w // 5 + shift_x, 4 * h // 5 + shift_y],
            start=180,
            end=360,
            fill=(250, 245, 210),
            width=6,
        )
        draw.ellipse([w // 8 + shift_x, h // 2 + shift_y, 3 * w // 8 + shift_x, 4 * h // 5 + shift_y], fill=(30, 30, 30))
        draw.ellipse([5 * w // 8 + shift_x, h // 2 + shift_y, 7 * w // 8 + shift_x, 4 * h // 5 + shift_y], fill=(30, 30, 30))
        draw.line([(w, (variant * 13) % h), (0, h - ((variant * 7) % h))], fill=(255, 210, 140), width=2)

    img.save(path, format="PNG")


@pytest.fixture()
def recognition_client(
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


def test_predictor_reports_model_not_trained_when_checkpoint_missing(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.png"
    _draw_category_sample(sample, category="smartphones", variant=0)

    result = predict_product_categories(
        [sample],
        checkpoint_path=tmp_path / "missing_checkpoint.pt",
        expected_category="Smartphone",
    )
    assert result.status == "model_not_trained"
    assert result.predicted_category is None
    assert result.confidence is None
    assert result.category_match is None


def test_category_matching_normalization() -> None:
    assert categories_match("smartphones", "Smartphone") is True
    assert categories_match("headphones", "Headphones") is True
    assert categories_match("chargers", "Smartphone") is False
    assert categories_match("cables", "Other") is None
    assert categories_match(None, "Smartphone") is None


def test_end_to_end_cnn_training_unseen_evaluation_and_api_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recognition_client: TestClient,
) -> None:
    raw_dir = tmp_path / "raw"
    for category in ("smartphones", "headphones"):
        for unit in range(6):
            shot_a = raw_dir / category / f"{category}_{unit}" / "angle1.png"
            shot_b = raw_dir / category / f"{category}_{unit}" / "angle2.png"
            _draw_category_sample(shot_a, category=category, variant=unit)
            _draw_category_sample(shot_b, category=category, variant=unit + 10)

    processed_dir = tmp_path / "processed"
    ann_dir = tmp_path / "annotations"
    prep_report = prepare_dataset(
        raw_dir=raw_dir,
        output_dir=processed_dir,
        annotations_dir=ann_dir,
        image_size=64,
        augment_train=1,
        max_hamming_distance=0,
        seed=42,
    )
    assert prep_report["unique_kept"] == 24

    checkpoint_path = tmp_path / "models" / "product_classifier.pt"
    train_summary = train_product_classifier(
        manifest_path=Path(prep_report["manifest_path"]),
        checkpoint_path=checkpoint_path,
        backbone="mobilenet_v3_small",
        pretrained=False,
        epochs=3,
        batch_size=8,
        learning_rate=1e-3,
        image_size=64,
        class_names=("smartphones", "headphones"),
        seed=42,
    )
    assert checkpoint_path.exists()
    assert checkpoint_path.with_name("product_classifier_metrics.json").exists()
    assert train_summary["test_metrics"]["num_samples"] > 0
    assert 0.0 <= train_summary["test_metrics"]["accuracy"] <= 1.0

    eval_metrics = evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        manifest_path=Path(prep_report["manifest_path"]),
        split="test",
    )
    assert eval_metrics["num_samples"] == train_summary["test_samples"]
    assert len(eval_metrics["confusion_matrix"]) == 2
    assert eval_metrics["ms_per_image"] is not None

    # Test API integration with the real trained checkpoint
    settings = get_settings()
    monkeypatch.setattr(settings, "product_classifier_checkpoint", str(checkpoint_path))

    reg = recognition_client.post(
        "/api/register",
        json={
            "full_name": "Kiran",
            "email": "kiran@example.com",
            "password": "Password123",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    query_img_path = tmp_path / "query_phone.png"
    _draw_category_sample(query_img_path, category="smartphones", variant=1)
    img_bytes = query_img_path.read_bytes()

    verify_resp = recognition_client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "category": "Smartphone",
                    "productName": "Test Smartphone",
                }
            )
        },
        files=[("images", ("phone.png", io.BytesIO(img_bytes), "image/png"))],
    )
    assert verify_resp.status_code == 202
    payload = verify_resp.json()
    assert payload["category_status"] == "predicted"
    assert payload["predicted_category"] in ("smartphones", "headphones")
    assert 0.0 <= payload["category_confidence"] <= 1.0
    assert isinstance(payload["category_match"], bool)
    assert payload["pipeline_status"]["product_recognition"] == "predicted"

    report_resp = recognition_client.get(
        f"/api/reports/{payload['report_id']}",
        headers=headers,
    )
    assert report_resp.status_code == 200
    ver_res = report_resp.json()["verification_result"]
    assert ver_res["predicted_category"] == payload["predicted_category"]
    assert ver_res["category_confidence"] == payload["category_confidence"]
