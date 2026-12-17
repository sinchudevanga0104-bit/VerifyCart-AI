"""Module 8 tests for CNN baseline, YOLO damage localization, and defect API."""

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
from ml.damage_detection.cnn_baseline import train_damage_cnn_baseline
from ml.damage_detection.compare import compare_damage_models
from ml.damage_detection.predictor import detect_visible_damage
from ml.damage_detection.yolo_detector import (
    annotate_damage_boxes,
    train_yolo_damage_detector,
)
from ml.datasets.prepare_dataset import prepare_dataset


def _draw_condition_image(
    path: Path, *, damaged: bool, variant: int, size: tuple[int, int] = (96, 96)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    shift = (variant * 7) % 18 - 9
    img = Image.new("RGB", size, (45, 75, 130) if not damaged else (120, 60, 60))
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [w // 5 + shift, h // 5 + shift, 4 * w // 5 + shift, 4 * h // 5 + shift],
        fill=(220, 225, 235),
    )
    if damaged:
        # Jagged crack + dent box region
        draw.line(
            [(w // 3, h // 3), (w // 2, h // 2), (2 * w // 3, 2 * h // 3)],
            fill=(235, 35, 45),
            width=4,
        )
        draw.ellipse([w // 4, h // 4, w // 2, h // 2], outline=(245, 158, 11), width=3)
    img.save(path, format="PNG")


@pytest.fixture()
def damage_client(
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


def test_damage_predictor_honest_when_no_models_trained(tmp_path: Path) -> None:
    sample = tmp_path / "sample.png"
    _draw_condition_image(sample, damaged=True, variant=0)

    out = detect_visible_damage(
        [sample],
        yolo_checkpoint_path=tmp_path / "missing_yolo.pt",
        cnn_checkpoint_path=tmp_path / "missing_cnn.pt",
    )
    assert out.status == "model_not_trained"
    assert out.defects == []
    assert out.max_damage_confidence is None


def test_cnn_baseline_yolo_comparison_annotation_and_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage_client: TestClient,
) -> None:
    raw_dir = tmp_path / "raw"
    for idx in range(5):
        normal_p = raw_dir / "smartphones" / f"norm_{idx}" / "shot1.png"
        _draw_condition_image(normal_p, damaged=False, variant=idx)

        dmg_p = raw_dir / "damaged_products" / f"dmg_{idx}" / "shot1.png"
        _draw_condition_image(dmg_p, damaged=True, variant=idx + 10)
        # Global class 5 = crack, 7 = dent
        dmg_p.with_suffix(".txt").write_text(
            "5 0.50 0.50 0.40 0.40\n7 0.35 0.35 0.25 0.25\n",
            encoding="utf-8",
        )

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

    # 1. Train CNN Baseline
    cnn_ckpt = tmp_path / "models" / "damage_cnn_baseline.pt"
    cnn_summary = train_damage_cnn_baseline(
        manifest_path=manifest_path,
        checkpoint_path=cnn_ckpt,
        backbone="mobilenet_v3_small",
        pretrained=False,
        epochs=2,
        batch_size=4,
        image_size=64,
        seed=42,
    )
    assert cnn_ckpt.exists()
    cnn_metrics_path = cnn_ckpt.with_name("damage_cnn_baseline_metrics.json")
    assert cnn_metrics_path.exists()
    assert cnn_summary["supports_localization"] is False

    # 2. Train YOLO Damage Localizer offline with yolo11n.yaml
    yolo_ckpt = tmp_path / "models" / "damage_yolo.pt"
    yolo_summary = train_yolo_damage_detector(
        manifest_path=manifest_path,
        yolo_dataset_dir=tmp_path / "yolo_damage",
        checkpoint_path=yolo_ckpt,
        base_model="yolo11n.yaml",
        epochs=1,
        imgsz=64,
        batch=4,
        project_dir=tmp_path / "runs",
        device_override="cpu",
    )
    assert yolo_ckpt.exists()
    yolo_metrics_path = yolo_ckpt.with_name("damage_yolo_metrics.json")
    assert yolo_metrics_path.exists()
    assert yolo_summary["supports_localization"] is True
    assert "map50" in yolo_summary["metrics"]

    # 3. Compare CNN Baseline vs YOLO Detector
    comp = compare_damage_models(
        cnn_metrics_path=cnn_metrics_path,
        yolo_metrics_path=yolo_metrics_path,
        output_path=tmp_path / "models" / "damage_model_comparison.json",
    )
    assert comp["models_compared"] == 2
    assert comp["recommended_runtime_model"] == "yolo_detector"

    # 4. Bounding-box visualization helper
    probe_img = tmp_path / "probe.png"
    _draw_condition_image(probe_img, damaged=True, variant=1)
    annotated_path = annotate_damage_boxes(
        probe_img,
        [
            {
                "defect_type": "crack",
                "confidence": 0.85,
                "bbox_json": {"xyxy": [10, 10, 60, 60]},
            }
        ],
        tmp_path / "annotated.jpg",
    )
    assert annotated_path.exists()

    # 5. API integration with trained CNN baseline -> /api/verify/damage & /api/verify/product
    settings = get_settings()
    monkeypatch.setattr(settings, "damage_cnn_checkpoint", str(cnn_ckpt))
    monkeypatch.setattr(
        settings, "damage_yolo_checkpoint", str(tmp_path / "models" / "unused_yolo.pt")
    )

    reg = damage_client.post(
        "/api/register",
        json={
            "full_name": "Tara",
            "email": "tara@example.com",
            "password": "StrongPassword1",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    dmg_endpoint_resp = damage_client.post(
        "/api/verify/damage",
        headers=headers,
        files=[("images", ("damaged.png", io.BytesIO(probe_img.read_bytes()), "image/png"))],
    )
    assert dmg_endpoint_resp.status_code == 202
    dmg_body = dmg_endpoint_resp.json()
    assert dmg_body["status"] == "predicted"
    assert dmg_body["results"]["source_model"] == "cnn_baseline"
    assert dmg_body["results"]["max_damage_confidence"] is not None

    # Switch to trained YOLO checkpoint and test /api/verify/product + /api/reports/{id}
    monkeypatch.setattr(settings, "damage_yolo_checkpoint", str(yolo_ckpt))
    prod_resp = damage_client.post(
        "/api/verify/product",
        headers=headers,
        data={"order_details": json.dumps({"category": "Smartphone", "productName": "Phone"})},
        files=[("images", ("damaged.png", io.BytesIO(probe_img.read_bytes()), "image/png"))],
    )
    assert prod_resp.status_code == 202
    prod_data = prod_resp.json()
    assert prod_data["damage_status"] == "predicted"
    assert prod_data["pipeline_status"]["damage_detection"] == "predicted"

    rep_resp = damage_client.get(
        f"/api/reports/{prod_data['report_id']}",
        headers=headers,
    )
    assert rep_resp.status_code == 200
    assert rep_resp.json()["verification_result"]["damage_status"] == "predicted"
