"""Module 9 tests for accessory YOLO training, checklist matching, and API."""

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
from ml.accessory_detection.checklist import (
    canonicalize_accessory_name,
    compare_accessory_checklist,
)
from ml.accessory_detection.predictor import detect_accessories
from ml.accessory_detection.train import train_yolo_accessory_detector
from ml.datasets.prepare_dataset import prepare_dataset


def _draw_package_contents(path: Path, *, variant: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (96, 96), (235, 238, 245))
    draw = ImageDraw.Draw(img)
    shift = (variant * 5) % 16
    draw.rectangle([12 + shift, 14, 42 + shift, 76], fill=(30, 40, 60))  # phone
    draw.rectangle([52, 20 + shift // 2, 78, 46 + shift // 2], fill=(245, 245, 250), outline=(80, 90, 110))  # adapter
    draw.arc([48, 52, 84, 86], start=0, end=270, fill=(20, 110, 210), width=4)  # cable
    img.save(path, format="PNG")


@pytest.fixture()
def accessory_client(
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


def test_accessory_checklist_normalization_and_discrepancies() -> None:
    assert canonicalize_accessory_name("Charging adapter") == "charger_adapter"
    assert canonicalize_accessory_name("USB-C Cable") == "charging_cable"
    assert canonicalize_accessory_name("SIM ejector tool") == "sim_ejector_pin"
    assert (
        canonicalize_accessory_name("Main Product", expected_category="Headphones")
        == "headphones"
    )

    result = compare_accessory_checklist(
        ["Smartphone", "Charging adapter", "Charging cable", "SIM ejector tool"],
        [
            {"accessory_class": "smartphone", "confidence": 0.91},
            {"accessory_class": "charging_cable", "confidence": 0.87},
        ],
        expected_category="Smartphone",
    )

    assert result["detected_accessories"] == ["Smartphone", "Charging cable"]
    assert result["missing_accessories"] == ["Charging adapter", "SIM ejector tool"]
    assert result["detected_count"] == 2
    assert result["expected_count"] == 4
    assert result["detection_ratio"] == 0.5
    missing_entries = [item for item in result["checklist"] if not item["detected"]]
    assert all("visual confirmation" in item["note"] for item in missing_entries)


def test_accessory_predictor_honest_when_checkpoint_missing(tmp_path: Path) -> None:
    sample = tmp_path / "box.png"
    _draw_package_contents(sample, variant=0)

    out = detect_accessories(
        [sample],
        checkpoint_path=tmp_path / "missing_accessory_yolo.pt",
        expected_accessories=["Charging adapter", "Charging cable"],
    )
    assert out.status == "model_not_trained"
    assert out.detected_accessories == []
    assert out.checklist == []


def test_yolo_accessory_training_and_api_checklist_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    accessory_client: TestClient,
) -> None:
    raw_dir = tmp_path / "raw"
    for idx in range(5):
        img_p = raw_dir / "chargers" / f"pack_{idx}" / "contents.png"
        _draw_package_contents(img_p, variant=idx)
        # Global classes: 0=smartphone, 2=charger_adapter, 3=charging_cable
        img_p.with_suffix(".txt").write_text(
            "0 0.28 0.45 0.32 0.65\n2 0.68 0.35 0.28 0.28\n3 0.68 0.72 0.36 0.34\n",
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

    acc_ckpt = tmp_path / "models" / "accessory_yolo.pt"
    train_summary = train_yolo_accessory_detector(
        manifest_path=Path(prep["manifest_path"]),
        yolo_dataset_dir=tmp_path / "yolo_accessories",
        checkpoint_path=acc_ckpt,
        base_model="yolo11n.yaml",
        epochs=1,
        imgsz=64,
        batch=4,
        project_dir=tmp_path / "runs",
        device_override="cpu",
    )
    assert acc_ckpt.exists()
    assert acc_ckpt.with_name("accessory_yolo_metrics.json").exists()
    assert "map50" in train_summary["metrics"]

    settings = get_settings()
    monkeypatch.setattr(settings, "accessory_yolo_checkpoint", str(acc_ckpt))

    reg = accessory_client.post(
        "/api/register",
        json={
            "full_name": "Vikram",
            "email": "vikram@example.com",
            "password": "StrongPassword1",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    probe = tmp_path / "probe.png"
    _draw_package_contents(probe, variant=1)
    expected = ["Smartphone", "Charging adapter", "Charging cable", "SIM ejector tool"]

    acc_resp = accessory_client.post(
        "/api/verify/accessories",
        headers=headers,
        data={"expected_accessories": json.dumps(expected)},
        files=[("images", ("contents.png", io.BytesIO(probe.read_bytes()), "image/png"))],
    )
    assert acc_resp.status_code == 202
    acc_body = acc_resp.json()
    assert acc_body["status"] == "predicted"
    assert acc_body["results"]["expected_count"] == 4
    assert len(acc_body["results"]["checklist"]) == 4

    prod_resp = accessory_client.post(
        "/api/verify/product",
        headers=headers,
        data={
            "order_details": json.dumps(
                {
                    "category": "Smartphone",
                    "productName": "Flagship Phone",
                    "expectedAccessories": expected,
                }
            )
        },
        files=[("images", ("contents.png", io.BytesIO(probe.read_bytes()), "image/png"))],
    )
    assert prod_resp.status_code == 202
    prod_data = prod_resp.json()
    assert prod_data["accessory_status"] == "predicted"
    assert prod_data["pipeline_status"]["accessory_detection"] == "predicted"
    assert len(prod_data["accessory_checklist"]) == 4

    rep_resp = accessory_client.get(
        f"/api/reports/{prod_data['report_id']}",
        headers=headers,
    )
    assert rep_resp.status_code == 200
    ver_res = rep_resp.json()["verification_result"]
    assert ver_res["accessory_status"] == "predicted"
    assert len(ver_res["accessory_checklist"]) == 4
