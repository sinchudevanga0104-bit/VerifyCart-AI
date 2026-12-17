"""Module 10 tests for OpenCV keyframe extraction, blur/dedup filters, and video API."""

from collections.abc import Generator
import io
import json
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.database import Base, get_db
from backend.main import app
import backend.models  # noqa: F401
from ml.video_analysis.analyzer import analyze_unboxing_video
from ml.video_analysis.frame_extractor import (
    extract_unboxing_keyframes,
    format_timestamp,
)


def _make_scene_frame(scene: str, size: tuple[int, int] = (240, 240)) -> np.ndarray:
    w, h = size
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    if scene == "A":
        # High-contrast checkerboard + sharp box
        step = 30
        for y in range(0, h, step):
            for x in range(0, w, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    frame[y : y + step, x : x + step] = (220, 230, 240)
        cv2.rectangle(frame, (50, 50), (190, 190), (20, 90, 220), 6)
    else:
        # Distinct bright background + dark circles + diagonal bars
        frame[:] = (235, 220, 195)
        cv2.circle(frame, (80, 120), 45, (30, 40, 180), -1)
        cv2.circle(frame, (170, 120), 35, (20, 140, 40), 5)
        cv2.line(frame, (0, 0), (w, h), (15, 15, 15), 6)
    return frame


def _write_test_unboxing_video(video_path: Path) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 4.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (240, 240))
    assert writer.isOpened()

    scene_a = _make_scene_frame("A")
    scene_a_blur = cv2.GaussianBlur(scene_a, (45, 45), 15)
    scene_b = _make_scene_frame("B")

    # 0..1s: Crisp Scene A
    for _ in range(4):
        writer.write(scene_a)
    # 1..2s: Motion-blurred Scene A (should be skipped by blur filter)
    for _ in range(4):
        writer.write(scene_a_blur)
    # 2..3s: Static redundant Scene A (should be skipped by dHash deduplication)
    for _ in range(4):
        writer.write(scene_a)
    # 3..4s: Crisp distinct Scene B (should be retained at 00:03)
    for _ in range(4):
        writer.write(scene_b)
    writer.release()


@pytest.fixture()
def video_client(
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


def test_extract_unboxing_keyframes_filters_blur_and_redundancy(tmp_path: Path) -> None:
    assert format_timestamp(3.0) == "00:03"
    assert format_timestamp(75.0) == "01:15"

    video_path = tmp_path / "unbox.mp4"
    _write_test_unboxing_video(video_path)

    evidence_dir = tmp_path / "evidence"
    extraction = extract_unboxing_keyframes(
        video_path,
        evidence_dir,
        sample_interval_sec=1.0,
        max_frames=10,
        min_blur_variance=30.0,
        max_hamming_distance=4,
    )

    assert extraction.sampled_frames == 4
    assert extraction.blurry_frames_skipped == 1
    assert extraction.redundant_frames_skipped == 1
    assert len(extraction.keyframes) == 2
    assert extraction.keyframes[0].timestamp_label == "00:00"
    assert extraction.keyframes[1].timestamp_label == "00:03"
    for kf in extraction.keyframes:
        assert Path(kf.image_path).exists()


def test_analyze_unboxing_video_honest_without_detectors(tmp_path: Path) -> None:
    video_path = tmp_path / "unbox.mp4"
    _write_test_unboxing_video(video_path)

    result = analyze_unboxing_video(
        video_path,
        tmp_path / "evidence",
        accessory_checkpoint_path=tmp_path / "missing_acc.pt",
        damage_yolo_checkpoint_path=tmp_path / "missing_dmg.pt",
        damage_cnn_checkpoint_path=tmp_path / "missing_cnn.pt",
        expected_accessories=["Smartphone", "Charging cable"],
        min_blur_variance=30.0,
    )

    assert result.status == "analyzed_frames_only"
    assert result.keyframes_saved == 2
    assert len(result.observations) == 2
    assert result.observations[0]["timestamp_label"] == "00:00"
    assert result.observations[1]["timestamp_label"] == "00:03"
    assert result.object_tracks == []


def test_verify_video_and_product_endpoints_persist_summary(
    tmp_path: Path,
    video_client: TestClient,
) -> None:
    reg = video_client.post(
        "/api/register",
        json={
            "full_name": "Arjun",
            "email": "arjun@example.com",
            "password": "StrongPassword1",
        },
    )
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    video_path = tmp_path / "unbox.mp4"
    _write_test_unboxing_video(video_path)
    video_bytes = video_path.read_bytes()

    # 1. Corrupt video rejected cleanly
    corrupt_resp = video_client.post(
        "/api/verify/video",
        headers=headers,
        files={"video": ("corrupt.mp4", b"not_a_real_video", "video/mp4")},
    )
    assert corrupt_resp.status_code == 422

    # 2. Standalone /api/verify/video extracts keyframes & timestamps
    vid_resp = video_client.post(
        "/api/verify/video",
        headers=headers,
        files={"video": ("unbox.mp4", io.BytesIO(video_bytes), "video/mp4")},
    )
    assert vid_resp.status_code == 202
    vid_body = vid_resp.json()
    assert vid_body["status"] == "analyzed_frames_only"
    assert vid_body["results"]["keyframes_saved"] == 2
    assert len(vid_body["results"]["evidence_frames"]) == 2

    # 3. Full /api/verify/product with image + video saves video_summary to report
    img = Image.new("RGB", (64, 64), (200, 120, 40))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")

    prod_resp = video_client.post(
        "/api/verify/product",
        headers=headers,
        data={"order_details": json.dumps({"category": "Smartphone", "productName": "Phone"})},
        files=[
            ("images", ("front.png", io.BytesIO(img_buf.getvalue()), "image/png")),
            ("video", ("unbox.mp4", io.BytesIO(video_bytes), "video/mp4")),
        ],
    )
    assert prod_resp.status_code == 202
    prod_data = prod_resp.json()
    assert prod_data["video_status"] == "analyzed_frames_only"
    assert prod_data["video_summary"]["keyframes_saved"] == 2

    rep_resp = video_client.get(
        f"/api/reports/{prod_data['report_id']}",
        headers=headers,
    )
    assert rep_resp.status_code == 200
    ver_res = rep_resp.json()["verification_result"]
    assert ver_res["video_status"] == "analyzed_frames_only"
    assert ver_res["video_summary"]["keyframes_saved"] == 2
