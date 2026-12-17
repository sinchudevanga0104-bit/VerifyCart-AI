"""Production inference and checklist verification for missing accessories."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ml.accessory_detection.checklist import compare_accessory_checklist
from ml.product_recognition.model import select_compute_device


@dataclass(frozen=True)
class AccessoryDetectionOutput:
    """Structured accessory detection and checklist comparison output."""

    status: str  # "predicted" | "model_not_trained" | "no_images"
    detections: list[dict[str, Any]]
    checklist: list[dict[str, Any]]
    detected_accessories: list[str]
    missing_accessories: list[str]
    expected_count: int
    detected_count: int
    detection_ratio: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize accessory detection output."""
        return asdict(self)


@lru_cache(maxsize=2)
def _cached_accessory_yolo(resolved_path: str, mtime_ns: int) -> Any:
    del mtime_ns
    from ultralytics import YOLO

    return YOLO(resolved_path)


def detect_accessories(
    image_paths: list[Path],
    *,
    checkpoint_path: Path,
    expected_accessories: list[str],
    expected_category: str | None = None,
    conf_threshold: float = 0.25,
) -> AccessoryDetectionOutput:
    """Detect package accessories via YOLO and compare against expected checklist."""
    if not image_paths:
        return AccessoryDetectionOutput(
            status="no_images",
            detections=[],
            checklist=[],
            detected_accessories=[],
            missing_accessories=[],
            expected_count=len(expected_accessories),
            detected_count=0,
            detection_ratio=None,
            message="No images provided for accessory detection.",
        )

    if not checkpoint_path.exists():
        return AccessoryDetectionOutput(
            status="model_not_trained",
            detections=[],
            checklist=[],
            detected_accessories=[],
            missing_accessories=[],
            expected_count=len(expected_accessories),
            detected_count=0,
            detection_ratio=None,
            message=(
                "Accessory YOLO detector checkpoint not found. Train it with "
                "`python -m ml.accessory_detection.train` after annotating accessories."
            ),
        )

    stat = checkpoint_path.stat()
    model = _cached_accessory_yolo(
        str(checkpoint_path.resolve()), stat.st_mtime_ns
    )
    device = str(select_compute_device())

    detections: list[dict[str, Any]] = []
    for img_idx, path in enumerate(image_paths):
        results = model.predict(
            source=str(path),
            conf=conf_threshold,
            device=device,
            verbose=False,
        )
        if not results:
            continue
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        orig_h, orig_w = res.orig_shape
        names = res.names or {}
        for box_idx in range(len(boxes)):
            cls_id = int(boxes.cls[box_idx].item())
            conf = round(float(boxes.conf[box_idx].item()), 4)
            xyxy = [round(float(v), 2) for v in boxes.xyxy[box_idx].tolist()]
            xywhn = [round(float(v), 4) for v in boxes.xywhn[box_idx].tolist()]
            label = str(names.get(cls_id, f"item_{cls_id}"))
            detections.append(
                {
                    "image_index": img_idx,
                    "image_filename": path.name,
                    "accessory_class": label,
                    "confidence": conf,
                    "bbox_json": {
                        "xyxy": xyxy,
                        "xywhn": xywhn,
                        "image_width": int(orig_w),
                        "image_height": int(orig_h),
                    },
                }
            )

    compared = compare_accessory_checklist(
        expected_accessories,
        detections,
        expected_category=expected_category,
    )
    missing = compared["missing_accessories"]
    message = (
        f"Detected {compared['detected_count']}/{compared['expected_count']} expected items."
        if compared["expected_count"] > 0
        else f"YOLO detected {len(detections)} accessory object(s)."
    )
    if missing:
        message += (
            f" Not detected ({', '.join(missing)}): requires further visual confirmation."
        )

    return AccessoryDetectionOutput(
        status="predicted",
        detections=detections,
        checklist=compared["checklist"],
        detected_accessories=compared["detected_accessories"],
        missing_accessories=missing,
        expected_count=compared["expected_count"],
        detected_count=compared["detected_count"],
        detection_ratio=compared["detection_ratio"],
        message=message,
    )
