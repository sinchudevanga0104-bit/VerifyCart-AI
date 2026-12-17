"""Production inference service for visible product damage detection."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from PIL import Image, ImageOps
import torch

from ml.product_recognition.dataset import build_eval_transforms
from ml.product_recognition.model import (
    load_classifier_checkpoint,
    select_compute_device,
)


@dataclass(frozen=True)
class DetectedDefectRecord:
    """Normalized visible damage detection across YOLO or CNN baseline."""

    image_index: int
    image_filename: str
    defect_type: str
    confidence: float
    bbox_json: dict[str, Any] | None
    source_model: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize defect entry."""
        return asdict(self)


@dataclass(frozen=True)
class DamageDetectionOutput:
    """Aggregated visible damage inspection result across uploaded photos."""

    status: str  # "predicted" | "model_not_trained" | "no_images"
    source_model: str | None
    max_damage_confidence: float | None
    defects: list[dict[str, Any]]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize damage detection output."""
        return asdict(self)


@lru_cache(maxsize=2)
def _cached_yolo(resolved_path: str, mtime_ns: int) -> Any:
    del mtime_ns
    from ultralytics import YOLO

    return YOLO(resolved_path)


@lru_cache(maxsize=2)
def _cached_cnn(resolved_path: str, mtime_ns: int) -> tuple[Any, dict[str, Any], str]:
    del mtime_ns
    device = select_compute_device()
    model, payload = load_classifier_checkpoint(Path(resolved_path), device=device)
    return model, payload, str(device)


def _predict_with_yolo(
    image_paths: list[Path],
    *,
    yolo_checkpoint_path: Path,
    conf_threshold: float,
) -> DamageDetectionOutput:
    stat = yolo_checkpoint_path.stat()
    model = _cached_yolo(str(yolo_checkpoint_path.resolve()), stat.st_mtime_ns)
    device = str(select_compute_device())

    defects: list[dict[str, Any]] = []
    max_conf = 0.0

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
            label = str(names.get(cls_id, f"defect_{cls_id}"))

            max_conf = max(max_conf, conf)
            defects.append(
                DetectedDefectRecord(
                    image_index=img_idx,
                    image_filename=path.name,
                    defect_type=label,
                    confidence=conf,
                    bbox_json={
                        "xyxy": xyxy,
                        "xywhn": xywhn,
                        "image_width": int(orig_w),
                        "image_height": int(orig_h),
                    },
                    source_model="yolo",
                ).to_dict()
            )

    message = (
        f"YOLO localized {len(defects)} visible defect region(s) (max confidence {max_conf:.2f})."
        if defects
        else "YOLO damage detector found no visible defects above confidence threshold."
    )
    return DamageDetectionOutput(
        status="predicted",
        source_model="yolo",
        max_damage_confidence=round(max_conf, 4) if defects else 0.0,
        defects=defects,
        message=message,
    )


def _predict_with_cnn_baseline(
    image_paths: list[Path],
    *,
    cnn_checkpoint_path: Path,
    conf_threshold: float,
) -> DamageDetectionOutput:
    stat = cnn_checkpoint_path.stat()
    model, payload, device_str = _cached_cnn(
        str(cnn_checkpoint_path.resolve()), stat.st_mtime_ns
    )
    device = torch.device(device_str)
    class_names = tuple(payload["class_names"])
    damaged_idx = (
        class_names.index("damaged") if "damaged" in class_names else len(class_names) - 1
    )
    image_size = int(payload.get("image_size", 224))
    transform = build_eval_transforms(image_size)

    tensors: list[torch.Tensor] = []
    for path in image_paths:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        tensors.append(transform(rgb))

    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1).cpu()

    defects: list[dict[str, Any]] = []
    max_damaged_prob = 0.0

    for img_idx, path in enumerate(image_paths):
        damaged_prob = round(float(probs[img_idx][damaged_idx]), 4)
        max_damaged_prob = max(max_damaged_prob, damaged_prob)
        if damaged_prob >= conf_threshold:
            defects.append(
                DetectedDefectRecord(
                    image_index=img_idx,
                    image_filename=path.name,
                    defect_type="visible_damage_suspected",
                    confidence=damaged_prob,
                    bbox_json=None,
                    source_model="cnn_baseline",
                ).to_dict()
            )

    message = (
        f"CNN baseline flagged visible damage in {len(defects)} image(s) (max probability {max_damaged_prob:.2f})."
        if defects
        else "CNN damage baseline found no suspected visible damage."
    )
    return DamageDetectionOutput(
        status="predicted",
        source_model="cnn_baseline",
        max_damage_confidence=round(max_damaged_prob, 4),
        defects=defects,
        message=message,
    )


def detect_visible_damage(
    image_paths: list[Path],
    *,
    yolo_checkpoint_path: Path,
    cnn_checkpoint_path: Path,
    conf_threshold: float = 0.25,
) -> DamageDetectionOutput:
    """Detect visible damage using YOLO localizer when available, else CNN baseline."""
    if not image_paths:
        return DamageDetectionOutput(
            status="no_images",
            source_model=None,
            max_damage_confidence=None,
            defects=[],
            message="No images provided for visible damage inspection.",
        )

    if yolo_checkpoint_path.exists():
        return _predict_with_yolo(
            image_paths,
            yolo_checkpoint_path=yolo_checkpoint_path,
            conf_threshold=conf_threshold,
        )

    if cnn_checkpoint_path.exists():
        return _predict_with_cnn_baseline(
            image_paths,
            cnn_checkpoint_path=cnn_checkpoint_path,
            conf_threshold=max(0.5, conf_threshold),
        )

    return DamageDetectionOutput(
        status="model_not_trained",
        source_model=None,
        max_damage_confidence=None,
        defects=[],
        message=(
            "Damage detection models are not trained yet. Train the CNN baseline "
            "(`python -m ml.damage_detection.cnn_baseline`) or YOLO detector "
            "(`python -m ml.damage_detection.yolo_detector`)."
        ),
    )
