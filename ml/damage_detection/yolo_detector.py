"""Ultralytics YOLO training, mAP evaluation, and bounding-box visualization."""

import argparse
import json
from pathlib import Path
import shutil
from typing import Any
from PIL import Image, ImageDraw, ImageOps

from ml.damage_detection.dataset import prepare_yolo_damage_dataset
from ml.product_recognition.model import select_compute_device


def train_yolo_damage_detector(
    *,
    manifest_path: Path,
    yolo_dataset_dir: Path,
    checkpoint_path: Path,
    metrics_output_path: Path | None = None,
    base_model: str = "yolo11n.pt",
    epochs: int = 20,
    imgsz: int = 416,
    batch: int = 16,
    project_dir: Path | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Fine-tune YOLO for damage localization and export best weights + mAP metrics."""
    from ultralytics import YOLO

    prep_summary = prepare_yolo_damage_dataset(
        manifest_path=manifest_path,
        yolo_dataset_dir=yolo_dataset_dir,
    )
    if prep_summary["annotated_counts"]["train"] == 0:
        raise ValueError(
            "No YOLO bounding-box annotations found in the train split. "
            "Annotate crack/scratch/dent bounding boxes first."
        )

    device = str(select_compute_device(device_override))
    runs_project = (project_dir or checkpoint_path.parent / "runs").resolve()

    model = YOLO(base_model)
    model.train(
        data=prep_summary["yaml_path"],
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(runs_project),
        name="damage_yolo",
        exist_ok=True,
        verbose=False,
        plots=False,
    )

    trainer_best = Path(model.trainer.best)
    if not trainer_best.exists():
        trainer_best = Path(model.trainer.last)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trainer_best, checkpoint_path)

    best_model = YOLO(str(checkpoint_path))
    eval_split = "test" if prep_summary["annotated_counts"]["test"] > 0 else "val"
    val_res = best_model.val(
        data=prep_summary["yaml_path"],
        split=eval_split,
        imgsz=imgsz,
        device=device,
        verbose=False,
        plots=False,
    )

    box_metrics = val_res.box
    speed_dict = getattr(val_res, "speed", {}) or {}
    inference_ms = speed_dict.get("inference")

    summary: dict[str, Any] = {
        "model_type": "yolo_detector",
        "base_model": base_model,
        "device": device,
        "imgsz": imgsz,
        "epochs": epochs,
        "eval_split": eval_split,
        "supports_localization": True,
        "dataset": prep_summary,
        "metrics": {
            "map50": round(float(box_metrics.map50), 4),
            "map50_95": round(float(box_metrics.map), 4),
            "precision": round(float(box_metrics.mp), 4),
            "recall": round(float(box_metrics.mr), 4),
            "ms_per_image": (
                round(float(inference_ms), 3) if inference_ms is not None else None
            ),
        },
        "checkpoint_path": str(checkpoint_path),
    }

    metrics_file = metrics_output_path or checkpoint_path.with_name(
        f"{checkpoint_path.stem}_metrics.json"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def annotate_damage_boxes(
    image_path: Path,
    detections: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Draw localized defect bounding boxes on a copy of an image."""
    with Image.open(image_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")

    draw = ImageDraw.Draw(rgb)
    for det in detections:
        bbox = det.get("bbox_json") or {}
        coords = bbox.get("xyxy")
        if not coords or len(coords) != 4:
            continue
        x1, y1, x2, y2 = (float(c) for c in coords)
        label = det.get("defect_type", "defect")
        conf = det.get("confidence")
        caption = f"{label} {conf:.2f}" if conf is not None else str(label)

        draw.rectangle([x1, y1, x2, y2], outline=(244, 63, 94), width=3)
        draw.text((max(2.0, x1 + 4.0), max(2.0, y1 + 4.0)), caption, fill=(244, 63, 94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(output_path, format="JPEG", quality=92)
    return output_path


def main() -> None:
    """CLI entrypoint for fine-tuning YOLO visible damage detector."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO damage detector using annotated defect boxes."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--yolo-dataset-dir",
        type=Path,
        default=Path("datasets/annotations/yolo_damage"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/damage_yolo.pt"),
    )
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    report = train_yolo_damage_detector(
        manifest_path=args.manifest,
        yolo_dataset_dir=args.yolo_dataset_dir,
        checkpoint_path=args.checkpoint,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
