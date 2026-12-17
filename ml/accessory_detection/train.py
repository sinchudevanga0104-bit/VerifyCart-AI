"""Ultralytics YOLO training and mAP evaluation for package accessory detection."""

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

from ml.accessory_detection.dataset import prepare_yolo_accessory_dataset
from ml.product_recognition.model import select_compute_device


def train_yolo_accessory_detector(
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
    """Fine-tune YOLO for package accessory detection and save best weights."""
    from ultralytics import YOLO

    prep_summary = prepare_yolo_accessory_dataset(
        manifest_path=manifest_path,
        yolo_dataset_dir=yolo_dataset_dir,
    )
    if prep_summary["annotated_counts"]["train"] == 0:
        raise ValueError(
            "No YOLO accessory annotations (classes 0–4) found in the train split."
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
        name="accessory_yolo",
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
        "model_type": "accessory_yolo",
        "base_model": base_model,
        "device": device,
        "imgsz": imgsz,
        "epochs": epochs,
        "eval_split": eval_split,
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


def main() -> None:
    """CLI entrypoint for training YOLO accessory object detector."""
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLO accessory detector on annotated package images."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--yolo-dataset-dir",
        type=Path,
        default=Path("datasets/annotations/yolo_accessories"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/accessory_yolo.pt"),
    )
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    report = train_yolo_accessory_detector(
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
