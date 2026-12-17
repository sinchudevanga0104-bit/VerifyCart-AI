"""Evaluation utilities for product category classification (Accuracy, F1, latency)."""

import argparse
import json
from pathlib import Path
import time
from typing import Any
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.datasets.schema import SplitName
from ml.evaluation.metrics import compute_multiclass_fpr
from ml.product_recognition.dataset import (
    ManifestProductDataset,
    build_eval_transforms,
)
from ml.product_recognition.model import (
    load_classifier_checkpoint,
    select_compute_device,
)


def evaluate_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    class_names: tuple[str, ...],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a classifier on a DataLoader and return accuracy, F1, and latency."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    total_inference_sec = 0.0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            start = time.perf_counter()
            logits = model(inputs)
            if device.type == "mps":
                torch.mps.synchronize()
            total_inference_sec += time.perf_counter() - start

            preds = torch.argmax(logits, dim=1).cpu().tolist()
            y_pred.extend(int(p) for p in preds)
            y_true.extend(int(t) for t in labels.tolist())

    if not y_true:
        return {
            "num_samples": 0,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "ms_per_image": None,
            "confusion_matrix": [],
            "per_class": {},
        }

    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(
            y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()
    fpr_summary = compute_multiclass_fpr(cm, class_names)
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    ms_per_image = round((total_inference_sec / len(y_true)) * 1000.0, 3)

    return {
        "num_samples": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_fpr": fpr_summary["macro_fpr"],
        "per_class_fpr": fpr_summary["per_class_fpr"],
        "ms_per_image": ms_per_image,
        "confusion_matrix": cm,
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1_score": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in class_names
            if name in report
        },
    }


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    split: SplitName = "test",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Load a saved checkpoint and evaluate it on the requested split."""
    device = select_compute_device()
    model, payload = load_classifier_checkpoint(checkpoint_path, device=device)
    class_names = tuple(payload["class_names"])
    image_size = int(payload.get("image_size", 224))

    dataset = ManifestProductDataset(
        manifest_path,
        split,
        class_names=class_names,
        transform=build_eval_transforms(image_size),
        include_augmented=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    metrics = evaluate_classifier(
        model, loader, class_names=class_names, device=device
    )
    metrics["split"] = split
    metrics["device"] = str(device)
    metrics["backbone"] = payload.get("backbone")
    return metrics


def main() -> None:
    """CLI entrypoint for evaluating a trained product classifier checkpoint."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained product recognition CNN on unseen test data."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/product_classifier.pt"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    results = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        split=args.split,
        batch_size=args.batch_size,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
