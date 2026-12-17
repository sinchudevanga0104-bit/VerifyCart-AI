"""Training pipeline for fine-tuning the CNN product recognition model."""

import argparse
import copy
import json
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.product_recognition.dataset import (
    DEFAULT_RECOGNITION_CATEGORIES,
    ManifestProductDataset,
    build_eval_transforms,
    build_train_transforms,
)
from ml.product_recognition.evaluate import evaluate_classifier
from ml.product_recognition.model import (
    BackboneName,
    build_product_classifier,
    save_classifier_checkpoint,
    select_compute_device,
)


def train_product_classifier(
    *,
    manifest_path: Path,
    checkpoint_path: Path,
    metrics_output_path: Path | None = None,
    backbone: BackboneName = "mobilenet_v3_small",
    pretrained: bool = True,
    freeze_features: bool = False,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    image_size: int = 224,
    class_names: tuple[str, ...] | None = None,
    seed: int = 42,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Fine-tune a CNN on train split, select best val F1, and evaluate unseen test split."""
    torch.manual_seed(seed)
    device = select_compute_device(device_override)

    target_classes = class_names
    probe_train = ManifestProductDataset(
        manifest_path,
        "train",
        class_names=target_classes,
        transform=build_train_transforms(image_size),
    )
    if len(probe_train) == 0 and target_classes is None:
        raise ValueError(
            "No training images found in manifest.csv. Add images to datasets/raw/ "
            "and run `python -m ml.datasets.prepare_dataset` first."
        )
    if len(probe_train) == 0:
        raise ValueError(
            f"No training images found for classes {target_classes} in {manifest_path}."
        )

    resolved_classes = probe_train.class_names
    if len(resolved_classes) < 2:
        raise ValueError(
            f"Need at least 2 distinct product categories to train; found {resolved_classes}."
        )

    val_ds = ManifestProductDataset(
        manifest_path,
        "val",
        class_names=resolved_classes,
        transform=build_eval_transforms(image_size),
        include_augmented=False,
    )
    test_ds = ManifestProductDataset(
        manifest_path,
        "test",
        class_names=resolved_classes,
        transform=build_eval_transforms(image_size),
        include_augmented=False,
    )

    train_loader = DataLoader(
        probe_train, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )

    model = build_product_classifier(
        num_classes=len(resolved_classes),
        backbone=backbone,
        pretrained=pretrained,
        freeze_features=freeze_features,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=1e-4)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * inputs.size(0)
            total_items += inputs.size(0)

        avg_loss = round(running_loss / max(1, total_items), 4)
        val_metrics = evaluate_classifier(
            model, val_loader, class_names=resolved_classes, device=device
        )

        val_score = (
            val_metrics["macro_f1"]
            if val_metrics["macro_f1"] is not None
            else -avg_loss
        )
        if val_score >= best_score:
            best_score = val_score
            best_state = copy.deepcopy(model.state_dict())

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

    model.load_state_dict(best_state)
    val_final = evaluate_classifier(
        model, val_loader, class_names=resolved_classes, device=device
    )
    test_final = evaluate_classifier(
        model, test_loader, class_names=resolved_classes, device=device
    )

    summary: dict[str, Any] = {
        "backbone": backbone,
        "pretrained": pretrained,
        "device": str(device),
        "image_size": image_size,
        "class_names": list(resolved_classes),
        "train_samples": len(probe_train),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs": epochs,
        "history": history,
        "val_metrics": val_final,
        "test_metrics": test_final,
    }

    save_classifier_checkpoint(
        checkpoint_path,
        model=model,
        class_names=resolved_classes,
        backbone=backbone,
        image_size=image_size,
        metrics=summary,
    )

    metrics_file = metrics_output_path or checkpoint_path.with_name(
        f"{checkpoint_path.stem}_metrics.json"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for training the Module 6 product category classifier."""
    parser = argparse.ArgumentParser(
        description="Fine-tune CNN product category classifier from manifest.csv."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/product_classifier.pt"),
    )
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v3_small", "resnet18"),
        default="mobilenet_v3_small",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--freeze-features", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--include-all-categories",
        action="store_true",
        help="Include all manifest categories instead of standard product categories.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selected_classes = (
        None if args.include_all_categories else DEFAULT_RECOGNITION_CATEGORIES
    )
    result = train_product_classifier(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_features=args.freeze_features,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        image_size=args.image_size,
        class_names=selected_classes,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
