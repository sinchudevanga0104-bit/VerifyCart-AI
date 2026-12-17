"""Siamese neural network for binary product pair matching (Module 14 baseline vs. CLIP)."""

import argparse
from collections.abc import Callable
import copy
import json
from pathlib import Path
import time
from typing import Any
from PIL import Image, ImageOps
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from ml.evaluation.metrics import compute_binary_classification_metrics
from ml.product_matching.pairs import ImagePair, build_split_pairs
from ml.product_matching.thresholding import calibrate_threshold_from_validation
from ml.product_recognition.dataset import (
    build_eval_transforms,
    build_train_transforms,
)
from ml.product_recognition.model import BackboneName, select_compute_device


class SiameseProductNetwork(nn.Module):
    """Weight-sharing twin visual encoder with symmetric similarity comparison head."""

    def __init__(
        self,
        *,
        backbone: BackboneName = "mobilenet_v3_small",
        pretrained: bool = True,
        embedding_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.embedding_dim = embedding_dim

        if backbone == "mobilenet_v3_small":
            weights = (
                models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            net = models.mobilenet_v3_small(weights=weights)
            in_features = net.classifier[-1].in_features
            net.classifier[-1] = nn.Identity()
            self.encoder = net
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
        else:
            raise ValueError(f"Unsupported Siamese backbone '{backbone}'.")

        self.projector = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, embedding_dim),
        )
        self.pair_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Produce L2-normalized image embeddings."""
        features = self.encoder(x)
        projected = self.projector(features)
        return F.normalize(projected, p=2, dim=-1)

    def forward(
        self, img_a: torch.Tensor, img_b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (match_logits, cosine_similarity) for paired image tensors."""
        z_a = self.encode(img_a)
        z_b = self.encode(img_b)
        pair_vec = torch.cat([torch.abs(z_a - z_b), z_a * z_b], dim=-1)
        logits = self.pair_head(pair_vec).squeeze(-1)
        cosine = torch.sum(z_a * z_b, dim=-1)
        return logits, cosine


class SiamesePairDataset(Dataset):
    """Dataset of product image pairs with optional deterministic PIL stress hook."""

    def __init__(
        self,
        pairs: list[ImagePair],
        *,
        transform: transforms.Compose | None = None,
        pil_preprocessor: Callable[[Image.Image, int], Image.Image] | None = None,
    ) -> None:
        self.pairs = pairs
        self.transform = transform or build_eval_transforms()
        self.pil_preprocessor = pil_preprocessor

    def __len__(self) -> int:
        return len(self.pairs)

    def _load_one(self, path_str: str, seed_idx: int) -> torch.Tensor:
        with Image.open(path_str) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        if self.pil_preprocessor is not None:
            rgb = self.pil_preprocessor(rgb, seed_idx)
        return self.transform(rgb)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        pair = self.pairs[index]
        tensor_a = self._load_one(pair.path_a, index * 2)
        tensor_b = self._load_one(pair.path_b, index * 2 + 1)
        return tensor_a, tensor_b, float(pair.label)


def _predict_pair_scores(
    model: SiameseProductNetwork,
    pairs: list[ImagePair],
    *,
    image_size: int,
    batch_size: int,
    device: torch.device,
    pil_preprocessor: Callable[[Image.Image, int], Image.Image] | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    if not pairs:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            None,
        )

    ds = SiamesePairDataset(
        pairs,
        transform=build_eval_transforms(image_size),
        pil_preprocessor=pil_preprocessor,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    scores: list[float] = []
    labels: list[int] = []
    total_sec = 0.0

    with torch.no_grad():
        for img_a, img_b, batch_labels in loader:
            img_a = img_a.to(device)
            img_b = img_b.to(device)
            start = time.perf_counter()
            logits, _cosine = model(img_a, img_b)
            if device.type == "mps":
                torch.mps.synchronize()
            total_sec += time.perf_counter() - start

            probs = torch.sigmoid(logits).cpu().tolist()
            scores.extend(float(p) for p in probs)
            labels.extend(int(v) for v in batch_labels.tolist())

    ms_per_pair = round((total_sec / len(labels)) * 1000.0, 4)
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float32),
        ms_per_pair,
    )


def evaluate_siamese_matcher(
    model: SiameseProductNetwork,
    pairs: list[ImagePair],
    *,
    threshold: float,
    image_size: int = 224,
    batch_size: int = 16,
    device: torch.device | None = None,
    pil_preprocessor: Callable[[Image.Image, int], Image.Image] | None = None,
) -> dict[str, Any]:
    """Evaluate a Siamese network on image pairs and compute Precision/Recall/F1/FPR."""
    resolved_device = device or select_compute_device()
    model.to(resolved_device)
    y_true, y_scores, ms_per_pair = _predict_pair_scores(
        model,
        pairs,
        image_size=image_size,
        batch_size=batch_size,
        device=resolved_device,
        pil_preprocessor=pil_preprocessor,
    )
    metrics = compute_binary_classification_metrics(
        y_true, y_scores, threshold=threshold
    )
    metrics["ms_per_pair"] = ms_per_pair
    return metrics


def save_siamese_checkpoint(
    checkpoint_path: Path,
    *,
    model: SiameseProductNetwork,
    backbone: BackboneName,
    embedding_dim: int,
    image_size: int,
    threshold: float,
    metrics: dict[str, Any],
) -> Path:
    """Persist Siamese weights, calibrated threshold, and observed metrics."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone": backbone,
            "embedding_dim": embedding_dim,
            "image_size": image_size,
            "threshold": threshold,
            "metrics": metrics,
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_siamese_checkpoint(
    checkpoint_path: Path,
    *,
    device: torch.device | None = None,
) -> tuple[SiameseProductNetwork, dict[str, Any]]:
    """Restore a saved SiameseProductNetwork checkpoint cleanly."""
    resolved_device = device or select_compute_device()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = SiameseProductNetwork(
        backbone=payload["backbone"],
        pretrained=False,
        embedding_dim=int(payload.get("embedding_dim", 128)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, payload


def train_siamese_matcher(
    *,
    manifest_path: Path,
    checkpoint_path: Path,
    metrics_output_path: Path | None = None,
    backbone: BackboneName = "mobilenet_v3_small",
    pretrained: bool = True,
    embedding_dim: int = 128,
    epochs: int = 6,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    image_size: int = 224,
    max_negatives_per_positive: int = 2,
    seed: int = 42,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Train Siamese matcher on leak-free split pairs and calibrate threshold on val."""
    torch.manual_seed(seed)
    device = select_compute_device(device_override)

    train_pairs = build_split_pairs(
        manifest_path,
        "train",
        max_negatives_per_positive=max_negatives_per_positive,
        seed=seed,
    )
    val_pairs = build_split_pairs(
        manifest_path,
        "val",
        max_negatives_per_positive=max_negatives_per_positive,
        seed=seed + 1,
    )
    test_pairs = build_split_pairs(
        manifest_path,
        "test",
        max_negatives_per_positive=max_negatives_per_positive,
        seed=seed + 2,
    )

    if not train_pairs or len({p.label for p in train_pairs}) < 2:
        raise ValueError(
            "Need at least 2 physical items with >=2 images each in train split "
            "to train Siamese pair matcher."
        )
    if not val_pairs or len({p.label for p in val_pairs}) < 2:
        raise ValueError(
            "Validation split requires both matching and non-matching pairs for "
            "Siamese threshold calibration."
        )

    train_ds = SiamesePairDataset(
        train_pairs, transform=build_train_transforms(image_size)
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )

    model = SiameseProductNetwork(
        backbone=backbone,
        pretrained=pretrained,
        embedding_dim=embedding_dim,
    ).to(device)

    pos_count = sum(1 for p in train_pairs if p.label == 1)
    neg_count = max(1, len(train_pairs) - pos_count)
    pos_weight = torch.tensor([neg_count / max(1, pos_count)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )

    best_val_f1 = -1.0
    best_thresh = 0.5
    best_val_metrics: dict[str, Any] = {}
    best_state = copy.deepcopy(model.state_dict())

    for _epoch in range(1, max(1, epochs) + 1):
        model.train()
        for img_a, img_b, labels in train_loader:
            img_a = img_a.to(device)
            img_b = img_b.to(device)
            targets = labels.float().to(device)

            optimizer.zero_grad()
            logits, _cosine = model(img_a, img_b)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        y_val, val_scores, _ms = _predict_pair_scores(
            model,
            val_pairs,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
        )
        thresh, val_m = calibrate_threshold_from_validation(y_val, val_scores)
        val_f1 = float(val_m.get("f1_score") or 0.0)
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_thresh = thresh
            best_val_metrics = val_m
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics = (
        evaluate_siamese_matcher(
            model,
            test_pairs,
            threshold=best_thresh,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
        )
        if test_pairs
        else {}
    )

    summary: dict[str, Any] = {
        "model_type": "siamese_network",
        "backbone": backbone,
        "embedding_dim": embedding_dim,
        "device": str(device),
        "epochs": epochs,
        "image_size": image_size,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "calibrated_threshold": best_thresh,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    save_siamese_checkpoint(
        checkpoint_path,
        model=model,
        backbone=backbone,
        embedding_dim=embedding_dim,
        image_size=image_size,
        threshold=best_thresh,
        metrics=summary,
    )

    metrics_file = metrics_output_path or checkpoint_path.with_name(
        f"{checkpoint_path.stem}_metrics.json"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for training and evaluating the Siamese product matcher."""
    parser = argparse.ArgumentParser(
        description="Train Siamese twin network for product matching comparison vs. CLIP."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/siamese_pair_matcher.pt"),
    )
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v3_small", "resnet18"),
        default="mobilenet_v3_small",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train_siamese_matcher(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
