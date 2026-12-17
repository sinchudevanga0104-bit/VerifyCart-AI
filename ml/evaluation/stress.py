"""Robustness stress tests: poor lighting, camera angles, and unseen product models."""

from collections.abc import Callable
import csv
from pathlib import Path
import time
from typing import Any
import cv2
import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

from ml.datasets.schema import SplitName
from ml.evaluation.metrics import compute_binary_classification_metrics
from ml.product_matching.clip_encoder import ClipEmbedder, compute_pair_features
from ml.product_matching.pairs import ImagePair, build_split_pairs
from ml.product_matching.siamese import (
    evaluate_siamese_matcher,
    load_siamese_checkpoint,
)
from ml.product_recognition.dataset import (
    ManifestProductDataset,
    build_eval_transforms,
)
from ml.product_recognition.evaluate import evaluate_classifier
from ml.product_recognition.model import (
    load_classifier_checkpoint,
    select_compute_device,
)


def apply_poor_lighting(
    image: Image.Image,
    *,
    brightness: float = 0.35,
    contrast: float = 0.65,
    noise_std: float = 8.0,
    seed: int = 42,
) -> Image.Image:
    """Simulate dim indoor lighting and camera sensor noise deterministically."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    dimmed = ImageEnhance.Brightness(rgb).enhance(brightness)
    low_contrast = ImageEnhance.Contrast(dimmed).enhance(contrast)

    if noise_std <= 0:
        return low_contrast

    arr = np.asarray(low_contrast, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_std, size=arr.shape)
    noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(noisy, mode="RGB")


def apply_camera_angle(
    image: Image.Image,
    *,
    angle_deg: float = 22.0,
    perspective_shift: float = 0.12,
) -> Image.Image:
    """Simulate off-angle delivery photography via rotation and keystone perspective."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    arr = np.asarray(rgb)
    height, width = arr.shape[:2]
    if height < 4 or width < 4:
        return rgb

    center = (width / 2.0, height / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(
        arr,
        rot_mat,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    dx = width * perspective_shift
    dy = height * (perspective_shift * 0.6)
    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    dst = np.float32(
        [
            [dx, dy],
            [width - 1 - dx * 0.4, dy * 0.5],
            [width - 1, height - 1 - dy * 0.5],
            [dx * 0.4, height - 1],
        ]
    )
    persp_mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        rotated,
        persp_mat,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(warped, mode="RGB")


def summarize_unseen_test_coverage(manifest_path: Path) -> dict[str, Any]:
    """Audit split separation to verify test physical items/models are unseen in train."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    split_items: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    test_image_count = 0
    test_categories: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            split = row.get("split", "")
            item_id = row.get("physical_item_id", "")
            if split in split_items and item_id:
                split_items[split].add(item_id)
            if split == "test" and row.get("is_augmented") != "True":
                test_image_count += 1
                if row.get("category"):
                    test_categories.add(row["category"])

    overlap_train_test = sorted(split_items["train"] & split_items["test"])
    overlap_val_test = sorted(split_items["val"] & split_items["test"])
    unseen_test_items = sorted(split_items["test"] - split_items["train"])

    return {
        "leak_free_train_test": len(overlap_train_test) == 0,
        "leak_free_val_test": len(overlap_val_test) == 0,
        "overlapping_train_test_items": overlap_train_test,
        "train_physical_items": len(split_items["train"]),
        "test_physical_items": len(split_items["test"]),
        "unseen_test_physical_items": len(unseen_test_items),
        "test_images_non_augmented": test_image_count,
        "test_categories": sorted(test_categories),
    }


class _StressedImageDataset(Dataset):
    """Wrap ManifestProductDataset with a deterministic PIL stress transform hook."""

    def __init__(
        self,
        base_dataset: ManifestProductDataset,
        *,
        image_size: int,
        pil_hook: Callable[[Image.Image, int], Image.Image] | None = None,
    ) -> None:
        self.samples = base_dataset.samples
        self.eval_transform = build_eval_transforms(image_size)
        self.pil_hook = pil_hook

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        if self.pil_hook is not None:
            rgb = self.pil_hook(rgb, index)
        return self.eval_transform(rgb), label


def _filter_unseen_manifest_samples(
    dataset: ManifestProductDataset,
    manifest_path: Path,
    *,
    split: SplitName,
) -> list[tuple[Path, int]]:
    """Keep only samples whose physical_item_id never appeared in the train split."""
    train_items: set[str] = set()
    item_by_path: dict[str, str] = {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") == "train":
                train_items.add(row.get("physical_item_id", ""))
            elif row.get("split") == split and row.get("processed_path"):
                item_by_path[row["processed_path"]] = row.get("physical_item_id", "")

    return [
        (path, label)
        for path, label in dataset.samples
        if item_by_path.get(str(path), "") not in train_items
    ]


def evaluate_cnn_stress_suite(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    split: SplitName = "test",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Benchmark trained CNN under baseline, poor lighting, camera angles, and unseen items."""
    device = select_compute_device()
    model, payload = load_classifier_checkpoint(checkpoint_path, device=device)
    class_names = tuple(payload["class_names"])
    image_size = int(payload.get("image_size", 224))

    base_ds = ManifestProductDataset(
        manifest_path,
        split,
        class_names=class_names,
        transform=build_eval_transforms(image_size),
        include_augmented=False,
    )
    if len(base_ds) == 0:
        return {"status": "empty_split", "split": split}

    conditions: dict[str, Callable[[Image.Image, int], Image.Image] | None] = {
        "baseline": None,
        "poor_lighting": lambda img, idx: apply_poor_lighting(img, seed=100 + idx),
        "camera_angle": lambda img, idx: apply_camera_angle(
            img, angle_deg=22.0 if idx % 2 == 0 else -22.0
        ),
    }

    condition_results: dict[str, Any] = {}
    for name, hook in conditions.items():
        stressed_ds = _StressedImageDataset(
            base_ds, image_size=image_size, pil_hook=hook
        )
        loader = DataLoader(stressed_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        condition_results[name] = evaluate_classifier(
            model, loader, class_names=class_names, device=device
        )

    # Strictly unseen physical products subset
    unseen_samples = _filter_unseen_manifest_samples(
        base_ds, manifest_path, split=split
    )
    if unseen_samples:
        unseen_ds = _StressedImageDataset(base_ds, image_size=image_size)
        unseen_ds.samples = unseen_samples
        unseen_loader = DataLoader(
            unseen_ds, batch_size=batch_size, shuffle=False, num_workers=0
        )
        condition_results["unseen_product_models"] = evaluate_classifier(
            model, unseen_loader, class_names=class_names, device=device
        )

    base_acc = condition_results["baseline"].get("accuracy")
    return {
        "status": "evaluated",
        "backbone": payload.get("backbone"),
        "device": str(device),
        "split": split,
        "conditions": condition_results,
        "robustness_deltas": {
            "poor_lighting_accuracy_delta": (
                round(
                    condition_results["poor_lighting"]["accuracy"] - base_acc,
                    4,
                )
                if base_acc is not None
                and condition_results["poor_lighting"].get("accuracy") is not None
                else None
            ),
            "camera_angle_accuracy_delta": (
                round(
                    condition_results["camera_angle"]["accuracy"] - base_acc,
                    4,
                )
                if base_acc is not None
                and condition_results["camera_angle"].get("accuracy") is not None
                else None
            ),
        },
        "unseen_audit": summarize_unseen_test_coverage(manifest_path),
    }


def _evaluate_clip_pairs_condition(
    embedder: ClipEmbedder,
    classifier: Any,
    pairs: list[ImagePair],
    *,
    threshold: float,
    pil_hook: Callable[[Image.Image, int], Image.Image] | None = None,
) -> dict[str, Any]:
    unique_paths = sorted({p.path_a for p in pairs} | {p.path_b for p in pairs})
    pil_images: list[Image.Image] = []
    for idx, p_str in enumerate(unique_paths):
        with Image.open(p_str) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        if pil_hook is not None:
            rgb = pil_hook(rgb, idx)
        pil_images.append(rgb)

    t0 = time.perf_counter()
    embs = embedder.encode_pil_images(pil_images)
    emb_map = {path: embs[idx] for idx, path in enumerate(unique_paths)}
    features = np.vstack(
        [compute_pair_features(emb_map[p.path_a], emb_map[p.path_b]) for p in pairs]
    )
    probs = classifier.predict_proba(features)[:, 1]
    if embedder.device.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true = np.asarray([p.label for p in pairs], dtype=np.int64)
    metrics = compute_binary_classification_metrics(
        y_true, probs, threshold=threshold
    )
    metrics["ms_per_pair"] = round(elapsed_ms / max(1, len(pairs)), 4)
    return metrics


def evaluate_clip_stress_suite(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    split: SplitName = "test",
    max_negatives_per_positive: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark trained CLIP pair matcher across baseline, poor lighting, and camera angles."""
    bundle = joblib.load(checkpoint_path)
    pairs = build_split_pairs(
        manifest_path,
        split,
        max_negatives_per_positive=max_negatives_per_positive,
        seed=seed,
    )
    if not pairs:
        return {"status": "empty_split", "split": split}

    embedder = ClipEmbedder(
        model_name=bundle["clip_model_name"],
        pretrained=bundle["clip_pretrained"],
    )
    classifier = bundle["classifier"]
    threshold = float(bundle["threshold"])

    conditions = {
        "baseline": _evaluate_clip_pairs_condition(
            embedder, classifier, pairs, threshold=threshold, pil_hook=None
        ),
        "poor_lighting": _evaluate_clip_pairs_condition(
            embedder,
            classifier,
            pairs,
            threshold=threshold,
            pil_hook=lambda img, idx: apply_poor_lighting(img, seed=200 + idx),
        ),
        "camera_angle": _evaluate_clip_pairs_condition(
            embedder,
            classifier,
            pairs,
            threshold=threshold,
            pil_hook=lambda img, idx: apply_camera_angle(
                img, angle_deg=22.0 if idx % 2 == 0 else -22.0
            ),
        ),
    }

    return {
        "status": "evaluated",
        "clip_model_name": bundle["clip_model_name"],
        "clip_pretrained": bundle["clip_pretrained"],
        "device": str(embedder.device),
        "calibrated_threshold": threshold,
        "split": split,
        "conditions": conditions,
        "unseen_audit": summarize_unseen_test_coverage(manifest_path),
    }


def evaluate_siamese_stress_suite(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    split: SplitName = "test",
    batch_size: int = 16,
    max_negatives_per_positive: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark trained Siamese matcher across baseline, poor lighting, and camera angles."""
    device = select_compute_device()
    model, payload = load_siamese_checkpoint(checkpoint_path, device=device)
    threshold = float(payload["threshold"])
    image_size = int(payload.get("image_size", 224))

    pairs = build_split_pairs(
        manifest_path,
        split,
        max_negatives_per_positive=max_negatives_per_positive,
        seed=seed,
    )
    if not pairs:
        return {"status": "empty_split", "split": split}

    conditions = {
        "baseline": evaluate_siamese_matcher(
            model,
            pairs,
            threshold=threshold,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
            pil_preprocessor=None,
        ),
        "poor_lighting": evaluate_siamese_matcher(
            model,
            pairs,
            threshold=threshold,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
            pil_preprocessor=lambda img, idx: apply_poor_lighting(img, seed=300 + idx),
        ),
        "camera_angle": evaluate_siamese_matcher(
            model,
            pairs,
            threshold=threshold,
            image_size=image_size,
            batch_size=batch_size,
            device=device,
            pil_preprocessor=lambda img, idx: apply_camera_angle(
                img, angle_deg=22.0 if idx % 2 == 0 else -22.0
            ),
        ),
    }

    return {
        "status": "evaluated",
        "backbone": payload.get("backbone"),
        "device": str(device),
        "calibrated_threshold": threshold,
        "split": split,
        "conditions": conditions,
        "unseen_audit": summarize_unseen_test_coverage(manifest_path),
    }
