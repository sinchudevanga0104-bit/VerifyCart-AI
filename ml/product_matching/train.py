"""Training and calibration pipeline for CLIP product similarity matching."""

import argparse
import csv
import json
from pathlib import Path
import random
import time
from typing import Any
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.datasets.schema import SplitName
from ml.product_matching.clip_encoder import (
    ClipEmbedder,
    DEFAULT_CLIP_MODEL,
    DEFAULT_CLIP_PRETRAINED,
    build_product_description,
    compute_pair_features,
    cosine_similarity,
)
from ml.product_matching.pairs import ImagePair, build_split_pairs
from ml.product_matching.thresholding import (
    calibrate_threshold_from_validation,
    compute_binary_metrics,
)


def _encode_unique_paths(
    embedder: ClipEmbedder, pairs: list[ImagePair]
) -> dict[str, np.ndarray]:
    unique_paths = sorted({p.path_a for p in pairs} | {p.path_b for p in pairs})
    if not unique_paths:
        return {}
    embeddings = embedder.encode_images([Path(p) for p in unique_paths])
    return {path: embeddings[idx] for idx, path in enumerate(unique_paths)}


def _build_pair_dataset(
    pairs: list[ImagePair],
    emb_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    cosines: list[float] = []
    labels: list[int] = []
    for pair in pairs:
        emb_a = emb_map[pair.path_a]
        emb_b = emb_map[pair.path_b]
        feat = compute_pair_features(emb_a, emb_b)
        features.append(feat)
        cosines.append(float(feat[0]))
        labels.append(pair.label)
    if not features:
        return (
            np.empty((0, 6), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.vstack(features),
        np.asarray(cosines, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
    )


def _calibrate_image_text_threshold(
    embedder: ClipEmbedder,
    manifest_path: Path,
    split: SplitName,
    *,
    seed: int = 42,
) -> tuple[float | None, dict[str, Any] | None]:
    """Calibrate an image-text cosine similarity threshold using split labels."""
    entries: list[tuple[Path, str]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("split") != split or row.get("is_augmented") == "True":
                continue
            proc = Path(row.get("processed_path", ""))
            if proc.exists():
                entries.append((proc, row["category"]))

    categories = sorted({cat for _, cat in entries})
    if len(entries) < 2 or len(categories) < 2:
        return None, None

    img_embs = embedder.encode_images([p for p, _ in entries])
    prompts = {
        cat: build_product_description(category=cat) for cat in categories
    }
    text_embs = embedder.encode_texts([prompts[cat] for cat in categories])
    text_map = {cat: text_embs[idx] for idx, cat in enumerate(categories)}

    rng = random.Random(seed)
    scores: list[float] = []
    labels: list[int] = []
    for idx, (_path, true_cat) in enumerate(entries):
        img_vec = img_embs[idx]
        scores.append(cosine_similarity(img_vec, text_map[true_cat]))
        labels.append(1)

        wrong_cat = rng.choice([c for c in categories if c != true_cat])
        scores.append(cosine_similarity(img_vec, text_map[wrong_cat]))
        labels.append(0)

    y_arr = np.asarray(labels, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float32)

    # Search actual observed image-text score range rather than hardcoded [0.1, 0.9].
    low = float(np.min(s_arr))
    high = float(np.max(s_arr))
    grid = np.linspace(low, high, 61)
    best_thresh = float((low + high) / 2.0)
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    for cand in grid:
        m = compute_binary_metrics(y_arr, s_arr, threshold=float(cand))
        f1_val = float(m["f1_score"] or 0.0)
        if f1_val > best_f1:
            best_f1 = f1_val
            best_thresh = float(cand)
            best_metrics = m

    return round(best_thresh, 4), best_metrics


def train_pair_matcher(
    *,
    manifest_path: Path,
    checkpoint_path: Path,
    metrics_output_path: Path | None = None,
    clip_model_name: str = DEFAULT_CLIP_MODEL,
    clip_pretrained: str | None = DEFAULT_CLIP_PRETRAINED,
    max_negatives_per_positive: int = 2,
    seed: int = 42,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Train a binary CLIP pair classifier and calibrate thresholds on validation data."""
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
            "Need at least 2 physical items with >=2 images each in the train split "
            "to generate matching and non-matching pairs."
        )
    if not val_pairs or len({p.label for p in val_pairs}) < 2:
        raise ValueError(
            "Validation split requires both matching and non-matching pairs for "
            "threshold calibration."
        )

    embedder = ClipEmbedder(
        model_name=clip_model_name,
        pretrained=clip_pretrained,
        device_str=device_override,
    )

    all_pairs = train_pairs + val_pairs + test_pairs
    emb_map = _encode_unique_paths(embedder, all_pairs)

    x_train, _cos_train, y_train = _build_pair_dataset(train_pairs, emb_map)
    x_val, cos_val, y_val = _build_pair_dataset(val_pairs, emb_map)
    x_test, cos_test, y_test = _build_pair_dataset(test_pairs, emb_map)

    classifier = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    classifier.fit(x_train, y_train)

    val_probs = classifier.predict_proba(x_val)[:, 1]
    best_threshold, val_metrics = calibrate_threshold_from_validation(y_val, val_probs)

    # Also calibrate raw cosine threshold on validation data for baseline comparison.
    cos_low = float(np.min(cos_val))
    cos_high = float(np.max(cos_val))
    cos_thresh = float((cos_low + cos_high) / 2.0)
    best_cos_f1 = -1.0
    for cand in np.linspace(cos_low, cos_high, 61):
        m = compute_binary_metrics(y_val, cos_val, threshold=float(cand))
        f1_val = float(m["f1_score"] or 0.0)
        if f1_val > best_cos_f1:
            best_cos_f1 = f1_val
            cos_thresh = float(cand)

    test_metrics: dict[str, Any] = {}
    cosine_test_metrics: dict[str, Any] = {}
    ms_per_pair: float | None = None
    if len(y_test) > 0:
        t0 = time.perf_counter()
        test_probs = classifier.predict_proba(x_test)[:, 1]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pair = round(elapsed_ms / len(y_test), 4)
        test_metrics = compute_binary_metrics(
            y_test, test_probs, threshold=best_threshold
        )
        test_metrics["ms_per_pair"] = ms_per_pair
        cosine_test_metrics = compute_binary_metrics(
            y_test, cos_test, threshold=cos_thresh
        )

    text_threshold, text_val_metrics = _calibrate_image_text_threshold(
        embedder, manifest_path, "val", seed=seed
    )

    summary: dict[str, Any] = {
        "clip_model_name": clip_model_name,
        "clip_pretrained": clip_pretrained,
        "device": str(embedder.device),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "calibrated_prob_threshold": best_threshold,
        "calibrated_cosine_threshold": round(cos_thresh, 4),
        "calibrated_text_threshold": text_threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "cosine_baseline_test_metrics": cosine_test_metrics,
        "text_val_metrics": text_val_metrics,
    }

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": classifier,
            "threshold": best_threshold,
            "cosine_threshold": round(cos_thresh, 4),
            "text_threshold": text_threshold,
            "clip_model_name": clip_model_name,
            "clip_pretrained": clip_pretrained,
            "metrics": summary,
        },
        checkpoint_path,
    )

    metrics_file = metrics_output_path or checkpoint_path.with_name(
        f"{checkpoint_path.stem}_metrics.json"
    )
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for training and calibrating CLIP product pair matcher."""
    parser = argparse.ArgumentParser(
        description="Train binary CLIP product pair matcher with validation calibration."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/clip_pair_matcher.joblib"),
    )
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--clip-pretrained", default=DEFAULT_CLIP_PRETRAINED)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-negatives", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pretrained = None if args.no_pretrained else args.clip_pretrained
    report = train_pair_matcher(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        clip_model_name=args.clip_model,
        clip_pretrained=pretrained,
        max_negatives_per_positive=args.max_negatives,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
