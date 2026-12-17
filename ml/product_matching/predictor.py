"""Inference service for CLIP image/text similarity and pair match prediction."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
import numpy as np

from ml.product_matching.clip_encoder import (
    ClipEmbedder,
    DEFAULT_CLIP_MODEL,
    DEFAULT_CLIP_PRETRAINED,
    build_product_description,
    compute_pair_features,
    cosine_similarity,
)


@dataclass(frozen=True)
class ProductSimilarityOutput:
    """Structured CLIP similarity and calibrated match outcome."""

    status: str  # "predicted" | "model_not_trained" | "no_images"
    similarity_score: float | None
    text_similarity_score: float | None
    match_probability: float | None
    calibrated_threshold: float | None
    is_match: bool | None
    comparison_mode: str | None
    description_used: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize similarity output."""
        return asdict(self)


@lru_cache(maxsize=2)
def _load_matcher_bundle(resolved_path: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns  # Cache key invalidates when joblib checkpoint updates on disk.
    return joblib.load(resolved_path)


def predict_product_similarity(
    received_image_paths: list[Path],
    *,
    matcher_checkpoint_path: Path,
    reference_image_path: Path | None = None,
    product_name: str | None = None,
    brand: str | None = None,
    colour: str | None = None,
    category: str | None = None,
) -> ProductSimilarityOutput:
    """Compare received images against reference image and/or order text via CLIP."""
    if not received_image_paths:
        return ProductSimilarityOutput(
            status="no_images",
            similarity_score=None,
            text_similarity_score=None,
            match_probability=None,
            calibrated_threshold=None,
            is_match=None,
            comparison_mode=None,
            description_used=None,
            message="No received product images provided for similarity comparison.",
        )

    if not matcher_checkpoint_path.exists():
        return ProductSimilarityOutput(
            status="model_not_trained",
            similarity_score=None,
            text_similarity_score=None,
            match_probability=None,
            calibrated_threshold=None,
            is_match=None,
            comparison_mode=None,
            description_used=None,
            message=(
                "CLIP pair matcher checkpoint not found. Train and calibrate it with "
                "`python -m ml.product_matching.train` after preparing dataset pairs."
            ),
        )

    stat = matcher_checkpoint_path.stat()
    bundle = _load_matcher_bundle(
        str(matcher_checkpoint_path.resolve()), stat.st_mtime_ns
    )
    embedder = ClipEmbedder(
        model_name=bundle.get("clip_model_name", DEFAULT_CLIP_MODEL),
        pretrained=bundle.get("clip_pretrained", DEFAULT_CLIP_PRETRAINED),
    )

    received_embs = embedder.encode_images(received_image_paths)
    description = build_product_description(
        product_name=product_name,
        brand=brand,
        colour=colour,
        category=category,
    )
    text_emb = embedder.encode_texts([description])[0]
    text_scores = [cosine_similarity(vec, text_emb) for vec in received_embs]
    best_text_sim = round(float(max(text_scores)), 4)

    if reference_image_path is not None and reference_image_path.exists():
        ref_emb = embedder.encode_images([reference_image_path])[0]
        classifier = bundle["classifier"]
        threshold = float(bundle["threshold"])

        pair_feats = np.vstack(
            [compute_pair_features(ref_emb, rec_vec) for rec_vec in received_embs]
        )
        probs = classifier.predict_proba(pair_feats)[:, 1]
        best_idx = int(np.argmax(probs))
        best_prob = round(float(probs[best_idx]), 4)
        best_img_sim = round(float(pair_feats[best_idx][0]), 4)
        is_match = best_prob >= threshold

        return ProductSimilarityOutput(
            status="predicted",
            similarity_score=best_img_sim,
            text_similarity_score=best_text_sim,
            match_probability=best_prob,
            calibrated_threshold=round(threshold, 4),
            is_match=is_match,
            comparison_mode="image_and_text",
            description_used=description,
            message=(
                f"CLIP image cosine similarity {best_img_sim:.3f}, "
                f"match probability {best_prob:.3f} (threshold {threshold:.3f})."
            ),
        )

    text_threshold = bundle.get("text_threshold")
    is_text_match: bool | None = (
        bool(best_text_sim >= float(text_threshold))
        if text_threshold is not None
        else None
    )
    return ProductSimilarityOutput(
        status="predicted",
        similarity_score=best_text_sim,
        text_similarity_score=best_text_sim,
        match_probability=None,
        calibrated_threshold=(
            round(float(text_threshold), 4) if text_threshold is not None else None
        ),
        is_match=is_text_match,
        comparison_mode="image_to_order_text",
        description_used=description,
        message=(
            f"CLIP image-to-order text cosine similarity: {best_text_sim:.3f}"
            + (
                f" (calibrated threshold {float(text_threshold):.3f})."
                if text_threshold is not None
                else "."
            )
        ),
    )
