"""Production inference service for trained product category recognition models."""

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

_CATEGORY_ALIASES: dict[str, str] = {
    "smartphone": "smartphones",
    "smartphones": "smartphones",
    "phone": "smartphones",
    "headphone": "headphones",
    "headphones": "headphones",
    "earphone": "headphones",
    "earphones": "headphones",
    "charger": "chargers",
    "chargers": "chargers",
    "adapter": "chargers",
    "cable": "cables",
    "cables": "cables",
}


@dataclass(frozen=True)
class ImageCategoryPrediction:
    """Single-image prediction result."""

    filename: str
    predicted_category: str
    confidence: float


@dataclass(frozen=True)
class ProductRecognitionOutput:
    """Aggregated product category prediction across submitted product photos."""

    status: str  # "predicted" | "model_not_trained" | "no_images"
    predicted_category: str | None
    confidence: float | None
    category_match: bool | None
    per_image: list[dict[str, Any]]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction output."""
        return asdict(self)


def normalize_category_label(label: str | None) -> str | None:
    """Normalize singular/plural category labels for order comparison."""
    if not label:
        return None
    cleaned = label.strip().lower()
    if not cleaned or cleaned == "other":
        return None
    return _CATEGORY_ALIASES.get(cleaned, cleaned)


def categories_match(
    predicted_category: str | None,
    expected_category: str | None,
) -> bool | None:
    """Return whether predicted category matches expected order category."""
    norm_pred = normalize_category_label(predicted_category)
    norm_exp = normalize_category_label(expected_category)
    if norm_pred is None or norm_exp is None:
        return None
    return norm_pred == norm_exp


@lru_cache(maxsize=2)
def _cached_model(resolved_path: str, mtime_ns: int) -> tuple[Any, dict[str, Any], str]:
    del mtime_ns  # Used strictly to invalidate cache when checkpoint changes on disk.
    device = select_compute_device()
    model, payload = load_classifier_checkpoint(Path(resolved_path), device=device)
    return model, payload, str(device)


def predict_product_categories(
    image_paths: list[Path],
    *,
    checkpoint_path: Path,
    expected_category: str | None = None,
) -> ProductRecognitionOutput:
    """Predict product category and confidence from uploaded product images."""
    if not image_paths:
        return ProductRecognitionOutput(
            status="no_images",
            predicted_category=None,
            confidence=None,
            category_match=None,
            per_image=[],
            message="No product images provided for category recognition.",
        )

    if not checkpoint_path.exists():
        return ProductRecognitionOutput(
            status="model_not_trained",
            predicted_category=None,
            confidence=None,
            category_match=None,
            per_image=[],
            message=(
                "Product recognition checkpoint not found. Train the model with "
                "`python -m ml.product_recognition.train` after preparing dataset images."
            ),
        )

    stat = checkpoint_path.stat()
    model, payload, device_str = _cached_model(
        str(checkpoint_path.resolve()), stat.st_mtime_ns
    )
    device = torch.device(device_str)
    class_names = tuple(payload["class_names"])
    image_size = int(payload.get("image_size", 224))
    transform = build_eval_transforms(image_size)

    tensors: list[torch.Tensor] = []
    filenames: list[str] = []
    for path in image_paths:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        tensors.append(transform(rgb))
        filenames.append(path.name)

    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu()

    per_image: list[dict[str, Any]] = []
    for idx, fname in enumerate(filenames):
        img_probs = probs[idx]
        best_idx = int(torch.argmax(img_probs))
        per_image.append(
            asdict(
                ImageCategoryPrediction(
                    filename=fname,
                    predicted_category=class_names[best_idx],
                    confidence=round(float(img_probs[best_idx]), 4),
                )
            )
        )

    mean_probs = probs.mean(dim=0)
    top_idx = int(torch.argmax(mean_probs))
    predicted = class_names[top_idx]
    confidence = round(float(mean_probs[top_idx]), 4)
    is_match = categories_match(predicted, expected_category)

    return ProductRecognitionOutput(
        status="predicted",
        predicted_category=predicted,
        confidence=confidence,
        category_match=is_match,
        per_image=per_image,
        message=(
            f"Identified product category '{predicted}' "
            f"({confidence * 100:.1f}% confidence)."
        ),
    )
