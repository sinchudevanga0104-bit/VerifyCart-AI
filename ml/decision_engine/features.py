"""8-feature decision vector extraction and image quality scoring for Module 11."""

from dataclasses import asdict, dataclass
from pathlib import Path
import re
import cv2
import numpy as np

DECISION_CLASSES: tuple[str, ...] = (
    "Product matched",
    "Product mismatched",
    "Visible damage suspected",
    "Accessories require review",
    "Insufficient evidence",
)

FEATURE_NAMES: tuple[str, ...] = (
    "image_similarity_score",
    "text_similarity_score",
    "product_category_match",
    "model_number_match",
    "colour_match",
    "damage_detection_confidence",
    "expected_accessories_ratio",
    "image_quality",
)

_MODEL_TOKEN_RE = re.compile(r"\b(?=[a-z0-9-]*\d)[a-z0-9-]{2,20}\b", re.IGNORECASE)


@dataclass(frozen=True)
class DecisionFeatures:
    """Exact 8 input signals consumed by XGBoost and Logistic Regression."""

    image_similarity_score: float
    text_similarity_score: float
    product_category_match: float
    model_number_match: float
    colour_match: float
    damage_detection_confidence: float
    expected_accessories_ratio: float
    image_quality: float

    def to_array(self) -> np.ndarray:
        """Return 1D float32 feature array in canonical column order."""
        return np.array(
            [
                self.image_similarity_score,
                self.text_similarity_score,
                self.product_category_match,
                self.model_number_match,
                self.colour_match,
                self.damage_detection_confidence,
                self.expected_accessories_ratio,
                self.image_quality,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize features as a clean dict."""
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def compute_image_quality_score(image_paths: list[Path]) -> float:
    """Compute [0, 1] quality score from resolution, sharpness, and brightness."""
    if not image_paths:
        return 0.0

    scores: list[float] = []
    for path in image_paths:
        bgr = cv2.imread(str(path))
        if bgr is None or bgr.size == 0:
            continue
        h, w = bgr.shape[:2]
        min_dim = min(h, w)
        resolution_score = min(1.0, min_dim / 224.0)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharpness_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_score = min(1.0, sharpness_var / 120.0)

        mean_brightness = float(np.mean(gray)) / 255.0
        # Penalize severely underexposed (<0.12) or blown-out (>0.92) photos.
        if mean_brightness < 0.12:
            exposure_score = mean_brightness / 0.12
        elif mean_brightness > 0.92:
            exposure_score = max(0.0, (1.0 - mean_brightness) / 0.08)
        else:
            exposure_score = 1.0

        combined = (
            0.35 * resolution_score + 0.45 * sharpness_score + 0.20 * exposure_score
        )
        scores.append(combined)

    if not scores:
        return 0.0
    return round(float(sum(scores) / len(scores)), 4)


def compute_model_number_match(
    expected_product: str | None,
    observed_text: str | None,
) -> float:
    """Compare alphanumeric model tokens between ordered and observed text."""
    if not expected_product or not observed_text:
        return 0.5
    exp_tokens = {tok.lower() for tok in _MODEL_TOKEN_RE.findall(expected_product)}
    obs_tokens = {tok.lower() for tok in _MODEL_TOKEN_RE.findall(observed_text)}
    if not exp_tokens or not obs_tokens:
        return 0.5
    return 1.0 if (exp_tokens & obs_tokens) else 0.0


def compute_colour_match(
    expected_colour: str | None,
    observed_colour: str | None,
) -> float:
    """Compare ordered colour against extracted/observed colour text."""
    if not expected_colour or not observed_colour:
        return 0.5
    exp_norm = expected_colour.strip().lower()
    obs_norm = observed_colour.strip().lower()
    if not exp_norm or not obs_norm:
        return 0.5
    if exp_norm == obs_norm or exp_norm in obs_norm or obs_norm in exp_norm:
        return 1.0
    return 0.0


def build_decision_features(
    *,
    image_similarity_score: float | None,
    text_similarity_score: float | None,
    category_match: bool | None,
    model_number_match: float = 0.5,
    colour_match: float = 0.5,
    damage_confidence: float | None,
    accessory_detection_ratio: float | None,
    image_paths: list[Path],
) -> DecisionFeatures:
    """Assemble the 8-feature vector from upstream verification module outputs."""
    return DecisionFeatures(
        image_similarity_score=(
            float(image_similarity_score) if image_similarity_score is not None else 0.0
        ),
        text_similarity_score=(
            float(text_similarity_score) if text_similarity_score is not None else 0.0
        ),
        product_category_match=(
            1.0 if category_match is True else 0.0 if category_match is False else 0.5
        ),
        model_number_match=float(model_number_match),
        colour_match=float(colour_match),
        damage_detection_confidence=(
            float(damage_confidence) if damage_confidence is not None else 0.0
        ),
        expected_accessories_ratio=(
            float(accessory_detection_ratio)
            if accessory_detection_ratio is not None
            else 1.0
        ),
        image_quality=compute_image_quality_score(image_paths),
    )
