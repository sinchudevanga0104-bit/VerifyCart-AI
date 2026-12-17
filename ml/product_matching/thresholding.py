"""Validation-based threshold calibration and Precision/Recall/F1 metrics."""

from typing import Any
import numpy as np

from ml.evaluation.metrics import compute_binary_classification_metrics


def compute_binary_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, Accuracy, FPR, and ROC-AUC at a threshold."""
    return compute_binary_classification_metrics(
        y_true, y_scores, threshold=threshold
    )


def calibrate_threshold_from_validation(
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Select the decision threshold maximizing validation F1-score."""
    if len(y_val) == 0:
        raise ValueError(
            "Validation split has no labelled pairs for threshold calibration."
        )

    grid = np.linspace(0.10, 0.90, 81)
    best_threshold = 0.50
    best_f1 = -1.0
    best_metrics: dict[str, Any] = {}

    for candidate in grid:
        metrics = compute_binary_metrics(y_val, val_scores, threshold=float(candidate))
        f1_val = float(metrics["f1_score"] or 0.0)
        # Prefer thresholds closer to 0.50 on exact F1 ties.
        if f1_val > best_f1 or (
            abs(f1_val - best_f1) < 1e-9
            and abs(float(candidate) - 0.50) < abs(best_threshold - 0.50)
        ):
            best_f1 = f1_val
            best_threshold = float(candidate)
            best_metrics = metrics

    return round(best_threshold, 4), best_metrics
