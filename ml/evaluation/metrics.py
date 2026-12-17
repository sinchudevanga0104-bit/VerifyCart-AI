"""Shared evaluation metrics including False Positive Rate (FPR) across all tasks."""

from collections.abc import Sequence
from typing import Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, Accuracy, FPR, Specificity, and ROC-AUC."""
    if len(y_true) == 0:
        return {
            "num_pairs": 0,
            "threshold": threshold,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "accuracy": None,
            "fpr": None,
            "specificity": None,
            "roc_auc": None,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    preds = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = (tn / (fp + tn)) if (fp + tn) > 0 else 0.0

    unique_classes = set(int(v) for v in y_true.tolist())
    roc_auc: float | None = None
    if len(unique_classes) == 2:
        roc_auc = round(float(roc_auc_score(y_true, y_scores)), 4)

    return {
        "num_pairs": int(len(y_true)),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "fpr": round(float(fpr), 4),
        "specificity": round(float(specificity), 4),
        "roc_auc": roc_auc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_multiclass_fpr(
    confusion_matrix_rows: list[list[int]] | np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute one-vs-rest per-class and macro False Positive Rate from confusion matrix."""
    cm = np.asarray(confusion_matrix_rows, dtype=np.int64)
    if cm.size == 0 or len(class_names) == 0:
        return {"macro_fpr": None, "per_class_fpr": {}}

    total = int(cm.sum())
    per_class_fpr: dict[str, float] = {}
    for idx, name in enumerate(class_names):
        if idx >= cm.shape[0] or idx >= cm.shape[1]:
            continue
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = max(0, total - tp - fp - fn)
        denom = fp + tn
        per_class_fpr[name] = round(float(fp / denom) if denom > 0 else 0.0, 4)

    macro_fpr = (
        round(float(sum(per_class_fpr.values()) / len(per_class_fpr)), 4)
        if per_class_fpr
        else None
    )
    return {
        "macro_fpr": macro_fpr,
        "per_class_fpr": per_class_fpr,
    }
