"""Matplotlib comparison charts for Module 14 model evaluation and stress benchmarks."""

from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _primary_score(row: dict[str, Any]) -> float | None:
    if row.get("map50") is not None:
        return float(row["map50"])
    if row.get("f1_score") is not None:
        return float(row["f1_score"])
    if row.get("macro_f1") is not None:
        return float(row["macro_f1"])
    return None


def plot_model_primary_metrics(
    comparison_rows: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot observed primary quality metrics (F1 / mAP@0.5) across benchmarked models."""
    labels = [str(row["model"]) for row in comparison_rows]
    scores = [_primary_score(row) for row in comparison_rows]
    metric_names = [
        "mAP@0.5"
        if row.get("map50") is not None
        else "Binary F1"
        if row.get("f1_score") is not None
        else "Macro F1"
        for row in comparison_rows
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(labels))
    bar_vals = [val if val is not None else 0.0 for val in scores]
    bar_colors = ["#4F46E5" if val is not None else "#CBD5E1" for val in scores]

    bars = ax.bar(x, bar_vals, color=bar_colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Observed Test Score (0.0 – 1.0)")
    ax.set_title("VerifyCart AI — Model Comparison (F1-Score / mAP@0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, val, m_name in zip(bars, scores, metric_names):
        text = f"{val:.3f}\n({m_name})" if val is not None else "Not trained"
        y_pos = (val if val is not None else 0.02) + 0.025
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            text,
            ha="center",
            va="bottom",
            fontsize=8,
            color="#0F172A" if val is not None else "#64748B",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_stress_robustness(
    benchmark: dict[str, Any], output_path: Path
) -> Path:
    """Plot Baseline vs. Poor Lighting vs. Camera Angle vs. Unseen Items robustness."""
    series: list[tuple[str, dict[str, float | None]]] = []

    cnn = benchmark.get("models", {}).get("cnn_recognition") or {}
    if cnn.get("status") == "evaluated":
        conds = cnn.get("conditions") or {}
        series.append(
            (
                "CNN (Accuracy)",
                {
                    "Baseline": (conds.get("baseline") or {}).get("accuracy"),
                    "Poor Lighting": (conds.get("poor_lighting") or {}).get("accuracy"),
                    "Camera Angle": (conds.get("camera_angle") or {}).get("accuracy"),
                    "Unseen Items": (conds.get("unseen_product_models") or {}).get("accuracy"),
                },
            )
        )

    clip_m = benchmark.get("models", {}).get("clip_similarity") or {}
    if clip_m.get("status") == "evaluated":
        conds = clip_m.get("conditions") or {}
        series.append(
            (
                "CLIP (F1)",
                {
                    "Baseline": (conds.get("baseline") or {}).get("f1_score"),
                    "Poor Lighting": (conds.get("poor_lighting") or {}).get("f1_score"),
                    "Camera Angle": (conds.get("camera_angle") or {}).get("f1_score"),
                    "Unseen Items": (conds.get("baseline") or {}).get("f1_score")
                    if (clip_m.get("unseen_audit") or {}).get("leak_free_train_test")
                    else None,
                },
            )
        )

    siamese_m = benchmark.get("models", {}).get("siamese_matching") or {}
    if siamese_m.get("status") == "evaluated":
        conds = siamese_m.get("conditions") or {}
        series.append(
            (
                "Siamese (F1)",
                {
                    "Baseline": (conds.get("baseline") or {}).get("f1_score"),
                    "Poor Lighting": (conds.get("poor_lighting") or {}).get("f1_score"),
                    "Camera Angle": (conds.get("camera_angle") or {}).get("f1_score"),
                    "Unseen Items": (conds.get("baseline") or {}).get("f1_score")
                    if (siamese_m.get("unseen_audit") or {}).get("leak_free_train_test")
                    else None,
                },
            )
        )

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if not series:
        ax.text(
            0.5,
            0.5,
            "No vision models evaluated yet.\nTrain CNN / CLIP / Siamese checkpoints to plot real stress metrics.",
            ha="center",
            va="center",
            fontsize=11,
            color="#475569",
        )
        ax.set_axis_off()
    else:
        conditions_order = ["Baseline", "Poor Lighting", "Camera Angle", "Unseen Items"]
        x = np.arange(len(conditions_order))
        width = 0.72 / len(series)
        palette = ["#4F46E5", "#0EA5E9", "#10B981"]

        for idx, (label, vals_map) in enumerate(series):
            offset = (idx - (len(series) - 1) / 2.0) * width
            heights = [float(vals_map.get(c) or 0.0) for c in conditions_order]
            bars = ax.bar(
                x + offset,
                heights,
                width=width * 0.92,
                label=label,
                color=palette[idx % len(palette)],
            )
            for bar, cond_key in zip(bars, conditions_order):
                raw_val = vals_map.get(cond_key)
                txt = f"{raw_val:.2f}" if raw_val is not None else "N/A"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.02,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_ylim(0.0, 1.12)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions_order, fontsize=9)
        ax.set_ylabel("Observed Metric Score")
        ax.set_title("Robustness Under Poor Lighting, Camera Angles & Unseen Products")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_latency_and_fpr(
    comparison_rows: list[dict[str, Any]], output_path: Path
) -> Path:
    """Plot observed inference latency (ms/sample) and False Positive Rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    lat_rows = [r for r in comparison_rows if r.get("ms_per_sample") is not None]
    if lat_rows:
        labels = [str(r["model"]) for r in lat_rows]
        vals = [float(r["ms_per_sample"]) for r in lat_rows]
        bars = ax1.barh(labels, vals, color="#0284C7")
        ax1.set_xlabel("Inference Time (ms / sample)")
        ax1.set_title("Observed Inference Latency")
        ax1.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax1.text(val, bar.get_y() + bar.get_height() / 2.0, f" {val:.2f} ms", va="center", fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No latency timings available", ha="center", va="center")
        ax1.set_axis_off()

    fpr_rows = [
        (str(r["model"]), float(r["fpr"] if r.get("fpr") is not None else r["macro_fpr"]))
        for r in comparison_rows
        if r.get("fpr") is not None or r.get("macro_fpr") is not None
    ]
    if fpr_rows:
        labels_f = [item[0] for item in fpr_rows]
        vals_f = [item[1] for item in fpr_rows]
        bars_f = ax2.barh(labels_f, vals_f, color="#F43F5E")
        ax2.set_xlim(0.0, max(0.25, max(vals_f) * 1.25))
        ax2.set_xlabel("False Positive Rate (Lower is Better)")
        ax2.set_title("Observed False Positive Rate (FPR)")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
        for bar, val in zip(bars_f, vals_f):
            ax2.text(val, bar.get_y() + bar.get_height() / 2.0, f" {val:.3f}", va="center", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No FPR measurements available", ha="center", va="center")
        ax2.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
