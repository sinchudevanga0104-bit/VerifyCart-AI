"""Unified model benchmarking runner, Markdown reporter, and CLI for Module 14."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from typing import Any

from ml.evaluation.charts import (
    plot_latency_and_fpr,
    plot_model_primary_metrics,
    plot_stress_robustness,
)
from ml.evaluation.mlflow_tracking import (
    default_mlflow_tracking_uri,
    log_benchmark_to_mlflow,
)
from ml.evaluation.stress import (
    evaluate_clip_stress_suite,
    evaluate_cnn_stress_suite,
    evaluate_siamese_stress_suite,
    summarize_unseen_test_coverage,
)


def _read_json_if_exists(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(val: Any) -> float | None:
    return float(val) if isinstance(val, (int, float)) else None


def _fmt_metric(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{float(val):.3f}{suffix}"


def _build_comparison_table(models_summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Build normalized rows covering all six Module 14 model families."""
    rows: list[dict[str, Any]] = []

    cnn = models_summary.get("cnn_recognition") or {}
    cnn_base = (cnn.get("conditions") or {}).get("baseline") or {}
    rows.append(
        {
            "model": "CNN (Product Classifier)",
            "task": "Product classification",
            "status": cnn.get("status", "not_trained"),
            "accuracy": _safe_float(cnn_base.get("accuracy")),
            "precision": None,
            "recall": None,
            "f1_score": None,
            "macro_f1": _safe_float(cnn_base.get("macro_f1")),
            "map50": None,
            "fpr": None,
            "macro_fpr": _safe_float(cnn_base.get("macro_fpr")),
            "ms_per_sample": _safe_float(cnn_base.get("ms_per_image")),
        }
    )

    clip_m = models_summary.get("clip_similarity") or {}
    clip_base = (clip_m.get("conditions") or {}).get("baseline") or {}
    rows.append(
        {
            "model": "CLIP (Pair Similarity)",
            "task": "Product similarity",
            "status": clip_m.get("status", "not_trained"),
            "accuracy": _safe_float(clip_base.get("accuracy")),
            "precision": _safe_float(clip_base.get("precision")),
            "recall": _safe_float(clip_base.get("recall")),
            "f1_score": _safe_float(clip_base.get("f1_score")),
            "macro_f1": None,
            "map50": None,
            "fpr": _safe_float(clip_base.get("fpr")),
            "macro_fpr": None,
            "ms_per_sample": _safe_float(clip_base.get("ms_per_pair")),
        }
    )

    siam_m = models_summary.get("siamese_matching") or {}
    siam_base = (siam_m.get("conditions") or {}).get("baseline") or {}
    rows.append(
        {
            "model": "Siamese Network",
            "task": "Product matching",
            "status": siam_m.get("status", "not_trained"),
            "accuracy": _safe_float(siam_base.get("accuracy")),
            "precision": _safe_float(siam_base.get("precision")),
            "recall": _safe_float(siam_base.get("recall")),
            "f1_score": _safe_float(siam_base.get("f1_score")),
            "macro_f1": None,
            "map50": None,
            "fpr": _safe_float(siam_base.get("fpr")),
            "macro_fpr": None,
            "ms_per_sample": _safe_float(siam_base.get("ms_per_pair")),
        }
    )

    yolo_dmg = models_summary.get("yolo_damage_detection") or {}
    yolo_dmg_m = yolo_dmg.get("metrics") or {}
    rows.append(
        {
            "model": "YOLO (Damage Detection)",
            "task": "Object & damage detection",
            "status": yolo_dmg.get("status", "not_trained"),
            "accuracy": None,
            "precision": _safe_float(yolo_dmg_m.get("precision")),
            "recall": _safe_float(yolo_dmg_m.get("recall")),
            "f1_score": None,
            "macro_f1": None,
            "map50": _safe_float(yolo_dmg_m.get("map50")),
            "fpr": None,
            "macro_fpr": None,
            "ms_per_sample": _safe_float(yolo_dmg_m.get("ms_per_image")),
        }
    )

    yolo_acc = models_summary.get("yolo_accessory_detection") or {}
    yolo_acc_m = yolo_acc.get("metrics") or {}
    rows.append(
        {
            "model": "YOLO (Accessory Detection)",
            "task": "Accessory detection",
            "status": yolo_acc.get("status", "not_trained"),
            "accuracy": None,
            "precision": _safe_float(yolo_acc_m.get("precision")),
            "recall": _safe_float(yolo_acc_m.get("recall")),
            "f1_score": None,
            "macro_f1": None,
            "map50": _safe_float(yolo_acc_m.get("map50")),
            "fpr": None,
            "macro_fpr": None,
            "ms_per_sample": _safe_float(yolo_acc_m.get("ms_per_image")),
        }
    )

    lr_m = models_summary.get("logistic_regression_decision") or {}
    lr_test = lr_m.get("test_metrics") or {}
    rows.append(
        {
            "model": "Logistic Regression",
            "task": "Verification classification",
            "status": lr_m.get("status", "not_trained"),
            "accuracy": _safe_float(lr_test.get("accuracy")),
            "precision": None,
            "recall": None,
            "f1_score": None,
            "macro_f1": _safe_float(lr_test.get("macro_f1")),
            "map50": None,
            "fpr": None,
            "macro_fpr": _safe_float(lr_test.get("macro_fpr")),
            "ms_per_sample": _safe_float(lr_test.get("ms_per_sample")),
        }
    )

    xgb_m = models_summary.get("xgboost_decision") or {}
    xgb_test = xgb_m.get("test_metrics") or {}
    rows.append(
        {
            "model": "XGBoost",
            "task": "Combined verification",
            "status": xgb_m.get("status", "not_trained"),
            "accuracy": _safe_float(xgb_test.get("accuracy")),
            "precision": None,
            "recall": None,
            "f1_score": None,
            "macro_f1": _safe_float(xgb_test.get("macro_f1")),
            "map50": None,
            "fpr": None,
            "macro_fpr": _safe_float(xgb_test.get("macro_fpr")),
            "ms_per_sample": _safe_float(xgb_test.get("ms_per_sample")),
        }
    )

    return rows


def render_markdown_summary(benchmark: dict[str, Any]) -> str:
    """Format observed benchmark metrics and stress results into Markdown tables."""
    lines = [
        "# VerifyCart AI — Model Evaluation Report (Observed Run)",
        "",
        f"- **Generated (UTC):** {benchmark.get('generated_at')}",
        f"- **Manifest:** `{benchmark.get('manifest_path')}`",
        "",
        "## 1. Cross-Model Comparison",
        "",
        "| Model | Task | Status | Accuracy | Precision | Recall | F1 / Macro-F1 | mAP@0.5 | FPR | Latency (ms) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in benchmark.get("comparison_table") or []:
        f1_val = row.get("f1_score") if row.get("f1_score") is not None else row.get("macro_f1")
        fpr_val = row.get("fpr") if row.get("fpr") is not None else row.get("macro_fpr")
        lines.append(
            f"| {row['model']} | {row['task']} | {row['status']} | "
            f"{_fmt_metric(row.get('accuracy'))} | {_fmt_metric(row.get('precision'))} | "
            f"{_fmt_metric(row.get('recall'))} | {_fmt_metric(f1_val)} | "
            f"{_fmt_metric(row.get('map50'))} | {_fmt_metric(fpr_val)} | "
            f"{_fmt_metric(row.get('ms_per_sample'), ' ms')} |"
        )

    lines.extend(
        [
            "",
            "## 2. Stress Evaluation (Poor Lighting, Camera Angles, Unseen Products)",
            "",
            "| Vision Model | Metric | Baseline | Poor Lighting | Off-Angle Camera | Unseen Product Items |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    models_data = benchmark.get("models") or {}
    cnn = models_data.get("cnn_recognition") or {}
    if cnn.get("status") == "evaluated":
        c_conds = cnn.get("conditions") or {}
        lines.append(
            "| CNN | Accuracy | "
            f"{_fmt_metric((c_conds.get('baseline') or {}).get('accuracy'))} | "
            f"{_fmt_metric((c_conds.get('poor_lighting') or {}).get('accuracy'))} | "
            f"{_fmt_metric((c_conds.get('camera_angle') or {}).get('accuracy'))} | "
            f"{_fmt_metric((c_conds.get('unseen_product_models') or {}).get('accuracy'))} |"
        )
    for key, display in (
        ("clip_similarity", "CLIP"),
        ("siamese_matching", "Siamese Network"),
    ):
        entry = models_data.get(key) or {}
        if entry.get("status") == "evaluated":
            conds = entry.get("conditions") or {}
            unseen_f1 = (
                (conds.get("baseline") or {}).get("f1_score")
                if (entry.get("unseen_audit") or {}).get("leak_free_train_test")
                else None
            )
            lines.append(
                f"| {display} | Binary F1 | "
                f"{_fmt_metric((conds.get('baseline') or {}).get('f1_score'))} | "
                f"{_fmt_metric((conds.get('poor_lighting') or {}).get('f1_score'))} | "
                f"{_fmt_metric((conds.get('camera_angle') or {}).get('f1_score'))} | "
                f"{_fmt_metric(unseen_f1)} |"
            )

    lines.extend(
        [
            "",
            "> All metrics above are recorded strictly from actual checkpoint inference; "
            "untrained models remain marked `not_trained` with no fabricated values.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_full_benchmark(
    *,
    manifest_path: Path = Path("datasets/processed/manifest.csv"),
    models_dir: Path = Path("models"),
    output_dir: Path = Path("models/evaluation"),
    cnn_checkpoint: Path | None = None,
    clip_checkpoint: Path | None = None,
    siamese_checkpoint: Path | None = None,
    damage_yolo_metrics_path: Path | None = None,
    damage_yolo_checkpoint: Path | None = None,
    accessory_yolo_metrics_path: Path | None = None,
    accessory_yolo_checkpoint: Path | None = None,
    decision_comparison_path: Path | None = None,
    decision_xgb_checkpoint: Path | None = None,
    decision_logreg_checkpoint: Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "VerifyCart-AI-Evaluation",
    mlflow_artifact_location: str | None = None,
    log_mlflow: bool = True,
    register_models: bool = False,
    generate_charts: bool = True,
) -> dict[str, Any]:
    """Run honest cross-model benchmarking, stress testing, charts, and MLflow logging."""
    cnn_ckpt = cnn_checkpoint or models_dir / "product_classifier.pt"
    clip_ckpt = clip_checkpoint or models_dir / "clip_pair_matcher.joblib"
    siamese_ckpt = siamese_checkpoint or models_dir / "siamese_pair_matcher.pt"
    dmg_metrics_path = damage_yolo_metrics_path or models_dir / "damage_yolo_metrics.json"
    dmg_ckpt = damage_yolo_checkpoint or models_dir / "damage_yolo.pt"
    acc_metrics_path = accessory_yolo_metrics_path or models_dir / "accessory_yolo_metrics.json"
    acc_ckpt = accessory_yolo_checkpoint or models_dir / "accessory_yolo.pt"
    dec_comp_path = decision_comparison_path or models_dir / "decision_engine_comparison.json"
    dec_xgb_ckpt = decision_xgb_checkpoint or models_dir / "decision_engine_xgb.joblib"
    dec_lr_ckpt = decision_logreg_checkpoint or models_dir / "decision_engine_logreg.joblib"

    models_summary: dict[str, Any] = {}

    if cnn_ckpt.exists() and manifest_path.exists():
        models_summary["cnn_recognition"] = evaluate_cnn_stress_suite(
            checkpoint_path=cnn_ckpt, manifest_path=manifest_path
        )
    else:
        models_summary["cnn_recognition"] = {"status": "not_trained"}

    if clip_ckpt.exists() and manifest_path.exists():
        models_summary["clip_similarity"] = evaluate_clip_stress_suite(
            checkpoint_path=clip_ckpt, manifest_path=manifest_path
        )
    else:
        models_summary["clip_similarity"] = {"status": "not_trained"}

    if siamese_ckpt.exists() and manifest_path.exists():
        models_summary["siamese_matching"] = evaluate_siamese_stress_suite(
            checkpoint_path=siamese_ckpt, manifest_path=manifest_path
        )
    else:
        models_summary["siamese_matching"] = {"status": "not_trained"}

    dmg_data = _read_json_if_exists(dmg_metrics_path)
    if dmg_data:
        models_summary["yolo_damage_detection"] = {
            "status": "evaluated",
            "base_model": dmg_data.get("base_model"),
            "eval_split": dmg_data.get("eval_split"),
            "metrics": dmg_data.get("metrics") or {},
        }
    else:
        models_summary["yolo_damage_detection"] = {"status": "not_trained"}

    acc_data = _read_json_if_exists(acc_metrics_path)
    if acc_data:
        models_summary["yolo_accessory_detection"] = {
            "status": "evaluated",
            "base_model": acc_data.get("base_model"),
            "eval_split": acc_data.get("eval_split"),
            "metrics": acc_data.get("metrics") or {},
        }
    else:
        models_summary["yolo_accessory_detection"] = {"status": "not_trained"}

    dec_data = _read_json_if_exists(dec_comp_path)
    if dec_data:
        lr_section = dec_data.get("logistic_regression") or {}
        xgb_section = dec_data.get("xgboost") or {}
        models_summary["logistic_regression_decision"] = {
            "status": "evaluated",
            "val_metrics": lr_section.get("val_metrics") or {},
            "test_metrics": lr_section.get("test_metrics") or {},
        }
        models_summary["xgboost_decision"] = {
            "status": "evaluated",
            "val_metrics": xgb_section.get("val_metrics") or {},
            "test_metrics": xgb_section.get("test_metrics") or {},
            "feature_importances": xgb_section.get("feature_importances") or {},
        }
    else:
        models_summary["logistic_regression_decision"] = {"status": "not_trained"}
        models_summary["xgboost_decision"] = {"status": "not_trained"}

    unseen_audit = (
        summarize_unseen_test_coverage(manifest_path) if manifest_path.exists() else None
    )
    comparison_table = _build_comparison_table(models_summary)

    benchmark: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "manifest_path": str(manifest_path),
        "unseen_split_audit": unseen_audit,
        "models": models_summary,
        "comparison_table": comparison_table,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[Path] = []
    if generate_charts:
        primary_chart = plot_model_primary_metrics(
            comparison_table, output_dir / "model_comparison.png"
        )
        stress_chart = plot_stress_robustness(
            benchmark, output_dir / "stress_robustness.png"
        )
        lat_fpr_chart = plot_latency_and_fpr(
            comparison_table, output_dir / "latency_and_fpr.png"
        )
        artifacts.extend([primary_chart, stress_chart, lat_fpr_chart])
        benchmark["chart_paths"] = [str(p) for p in artifacts]

    md_text = render_markdown_summary(benchmark)
    md_path = output_dir / "evaluation_report.md"
    md_path.write_text(md_text, encoding="utf-8")
    artifacts.append(md_path)

    if log_mlflow:
        mlflow_info = log_benchmark_to_mlflow(
            benchmark,
            tracking_uri=mlflow_tracking_uri or default_mlflow_tracking_uri(),
            experiment_name=mlflow_experiment_name,
            artifact_location=mlflow_artifact_location,
            checkpoint_paths={
                "cnn_recognition": cnn_ckpt,
                "clip_similarity": clip_ckpt,
                "siamese_matching": siamese_ckpt,
                "yolo_damage_detection": dmg_ckpt,
                "yolo_accessory_detection": acc_ckpt,
                "logistic_regression_decision": dec_lr_ckpt,
                "xgboost_decision": dec_xgb_ckpt,
            },
            artifact_paths=artifacts,
            register_models=register_models,
        )
        benchmark["mlflow"] = mlflow_info

    json_path = output_dir / "evaluation_benchmark.json"
    json_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    benchmark["benchmark_json_path"] = str(json_path)
    benchmark["evaluation_markdown_path"] = str(md_path)
    return benchmark


def main() -> None:
    """CLI entrypoint for VerifyCart AI Module 14 evaluation and MLflow logging."""
    parser = argparse.ArgumentParser(
        description="Run cross-model benchmarks, robustness stress tests, charts, and MLflow logging."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/processed/manifest.csv"),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/evaluation"))
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--experiment-name", default="VerifyCart-AI-Evaluation")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--register-models", action="store_true")
    args = parser.parse_args()

    result = run_full_benchmark(
        manifest_path=args.manifest,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        mlflow_tracking_uri=args.mlflow_uri,
        mlflow_experiment_name=args.experiment_name,
        log_mlflow=not args.no_mlflow,
        register_models=args.register_models,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
