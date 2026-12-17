"""Module 14 tests for Siamese matching, FPR, stress benchmarks, charts, and MLflow."""

import csv
import json
from pathlib import Path
from mlflow.tracking import MlflowClient
import numpy as np
from PIL import Image, ImageDraw

from ml.decision_engine.features import DECISION_CLASSES, FEATURE_NAMES
from ml.decision_engine.train import train_decision_engine
from ml.evaluation.benchmark import run_full_benchmark
from ml.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_multiclass_fpr,
)
from ml.evaluation.stress import (
    apply_camera_angle,
    apply_poor_lighting,
    summarize_unseen_test_coverage,
)
from ml.product_matching.siamese import load_siamese_checkpoint, train_siamese_matcher
from ml.product_recognition.train import train_product_classifier


def _write_synthetic_manifest(root: Path) -> Path:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.csv"

    rows: list[dict[str, str]] = []
    # Two categories with disjoint physical_item_ids per split -> zero data leakage.
    splits = {
        "train": [("sp_t1", "smartphones"), ("sp_t2", "smartphones"), ("hp_t1", "headphones"), ("hp_t2", "headphones")],
        "val": [("sp_v1", "smartphones"), ("sp_v2", "smartphones"), ("hp_v1", "headphones"), ("hp_v2", "headphones")],
        "test": [("sp_e1", "smartphones"), ("sp_e2", "smartphones"), ("hp_e1", "headphones"), ("hp_e2", "headphones")],
    }

    for split, items in splits.items():
        for item_id, category in items:
            base_color = (30, 90, 210) if category == "smartphones" else (210, 80, 40)
            for shot_idx in range(2):
                img_path = images_dir / f"{item_id}_shot{shot_idx}.png"
                canvas = Image.new("RGB", (64, 64), (240, 240, 240))
                draw = ImageDraw.Draw(canvas)
                if category == "smartphones":
                    draw.rectangle([18 + shot_idx * 2, 8, 46 + shot_idx * 2, 56], fill=base_color)
                else:
                    draw.ellipse([10 + shot_idx * 2, 10, 54 + shot_idx * 2, 54], outline=base_color, width=6)
                canvas.save(img_path, format="PNG")
                rows.append(
                    {
                        "image_id": f"{item_id}_{shot_idx}",
                        "category": category,
                        "physical_item_id": item_id,
                        "split": split,
                        "is_augmented": "False",
                        "source_dataset": "synthetic_test",
                        "original_path": str(img_path),
                        "processed_path": str(img_path),
                        "annotation_path": "",
                        "width": "64",
                        "height": "64",
                        "sha256": f"sha_{item_id}_{shot_idx}",
                        "dhash": f"dhash_{item_id}_{shot_idx}",
                    }
                )

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path


def _write_synthetic_decision_csv(csv_path: Path) -> Path:
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    class_templates = {
        DECISION_CLASSES[0]: [0.92, 0.90, 1.0, 1.0, 1.0, 0.05, 1.0, 0.85],
        DECISION_CLASSES[1]: [0.22, 0.25, 0.0, 0.0, 0.0, 0.10, 1.0, 0.82],
        DECISION_CLASSES[2]: [0.85, 0.82, 1.0, 1.0, 1.0, 0.88, 1.0, 0.80],
    }

    for label, base in class_templates.items():
        for _ in range(20):
            noisy = [
                round(float(np.clip(val + rng.normal(0.0, 0.04), 0.0, 1.0)), 4)
                for val in base
            ]
            row = dict(zip(FEATURE_NAMES, noisy))
            row["label"] = label
            rows.append(row)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*FEATURE_NAMES, "label"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def test_binary_and_multiclass_fpr_metrics() -> None:
    y_true = np.array([1, 1, 0, 0, 0])
    y_scores = np.array([0.9, 0.2, 0.8, 0.1, 0.2])
    binary = compute_binary_classification_metrics(y_true, y_scores, threshold=0.5)
    assert binary["tp"] == 1
    assert binary["fp"] == 1
    assert binary["tn"] == 2
    assert binary["fn"] == 1
    assert binary["fpr"] == round(1 / 3, 4)
    assert binary["specificity"] == round(2 / 3, 4)
    assert binary["precision"] == 0.5
    assert binary["recall"] == 0.5
    assert binary["f1_score"] == 0.5

    cm3 = [
        [5, 1, 0],
        [1, 4, 0],
        [0, 0, 5],
    ]
    mc = compute_multiclass_fpr(cm3, ["A", "B", "C"])
    assert mc["per_class_fpr"]["A"] == 0.1
    assert mc["per_class_fpr"]["B"] == round(1 / 11, 4)
    assert mc["per_class_fpr"]["C"] == 0.0
    assert mc["macro_fpr"] == round((0.1 + (1 / 11) + 0.0) / 3.0, 4)


def test_stress_transforms_lighting_and_camera_angles() -> None:
    bright = Image.new("RGB", (64, 64), (200, 200, 200))
    draw = ImageDraw.Draw(bright)
    draw.rectangle([16, 16, 48, 48], fill=(40, 140, 230))

    dimmed = apply_poor_lighting(bright, seed=11)
    assert dimmed.size == bright.size
    assert float(np.mean(np.asarray(dimmed))) < float(np.mean(np.asarray(bright))) * 0.6

    tilted = apply_camera_angle(bright, angle_deg=25.0)
    assert tilted.size == bright.size
    assert not np.array_equal(np.asarray(tilted), np.asarray(bright))


def test_full_module14_benchmark_siamese_stress_charts_and_mlflow(
    tmp_path: Path,
) -> None:
    manifest_path = _write_synthetic_manifest(tmp_path / "data")
    audit = summarize_unseen_test_coverage(manifest_path)
    assert audit["leak_free_train_test"] is True
    assert audit["unseen_test_physical_items"] == 4

    models_dir = tmp_path / "models"
    cnn_ckpt = models_dir / "product_classifier.pt"
    cnn_summary = train_product_classifier(
        manifest_path=manifest_path,
        checkpoint_path=cnn_ckpt,
        pretrained=False,
        epochs=2,
        batch_size=4,
        image_size=64,
        device_override="cpu",
    )
    assert cnn_ckpt.exists()
    assert cnn_summary["test_metrics"]["macro_fpr"] is not None

    siam_ckpt = models_dir / "siamese_pair_matcher.pt"
    siam_summary = train_siamese_matcher(
        manifest_path=manifest_path,
        checkpoint_path=siam_ckpt,
        pretrained=False,
        epochs=2,
        batch_size=4,
        image_size=64,
        device_override="cpu",
    )
    assert siam_ckpt.exists()
    assert siam_summary["test_metrics"]["fpr"] is not None
    loaded_siam, _payload = load_siamese_checkpoint(siam_ckpt)
    assert loaded_siam.embedding_dim == 128

    # Train real Logistic Regression & XGBoost decision models (macOS subprocess-safe)
    cases_csv = tmp_path / "data" / "verification_cases.csv"
    _write_synthetic_decision_csv(cases_csv)
    dec_comp_path = models_dir / "decision_engine_comparison.json"
    train_decision_engine(
        cases_csv_path=cases_csv,
        xgb_checkpoint_path=models_dir / "decision_engine_xgb.joblib",
        logreg_checkpoint_path=models_dir / "decision_engine_logreg.joblib",
        comparison_output_path=dec_comp_path,
    )
    assert dec_comp_path.exists()

    # Provide observed YOLO damage metrics file while intentionally omitting CLIP & accessory YOLO
    # to confirm untrained models remain honestly reported as not_trained.
    (models_dir / "damage_yolo_metrics.json").write_text(
        json.dumps(
            {
                "base_model": "yolo11n.pt",
                "eval_split": "test",
                "metrics": {
                    "map50": 0.78,
                    "map50_95": 0.51,
                    "precision": 0.81,
                    "recall": 0.74,
                    "ms_per_image": 9.4,
                },
            }
        ),
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').resolve()}"
    mlflow_artifacts = str((tmp_path / "mlartifacts").resolve())
    eval_dir = tmp_path / "eval_out"
    benchmark = run_full_benchmark(
        manifest_path=manifest_path,
        models_dir=models_dir,
        output_dir=eval_dir,
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="VerifyCart-Test-Module14",
        mlflow_artifact_location=mlflow_artifacts,
        log_mlflow=True,
        register_models=True,
        generate_charts=True,
    )

    assert benchmark["unseen_split_audit"]["leak_free_train_test"] is True
    assert benchmark["models"]["cnn_recognition"]["status"] == "evaluated"
    assert "poor_lighting" in benchmark["models"]["cnn_recognition"]["conditions"]
    assert "camera_angle" in benchmark["models"]["cnn_recognition"]["conditions"]
    assert "unseen_product_models" in benchmark["models"]["cnn_recognition"]["conditions"]

    assert benchmark["models"]["siamese_matching"]["status"] == "evaluated"
    assert benchmark["models"]["clip_similarity"]["status"] == "not_trained"
    assert benchmark["models"]["yolo_accessory_detection"]["status"] == "not_trained"
    assert benchmark["models"]["yolo_damage_detection"]["status"] == "evaluated"
    assert benchmark["models"]["logistic_regression_decision"]["status"] == "evaluated"
    assert benchmark["models"]["xgboost_decision"]["status"] == "evaluated"

    by_model = {row["model"]: row for row in benchmark["comparison_table"]}
    assert by_model["CLIP (Pair Similarity)"]["f1_score"] is None
    assert by_model["Siamese Network"]["fpr"] is not None
    assert by_model["XGBoost"]["macro_fpr"] is not None

    for chart_name in ("model_comparison.png", "stress_robustness.png", "latency_and_fpr.png"):
        chart_file = eval_dir / chart_name
        assert chart_file.exists()
        assert chart_file.read_bytes().startswith(b"\x89PNG")

    assert (eval_dir / "evaluation_report.md").exists()
    assert (eval_dir / "evaluation_benchmark.json").exists()

    # Verify MLflow experiment tracking & Model Registry persistence
    mlflow_meta = benchmark["mlflow"]
    client = MlflowClient(tracking_uri=tracking_uri)
    parent_run = client.get_run(mlflow_meta["parent_run_id"])
    assert parent_run.data.tags["project"] == "VerifyCart AI"
    assert len(mlflow_meta["child_runs"]) == 7

    siam_run_id = mlflow_meta["child_runs"]["siamese_matching"]["run_id"]
    siam_run = client.get_run(siam_run_id)
    assert "conditions_poor_lighting_f1_score" in siam_run.data.metrics
    assert mlflow_meta["child_runs"]["siamese_matching"]["registered_model_version"] == "1"

    reg_names = {rm.name for rm in client.search_registered_models()}
    assert "verifycart-cnn-recognition" in reg_names
    assert "verifycart-siamese-matching" in reg_names
    assert "verifycart-xgboost-decision" in reg_names
