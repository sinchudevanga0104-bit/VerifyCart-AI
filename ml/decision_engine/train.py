"""Train and compare XGBoost vs. Logistic Regression for combined verification."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ml.decision_engine.features import DECISION_CLASSES, FEATURE_NAMES
from ml.evaluation.metrics import compute_multiclass_fpr


def load_verification_cases_csv(
    csv_path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load labelled verification cases CSV into (X, y_labels, class_names)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Labelled verification cases CSV not found: {csv_path}")

    rows: list[list[float]] = []
    labels: list[str] = []

    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Verification cases CSV has no header row.")
        missing = [
            col for col in (*FEATURE_NAMES, "label") if col not in reader.fieldnames
        ]
        if missing:
            raise ValueError(f"Verification cases CSV missing columns: {missing}")

        for raw_row in reader:
            label = str(raw_row["label"]).strip()
            if label not in DECISION_CLASSES:
                raise ValueError(
                    f"Unknown decision label '{label}'. Expected one of {DECISION_CLASSES}."
                )
            features = [float(raw_row[col]) for col in FEATURE_NAMES]
            rows.append(features)
            labels.append(label)

    if not rows:
        raise ValueError("Verification cases CSV contains zero rows.")

    present_classes = [cls for cls in DECISION_CLASSES if cls in set(labels)]
    return np.asarray(rows, dtype=np.float32), np.asarray(labels), present_classes


def _evaluate_tabular_classifier(
    model: Any,
    x_test: np.ndarray,
    y_test_idx: np.ndarray,
    *,
    class_names: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    preds = model.predict(x_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_sample = round(elapsed_ms / max(1, len(x_test)), 4)

    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(y_test_idx, preds))
    macro_f1 = float(
        f1_score(
            y_test_idx, preds, labels=label_indices, average="macro", zero_division=0
        )
    )
    weighted_f1 = float(
        f1_score(
            y_test_idx,
            preds,
            labels=label_indices,
            average="weighted",
            zero_division=0,
        )
    )
    cm = confusion_matrix(y_test_idx, preds, labels=label_indices).tolist()
    fpr_summary = compute_multiclass_fpr(cm, class_names)
    report = classification_report(
        y_test_idx,
        preds,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "num_samples": int(len(x_test)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_fpr": fpr_summary["macro_fpr"],
        "per_class_fpr": fpr_summary["per_class_fpr"],
        "ms_per_sample": ms_per_sample,
        "confusion_matrix": cm,
        "per_class": {
            name: {
                "precision": round(float(report[name]["precision"]), 4),
                "recall": round(float(report[name]["recall"]), 4),
                "f1_score": round(float(report[name]["f1-score"]), 4),
                "support": int(report[name]["support"]),
            }
            for name in class_names
            if name in report
        },
    }


def train_decision_engine(
    *,
    cases_csv_path: Path,
    xgb_checkpoint_path: Path,
    logreg_checkpoint_path: Path | None = None,
    comparison_output_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train and benchmark XGBoost vs. Logistic Regression on verification cases."""
    logreg_ckpt = logreg_checkpoint_path or xgb_checkpoint_path.with_name(
        "decision_engine_logreg.joblib"
    )
    comp_path = comparison_output_path or xgb_checkpoint_path.with_name(
        "decision_engine_comparison.json"
    )

    # On macOS, PyTorch and Homebrew libomp conflict if loaded in the same process.
    if sys.platform == "darwin" and "torch" in sys.modules:
        cmd = [
            sys.executable,
            "-m",
            "ml.decision_engine.train",
            "--cases-csv",
            str(cases_csv_path),
            "--checkpoint",
            str(xgb_checkpoint_path),
            "--logreg-checkpoint",
            str(logreg_ckpt),
            "--comparison-output",
            str(comp_path),
            "--seed",
            str(seed),
        ]
        subprocess.run(cmd, check=True)
        return json.loads(comp_path.read_text(encoding="utf-8"))

    import xgboost as xgb

    x_all, y_str, present_classes = load_verification_cases_csv(cases_csv_path)
    if len(present_classes) < 2:
        raise ValueError("Need at least 2 decision classes to train classifiers.")

    encoder = LabelEncoder()
    encoder.fit(present_classes)
    y_all = encoder.transform(y_str)
    ordered_classes = list(encoder.classes_)

    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all,
        y_all,
        test_size=0.30,
        random_state=seed,
        stratify=y_all,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp,
    )

    # 1. Logistic Regression Baseline
    logreg_model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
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
    logreg_model.fit(x_train, y_train)
    logreg_val = _evaluate_tabular_classifier(
        logreg_model, x_val, y_val, class_names=ordered_classes
    )
    logreg_test = _evaluate_tabular_classifier(
        logreg_model, x_test, y_test, class_names=ordered_classes
    )

    # 2. XGBoost Combined Decision Engine
    xgb_model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=1,
    )
    xgb_model.fit(x_train, y_train)
    xgb_val = _evaluate_tabular_classifier(
        xgb_model, x_val, y_val, class_names=ordered_classes
    )
    xgb_test = _evaluate_tabular_classifier(
        xgb_model, x_test, y_test, class_names=ordered_classes
    )

    importances = {
        fname: round(float(score), 4)
        for fname, score in zip(FEATURE_NAMES, xgb_model.feature_importances_)
    }

    summary: dict[str, Any] = {
        "feature_names": list(FEATURE_NAMES),
        "class_names": ordered_classes,
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "logistic_regression": {
            "val_metrics": logreg_val,
            "test_metrics": logreg_test,
        },
        "xgboost": {
            "val_metrics": xgb_val,
            "test_metrics": xgb_test,
            "feature_importances": importances,
        },
        "winner_by_test_macro_f1": (
            "xgboost"
            if (xgb_test["macro_f1"] or 0.0) >= (logreg_test["macro_f1"] or 0.0)
            else "logistic_regression"
        ),
    }

    xgb_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": xgb_model,
            "model_type": "xgboost",
            "class_names": ordered_classes,
            "feature_names": list(FEATURE_NAMES),
            "metrics": summary["xgboost"],
        },
        xgb_checkpoint_path,
    )

    logreg_ckpt.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": logreg_model,
            "model_type": "logistic_regression",
            "class_names": ordered_classes,
            "feature_names": list(FEATURE_NAMES),
            "metrics": summary["logistic_regression"],
        },
        logreg_ckpt,
    )

    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for training XGBoost vs. Logistic Regression decision models."""
    parser = argparse.ArgumentParser(
        description="Train and compare XGBoost vs. Logistic Regression verification classifiers."
    )
    parser.add_argument(
        "--cases-csv",
        type=Path,
        default=Path("datasets/processed/verification_cases.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/decision_engine_xgb.joblib"),
    )
    parser.add_argument("--logreg-checkpoint", type=Path, default=None)
    parser.add_argument("--comparison-output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train_decision_engine(
        cases_csv_path=args.cases_csv,
        xgb_checkpoint_path=args.checkpoint,
        logreg_checkpoint_path=args.logreg_checkpoint,
        comparison_output_path=args.comparison_output,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
