"""Production decision predictor combining XGBoost probabilities and validation rules."""

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import joblib
import numpy as np

from ml.decision_engine.features import DecisionFeatures, FEATURE_NAMES


@dataclass(frozen=True)
class DecisionPrediction:
    """Final verification decision output from XGBoost + validation rules."""

    status: str  # "predicted" | "model_not_trained"
    decision: str
    confidence: float | None
    probabilities: dict[str, float]
    features: dict[str, float]
    applied_rules: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision output."""
        return asdict(self)


@lru_cache(maxsize=2)
def _load_decision_bundle(resolved_path: str, mtime_ns: int) -> dict[str, Any]:
    del mtime_ns
    return joblib.load(resolved_path)


def _predict_probabilities_direct(
    feature_vector: np.ndarray,
    checkpoint_path: Path,
) -> dict[str, float]:
    stat = checkpoint_path.stat()
    bundle = _load_decision_bundle(str(checkpoint_path.resolve()), stat.st_mtime_ns)
    model = bundle["model"]
    class_names: list[str] = list(bundle["class_names"])
    probs_arr = model.predict_proba(feature_vector.reshape(1, -1))[0]
    return {
        cls_name: round(float(prob), 4)
        for cls_name, prob in zip(class_names, probs_arr)
    }


def _predict_probabilities_isolated(
    features: DecisionFeatures,
    checkpoint_path: Path,
) -> dict[str, float]:
    """Isolate XGBoost inference on macOS when PyTorch is loaded in-process."""
    if sys.platform == "darwin" and "torch" in sys.modules:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.decision_engine.predictor",
                "--checkpoint",
                str(checkpoint_path),
                "--features-json",
                json.dumps(features.to_dict()),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(completed.stdout.strip())

    return _predict_probabilities_direct(features.to_array(), checkpoint_path)


def predict_verification_decision(
    features: DecisionFeatures,
    *,
    checkpoint_path: Path,
    upstream_models_ready: bool = True,
    min_image_quality: float = 0.15,
) -> DecisionPrediction:
    """Predict final verification status from 8 signals using XGBoost + safety rules."""
    feature_dict = features.to_dict()
    if not checkpoint_path.exists():
        return DecisionPrediction(
            status="model_not_trained",
            decision="pending_inference",
            confidence=None,
            probabilities={},
            features=feature_dict,
            applied_rules=[],
            message=(
                "XGBoost decision engine checkpoint not found. Train it with "
                "`python -m ml.decision_engine.train` using labelled verification cases."
            ),
        )

    probabilities = _predict_probabilities_isolated(features, checkpoint_path)
    decision, confidence = max(probabilities.items(), key=lambda item: item[1])
    applied_rules: list[str] = []

    if features.image_quality < min_image_quality:
        decision = "Insufficient evidence"
        applied_rules.append(
            f"low_image_quality_guard (quality={features.image_quality:.2f} < {min_image_quality:.2f})"
        )
    elif not upstream_models_ready:
        decision = "Insufficient evidence"
        applied_rules.append(
            "incomplete_upstream_models_guard (vision/matching models not all trained)"
        )
    elif features.damage_detection_confidence >= 0.70 and decision == "Product matched":
        decision = "Visible damage suspected"
        applied_rules.append(
            f"high_damage_override (damage_conf={features.damage_detection_confidence:.2f})"
        )

    return DecisionPrediction(
        status="predicted",
        decision=decision,
        confidence=confidence,
        probabilities=probabilities,
        features=feature_dict,
        applied_rules=applied_rules,
        message=f"Decision engine verdict: {decision} (model confidence {confidence * 100:.1f}%).",
    )


def main() -> None:
    """CLI helper emitting JSON class probabilities for an 8-feature vector."""
    parser = argparse.ArgumentParser(description="Score an 8-feature decision vector.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features-json", type=str, required=True)
    args = parser.parse_args()

    payload = json.loads(args.features_json)
    vector = np.array([float(payload[name]) for name in FEATURE_NAMES], dtype=np.float32)
    probs = _predict_probabilities_direct(vector, args.checkpoint)
    print(json.dumps(probs))


if __name__ == "__main__":
    main()
