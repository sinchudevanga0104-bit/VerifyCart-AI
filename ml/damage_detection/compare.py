"""Model comparison utility for CNN baseline vs. YOLO damage localization."""

import argparse
import json
from pathlib import Path
from typing import Any


def compare_damage_models(
    *,
    cnn_metrics_path: Path,
    yolo_metrics_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compare observed metrics from CNN baseline and YOLO damage detector."""
    cnn_data = (
        json.loads(cnn_metrics_path.read_text(encoding="utf-8"))
        if cnn_metrics_path.exists()
        else None
    )
    yolo_data = (
        json.loads(yolo_metrics_path.read_text(encoding="utf-8"))
        if yolo_metrics_path.exists()
        else None
    )

    rows: list[dict[str, Any]] = []
    if cnn_data:
        test_m = cnn_data.get("test_metrics") or {}
        rows.append(
            {
                "model": f"CNN Baseline ({cnn_data.get('backbone', 'cnn')})",
                "supports_localization": False,
                "accuracy": test_m.get("accuracy"),
                "macro_f1": test_m.get("macro_f1"),
                "map50": None,
                "ms_per_image": test_m.get("ms_per_image"),
            }
        )

    if yolo_data:
        yolo_m = yolo_data.get("metrics") or {}
        rows.append(
            {
                "model": f"YOLO Detector ({yolo_data.get('base_model', 'yolo')})",
                "supports_localization": True,
                "accuracy": None,
                "macro_f1": None,
                "map50": yolo_m.get("map50"),
                "map50_95": yolo_m.get("map50_95"),
                "precision": yolo_m.get("precision"),
                "recall": yolo_m.get("recall"),
                "ms_per_image": yolo_m.get("ms_per_image"),
            }
        )

    comparison: dict[str, Any] = {
        "models_compared": len(rows),
        "comparison": rows,
        "recommended_runtime_model": (
            "yolo_detector"
            if yolo_data
            else "cnn_baseline"
            if cnn_data
            else "none_trained"
        ),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    return comparison


def main() -> None:
    """CLI entrypoint to compare saved CNN and YOLO damage metrics."""
    parser = argparse.ArgumentParser(
        description="Compare trained CNN damage baseline and YOLO damage detector."
    )
    parser.add_argument(
        "--cnn-metrics",
        type=Path,
        default=Path("models/damage_cnn_baseline_metrics.json"),
    )
    parser.add_argument(
        "--yolo-metrics",
        type=Path,
        default=Path("models/damage_yolo_metrics.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/damage_model_comparison.json"),
    )
    args = parser.parse_args()

    result = compare_damage_models(
        cnn_metrics_path=args.cnn_metrics,
        yolo_metrics_path=args.yolo_metrics,
        output_path=args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
