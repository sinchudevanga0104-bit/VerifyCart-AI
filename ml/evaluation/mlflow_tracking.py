"""MLflow experiment tracking and artifact/model versioning for Module 14."""

import hashlib
from pathlib import Path
from typing import Any
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def _sha256_short(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def _flatten_numeric_metrics(data: Any, prefix: str = "") -> dict[str, float]:
    metrics: dict[str, float] = {}
    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{prefix}_{key}" if prefix else str(key)
            # Sanitize MLflow metric key characters
            safe_key = "".join(
                ch if ch.isalnum() or ch in "_-. /" else "_" for ch in full_key
            )
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                metrics[safe_key] = float(value)
            elif isinstance(value, dict):
                metrics.update(_flatten_numeric_metrics(value, safe_key))
    return metrics


def default_mlflow_tracking_uri(base_dir: Path | None = None) -> str:
    """Return local SQLite tracking URI inside git-ignored mlruns/ directory."""
    runs_dir = (base_dir or Path("mlruns")).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{runs_dir / 'mlflow.db'}"


def _ensure_sqlite_parent_dir(tracking_uri: str) -> None:
    if tracking_uri.startswith("sqlite:///"):
        db_file = Path(tracking_uri.removeprefix("sqlite:///"))
        db_file.parent.mkdir(parents=True, exist_ok=True)


def log_benchmark_to_mlflow(
    benchmark: dict[str, Any],
    *,
    tracking_uri: str | None = None,
    experiment_name: str = "VerifyCart-AI-Evaluation",
    artifact_location: str | None = None,
    checkpoint_paths: dict[str, Path] | None = None,
    artifact_paths: list[Path] | None = None,
    register_models: bool = False,
) -> dict[str, Any]:
    """Log full cross-model benchmark and nested per-model runs into MLflow."""
    resolved_uri = tracking_uri or default_mlflow_tracking_uri()
    _ensure_sqlite_parent_dir(resolved_uri)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    existing_exp = client.get_experiment_by_name(experiment_name)
    if existing_exp is None and artifact_location is not None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)

    checkpoint_map = checkpoint_paths or {}
    logged_children: dict[str, dict[str, Any]] = {}

    with mlflow.start_run(run_name="VerifyCart-Benchmark-Suite") as parent_run:
        mlflow.set_tags(
            {
                "project": "VerifyCart AI",
                "module": "Module 14 - Model Evaluation & Research",
                "device_platform": str(benchmark.get("platform", "unknown")),
            }
        )
        mlflow.log_dict(benchmark, "benchmark_summary.json")

        for art_path in artifact_paths or []:
            if art_path.exists():
                mlflow.log_artifact(str(art_path), artifact_path="benchmark_artifacts")

        for model_key, model_payload in (benchmark.get("models") or {}).items():
            if not isinstance(model_payload, dict):
                continue

            with mlflow.start_run(run_name=model_key, nested=True) as child_run:
                status = str(model_payload.get("status", "unknown"))
                mlflow.set_tags(
                    {
                        "model_key": model_key,
                        "evaluation_status": status,
                    }
                )
                ckpt_path = checkpoint_map.get(model_key)
                if ckpt_path and ckpt_path.exists():
                    sha = _sha256_short(ckpt_path)
                    if sha:
                        mlflow.set_tag("checkpoint_sha256", sha)
                    mlflow.log_param("checkpoint_filename", ckpt_path.name)
                    mlflow.log_artifact(str(ckpt_path), artifact_path="model")

                for param_key in (
                    "backbone",
                    "clip_model_name",
                    "clip_pretrained",
                    "base_model",
                    "device",
                    "split",
                    "eval_split",
                    "calibrated_threshold",
                ):
                    if model_payload.get(param_key) is not None:
                        mlflow.log_param(param_key, str(model_payload[param_key]))

                numeric_metrics = _flatten_numeric_metrics(model_payload)
                if numeric_metrics:
                    # MLflow batch logging supports clean chunks
                    mlflow.log_metrics(numeric_metrics)

                mlflow.log_dict(model_payload, f"{model_key}_metrics.json")

                registered_version: str | None = None
                if (
                    register_models
                    and status == "evaluated"
                    and ckpt_path is not None
                    and ckpt_path.exists()
                ):
                    reg_name = f"verifycart-{model_key.replace('_', '-')}"
                    try:
                        client.create_registered_model(reg_name)
                    except MlflowException as exc:
                        if exc.error_code not in {"RESOURCE_ALREADY_EXISTS", "ALREADY_EXISTS"}:
                            raise
                    source_uri = f"{child_run.info.artifact_uri}/model/{ckpt_path.name}"
                    mv = client.create_model_version(
                        name=reg_name,
                        source=source_uri,
                        run_id=child_run.info.run_id,
                    )
                    registered_version = str(mv.version)

                logged_children[model_key] = {
                    "run_id": child_run.info.run_id,
                    "status": status,
                    "metric_count": len(numeric_metrics),
                    "registered_model_version": registered_version,
                }

        client = MlflowClient(tracking_uri=resolved_uri)
        exp = client.get_experiment_by_name(experiment_name)
        return {
            "tracking_uri": resolved_uri,
            "experiment_name": experiment_name,
            "experiment_id": exp.experiment_id if exp else None,
            "parent_run_id": parent_run.info.run_id,
            "child_runs": logged_children,
        }
