# Model Evaluation & Experiment Tracking Guide (Module 14)

VerifyCart AI benchmarks multiple candidate architectures per task rather than relying on a single pretrained checkpoint.

## 1. Models & Evaluation Metrics

| Model | Task | Primary Metrics | Robustness & Operational Metrics |
| :--- | :--- | :--- | :--- |
| **CNN** (`ml/product_recognition/`) | Product classification | Accuracy, Macro & Weighted F1 | Macro/per-class FPR, `ms/image`, poor lighting, camera angles, unseen items |
| **CLIP** (`ml/product_matching/train.py`) | Product similarity | Precision, Recall, Binary F1, ROC-AUC | Binary FPR, calibrated threshold, `ms/pair`, lighting & angle stress tests |
| **Siamese Network** (`ml/product_matching/siamese.py`) | Product matching baseline | Precision, Recall, Binary F1, ROC-AUC | Binary FPR, calibrated threshold, `ms/pair`, lighting & angle stress tests |
| **YOLO** (`ml/damage_detection/`, `ml/accessory_detection/`) | Object & damage detection | mAP@0.5, mAP@0.5:0.95, Precision, Recall | Inference latency (`ms/image`), comparison against CNN damage baseline |
| **Logistic Regression** (`ml/decision_engine/train.py`) | Verification classification baseline | Macro & Weighted F1, Accuracy | Macro & per-class FPR, `ms/sample` |
| **XGBoost** (`ml/decision_engine/train.py`) | Combined 8-feature verification | Macro & Weighted F1, Accuracy | Macro & per-class FPR, `ms/sample`, feature importances |

## 2. Stress Evaluation Methodology (`ml/evaluation/stress.py`)

1. **False Positive Rate (FPR):**
   - Binary matching: $\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$ at the validation-calibrated decision threshold.
   - Multiclass models: one-vs-rest FPR per class averaged into `macro_fpr` via `compute_multiclass_fpr`.
2. **Poor Lighting (`apply_poor_lighting`):** Brightness scaled to `0.35`, contrast `0.65`, plus deterministic zero-mean Gaussian sensor noise (`std = 8.0`).
3. **Different Camera Angles (`apply_camera_angle`):** Alternating $\pm 22^\circ$ affine rotation followed by keystone perspective warp (`cv2.warpPerspective`).
4. **Unseen Product Models (`summarize_unseen_test_coverage`):** Enforces zero overlap of `physical_item_id` between `train` and `test` splits (Module 4 group-aware splitting) and evaluates strictly held-out test instances.
5. **Inference Latency:** Measured cleanly with `time.perf_counter()` and `torch.mps.synchronize()` when executing on Apple Silicon MPS.

## 3. Running Training & Full MLflow Benchmarks

> Always invoke Python commands via `python -m ...` inside the activated `.venv`. Never report or commit fabricated metric values.

```bash
# 1. Train & compare Logistic Regression vs. XGBoost decision models
python -m ml.decision_engine.train --cases-csv datasets/processed/verification_cases.csv

# 2. Train Siamese product matcher baseline for comparison against CLIP
python -m ml.product_matching.siamese --manifest datasets/processed/manifest.csv --epochs 6

# 3. Run full cross-model evaluation, stress suite, charts, and MLflow logging + model versioning
python -m ml.evaluation.benchmark \
  --manifest datasets/processed/manifest.csv \
  --models-dir models \
  --output-dir models/evaluation \
  --register-models
```

## 4. Viewing MLflow Experiments & Registered Model Versions

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

Generated charts (`model_comparison.png`, `stress_robustness.png`, `latency_and_fpr.png`), `evaluation_report.md`, `evaluation_benchmark.json`, and checkpoint SHA-256 tags are logged under the `VerifyCart-AI-Evaluation` experiment.
