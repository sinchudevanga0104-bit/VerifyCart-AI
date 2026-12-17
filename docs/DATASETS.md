# VerifyCart AI — Dataset Collection & Preparation Guide (Module 4)

All raw datasets, processed image splits, and annotations stay strictly local under `datasets/` and are excluded from Git via `.gitignore`.

---

## 1. Public Benchmark Datasets

### A. Shopee Product Matching (Product Similarity — Module 7)
- **Source:** https://www.kaggle.com/competitions/shopee-product-matching/data
- **Purpose:** Product image & text pairing (`label_group`) for CLIP fine-tuning and Siamese product-matching evaluation.
- **Setup:**
  1. Accept the competition rules on Kaggle and download your API token (`~/.kaggle/kaggle.json` with `chmod 600 ~/.kaggle/kaggle.json`).
  2. Install Kaggle CLI inside `.venv` when ready to download:
     ```bash
     source .venv/bin/activate
     pip install kaggle
     kaggle competitions download -c shopee-product-matching -p datasets/raw/shopee
     unzip datasets/raw/shopee/shopee-product-matching.zip -d datasets/raw/shopee
     ```

### B. MVTec AD (Visible Damage Detection — Module 8)
- **Source:** https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- **Purpose:** Industrial anomaly and surface-defect baselines (scratches, dents, cracks, surface contamination) with pixel/region defect masks.
- **Setup:** Download from the official MVTec website after reviewing license terms and extract into `datasets/raw/mvtec_ad/`.

### C. MAVE (Multi-Source Attribute Value Extraction — Module 5 / 7)
- **Source:** https://github.com/google-research-datasets/MAVE
- **Purpose:** E-commerce product titles, brands, colours, and structured product attributes for order OCR normalization and text-matching benchmarks.
- **Setup:** Download or clone into `datasets/raw/mave/`.

---

## 2. Custom Home-Captured Dataset (Target: 1,200 Images)

These counts are **initial collection targets**, not guaranteed sufficient sample sizes. Start with a smaller prototype set (e.g., 30–50 images per class) to validate the training pipeline before scaling.

| Category Folder | Initial Target | Capture Notes |
| :--- | :---: | :--- |
| `datasets/raw/smartphones/<item_id>/` | 300 | Front, back, edges, box label, varied lighting & angles |
| `datasets/raw/headphones/<item_id>/` | 300 | Over-ear/in-ear, folded/unfolded, charging case, varied backgrounds |
| `datasets/raw/chargers/<item_id>/` | 200 | Wall adapters, port side, label/wattage text visible |
| `datasets/raw/cables/<item_id>/` | 200 | Coiled/uncoiled USB-C / Lightning cables, connector tips |
| `datasets/raw/damaged_products/<item_id>/` | 200 | Visible cracks, scratches, dents (including controlled damaged test props) |

### Preventing Data Leakage (Critical Rule)
Always group photographs of the **same physical product** in its own subfolder `<item_id>` — for example:
- `datasets/raw/smartphones/iphone13_blue_unit1/front.jpg`
- `datasets/raw/smartphones/iphone13_blue_unit1/angled_dim.jpg`

The splitting pipeline keeps every photo sharing the same `<item_id>` together inside one split (`train`, `val`, or `test`) so evaluation reflects generalization to **unseen physical products**.

---

## 3. Running Preprocessing, Deduplication & Leak-Free Splitting

Once images are placed in `datasets/raw/<category>/<item_id>/`:

```bash
source .venv/bin/activate
python -m ml.datasets.prepare_dataset \
  --raw-dir datasets/raw \
  --output-dir datasets/processed \
  --annotations-dir datasets/annotations \
  --image-size 224 \
  --augment-train 2
```

Outputs generated locally (all gitignored):
- `datasets/processed/{train,val,test}/<category>/...` — Resized RGB images (`70% / 15% / 15%` grouped split, with augmentations applied **only** to `train/`).
- `datasets/processed/manifest.csv` — Complete image metadata, split assignments, SHA-256 & perceptual hashes.
- `datasets/processed/dataset_report.json` — Observed image counts vs. Module 4 targets, duplicate removal stats, and split integrity verification.
- `datasets/annotations/data.yaml` — YOLO dataset configuration for Modules 6, 8, and 9.
