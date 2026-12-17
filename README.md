# VerifyCart AI

Intelligent end-to-end e-commerce delivery verification system designed to detect **product mismatches**, **visible physical damage**, and **missing package accessories** from order invoices, received-product photographs, and unboxing videos.

> **Repository:** [`sinchudevanga0104-bit/VerifyCart-AI`](https://github.com/sinchudevanga0104-bit/VerifyCart-AI)  
> **Status:** All **15 Modules** implemented — React + Tailwind UI, FastAPI + PostgreSQL backend, PaddleOCR invoice extraction, CNN recognition, OpenCLIP & Siamese product matching, CNN/YOLO damage localization, YOLO accessory checklist detection, OpenCV video analysis, XGBoost vs. Logistic Regression decision engine, Gemini grounded AI explanations/complaint/chat, PII-masked ReportLab PDF reports, MLflow benchmarking, and Docker/Vercel/Render deployment configs.

---

## System Architecture

```mermaid
flowchart LR
    UI["React.js + Tailwind CSS (Vercel / Nginx)"] --> API["FastAPI Backend + Auth / File Validation"]
    API --> OCR["PaddleOCR + Invoice Parser"]
    API --> CNN["PyTorch CNN Category Recognition"]
    API --> CLIP["OpenCLIP + Siamese Similarity"]
    API --> YOLO["YOLO Damage & Accessory Detection"]
    API --> VID["OpenCV Unboxing Video Analysis"]

    OCR --> DEC["XGBoost + Safety Rules Decision Engine"]
    CNN --> DEC
    CLIP --> DEC
    YOLO --> DEC
    VID --> DEC

    DEC --> DB[("PostgreSQL (SQLAlchemy 2.0)")]
    DEC --> GEM["Gemini Grounded Explanations & Complaint Drafts"]
    GEM --> PDF["ReportLab PII-Masked PDF Evidence Report"]
    PDF --> UI

    MLRUN["MLflow Tracking & Model Registry"] -. "Benchmarks & Versioning" .- CNN
    MLRUN -. "Stress & Unseen Metrics" .- CLIP
    MLRUN -. "Cross-Model F1 / mAP / FPR" .- DEC
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | React 19, Vite 6, Tailwind CSS v4, React Router, Lucide Icons |
| **Backend** | Python 3.12, FastAPI, Pydantic v2, PyJWT, Bcrypt |
| **Database** | PostgreSQL 16 (SQLAlchemy 2.0 + `psycopg[binary]`) |
| **OCR & Documents** | PaddleOCR, PaddlePaddle, PyPDFium2, ReportLab |
| **Computer Vision & DL** | PyTorch (Apple Silicon MPS / CPU), Torchvision, OpenCLIP, Ultralytics YOLO, OpenCV |
| **Decision & Tracking** | Scikit-learn, XGBoost, MLflow, Matplotlib |
| **Generative AI** | Google Gemini API (`google-genai`) with deterministic grounded fallback |
| **Testing & CI** | `pytest`, FastAPI `TestClient` (`httpx`), GitHub Actions |
| **Deployment** | Docker, Docker Compose, Nginx, Vercel, Render Blueprint (`render.yaml`) |

---

## Project Structure

```text
VerifyCart AI/
├── frontend/                   # React.js + Vite + Tailwind CSS client
│   ├── src/
│   │   ├── api/                # Bearer-authenticated Fetch wrapper (API + PDF + AI endpoints)
│   │   ├── components/         # Layout shell and status banners
│   │   ├── context/            # Shared verification state & API health context
│   │   ├── pages/              # Landing, Login, Register, Dashboard, Order Upload, Media Upload, Results, History, Report
│   │   └── utils/              # Client-side image/video MIME & size validation
│   ├── Dockerfile              # Multi-stage Vite build -> Nginx SPA server
│   ├── nginx.conf              # Nginx /api proxy & SPA routing fallback
│   ├── vercel.json             # Vercel SPA client-side route rewrites
│   └── .env.example
├── backend/
│   ├── main.py                 # FastAPI app, lifespan DB init, CORS, /api & root mounts
│   ├── config.py               # Environment config, DB URL normalization & secret validation
│   ├── database.py             # SQLAlchemy engine, session factory, init_db, DB health check
│   ├── models/                 # SQLAlchemy ORM tables (users, orders, product_images, verification_results, detected_defects, reports)
│   ├── routes/                 # health, auth, orders, verify, ai, reports & history routes
│   ├── services/               # auth, storage, verification pipeline, genai, pdf_report, system services
│   ├── schemas/                # Pydantic request/response contracts
│   └── Dockerfile              # Production Python 3.12 container image
├── ml/
│   ├── datasets/               # Deduplication, preprocessing, augmentation, 70/15/15 leak-free splits
│   ├── ocr/                    # PaddleOCR engine & structured invoice field parser
│   ├── product_recognition/    # PyTorch CNN training, unseen evaluation & inference
│   ├── product_matching/       # OpenCLIP similarity, threshold calibration & Siamese twin network
│   ├── damage_detection/       # CNN baseline, YOLO damage localizer, comparison & bounding boxes
│   ├── accessory_detection/    # YOLO accessory detector & checklist discrepancy matcher
│   ├── video_analysis/         # OpenCV interval frame sampling, blur/dHash filtering & tracking
│   ├── decision_engine/        # 8-feature extraction, XGBoost vs. Logistic Regression & safety rules
│   └── evaluation/             # FPR metrics, lighting/angle/unseen stress benchmarks, charts & MLflow logging
├── notebooks/
│   └── module14_model_evaluation.ipynb
├── docs/
│   ├── DATASETS.md             # Public benchmark links, custom capture targets & leak-free splitting CLI
│   ├── MODEL_EVALUATION.md     # Cross-model benchmark definitions, stress suite & MLflow guide
│   └── DEPLOYMENT.md           # Vercel, Render/Docker & Managed PostgreSQL deployment instructions
├── tests/                      # Automated pytest suite across Modules 1–15
├── .github/workflows/ci.yml    # GitHub Actions CI (frontend Vite build + pytest suite)
├── docker-compose.yml          # PostgreSQL + optional fullstack (backend + frontend) containers
├── render.yaml                 # Render Docker Web Service + Managed PostgreSQL Blueprint
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Implemented API Endpoints

All routes are exposed under `/api/*` (and documented in Swagger UI at `/docs`).

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Runtime & PostgreSQL connectivity health probe |
| `POST` | `/api/register` | Create user account & issue JWT bearer token |
| `POST` | `/api/login` | Authenticate credentials & return JWT bearer token |
| `POST` | `/api/orders/extract` | Run PaddleOCR on uploaded invoice/screenshot & extract fields |
| `PATCH` | `/api/orders/{order_id}` | Save user corrections to extracted order details & accessories |
| `POST` | `/api/verify/product` | Run full multimodal pipeline (CNN, CLIP, Damage, Accessories, Video, Decision Engine) |
| `POST` | `/api/verify/damage` | Standalone visible defect detection & bounding-box localization |
| `POST` | `/api/verify/accessories` | Standalone package accessory detection & checklist verification |
| `POST` | `/api/verify/video` | OpenCV unboxing video keyframe extraction & timeline summary |
| `POST` | `/api/ai/explain` | Grounded verification explanation (multilingual support, Gemini + deterministic fallback) |
| `POST` | `/api/ai/complaint` | Grounded, PII-masked seller complaint email draft |
| `POST` | `/api/ai/chat` | Context-grounded verification Q&A assistant |
| `GET` | `/api/history` | Retrieve private verification history for authenticated user |
| `GET` | `/api/reports/{report_id}` | Fetch private report JSON (`403` for non-owners) |
| `PATCH` | `/api/reports/{report_id}/review` | Save customer-reviewed summary & complaint edits (PII-masked) |
| `GET` | `/api/reports/{report_id}/pdf` | Download ReportLab A4 PDF evidence report with defect highlights & video frames |

---

## Datasets & Preparation

See [docs/DATASETS.md](docs/DATASETS.md) for benchmark links and custom photography protocol:
- **Public Benchmarks:** [Shopee Product Matching](https://www.kaggle.com/competitions/shopee-product-matching/data), [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), and [Google Research MAVE](https://github.com/google-research-datasets/MAVE).
- **Custom Prototype Targets:** Smartphones (`300`), Headphones (`300`), Chargers (`200`), Cables (`200`), Visibly Damaged Products (`200`).
- **Leak-Free Splitting:** `python -m ml.datasets.prepare_dataset` deduplicates exact/near-duplicate shots (SHA-256 + dHash) and keeps all images sharing the same `physical_item_id` in the same `70% / 15% / 15%` (`train` / `val` / `test`) split.

---

## Local Setup (macOS Apple Silicon M4 / Linux)

### 1. Environment Variables
```bash
cp .env.example .env
```

### 2. Python Virtual Environment & Dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Path Tip:** Always run tools with `python -m uvicorn ...` or `python -m pytest ...` inside the activated environment.

### 3. Start PostgreSQL (Optional for Local Dev)
```bash
docker compose up -d postgres
```

### 4. Start Backend & Frontend
```bash
# Terminal 1 (Backend)
source .venv/bin/activate
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 (Frontend)
cd frontend
npm install
npm run dev
```

- Frontend UI: `http://localhost:5173`
- Backend Swagger Docs: `http://127.0.0.1:8000/docs`

### 5. Run Evaluation Benchmark & MLflow UI
> **Honest Benchmarking Policy:** Only metrics observed directly from your trained checkpoints and held-out test split are logged; untrained models remain explicitly marked `not_trained` with no fabricated numbers. See [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

```bash
source .venv/bin/activate
python -m ml.evaluation.benchmark --manifest datasets/processed/manifest.csv --register-models
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000
```

### 6. Run Tests & Production Build
```bash
source .venv/bin/activate
python -m pytest -v

cd frontend
npm run build
```

---

## Cloud & Container Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for step-by-step instructions to deploy:
- **Frontend** on Vercel (`frontend/vercel.json`)
- **Backend + Managed PostgreSQL** via `render.yaml` (`backend/Dockerfile`)
- **Full-Stack Containerized Preview** via `docker compose --profile fullstack up --build -d`

---

## Security & Data Hygiene

- Never commit `.env` files, API keys, JWT secrets, or customer data (`.gitignore` excludes `.env`, `uploads/`, `datasets/raw|processed|annotations/`, `models/*`, `mlruns/`, `mlartifacts/`).
- Production configuration enforces non-placeholder `JWT_SECRET_KEY` values (`>= 32` chars) and supports PII masking across AI outputs and PDF evidence reports.
