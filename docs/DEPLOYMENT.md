# VerifyCart AI — Cloud & Container Deployment Guide (Module 15)

This guide covers full-stack deployment using **Vercel** (frontend), a **Docker container service** (FastAPI + ML inference backend), and **Managed PostgreSQL**.

## 1. Hosting Memory & Cost Guidance

Because VerifyCart AI bundles deep-learning and vision libraries (`torch`, `torchvision`, `open-clip-torch`, `ultralytics`, `paddlepaddle`, `paddleocr`, `xgboost`, `opencv-python`), memory usage during concurrent inference is significantly higher than a CRUD API:

- **Minimum recommended backend container RAM:** `2 GB–4 GB` (512 MB free/hobby containers frequently OOM when loading OpenCLIP ViT-B/32 alongside PaddleOCR).
- **Storage for uploads & checkpoints:** Mount persistent volumes at `/app/uploads` and `/app/models`, or move image/video uploads to S3/R2 object storage before scaling to multiple container replicas.
- **Database:** Use any Managed PostgreSQL 16 provider (Render Postgres, Neon, Supabase, AWS RDS). VerifyCart AI automatically normalizes `postgres://` and `postgresql://` connection strings to `postgresql+psycopg://` via `backend/config.py`.

---

## 2. Option A: Production Cloud Split (Vercel + Render / Cloud Run)

### Step A1 — Deploy Managed PostgreSQL + FastAPI Backend (Render Blueprint)

1. Push the repository to GitHub (`https://github.com/sinchudevanga0104-bit/VerifyCart-AI`).
2. In Render, create a new **Blueprint** pointing to `render.yaml` at the repo root (or create a Docker Web Service referencing `backend/Dockerfile`).
3. Verify/configure environment variables on the backend service:
   - `APP_ENV=production`
   - `DEBUG=false`
   - `JWT_SECRET_KEY` (required: strong random value `>= 32` chars; `Settings.validate_and_normalize` refuses weak/placeholder secrets in production)
   - `DATABASE_URL` (linked to your Managed PostgreSQL instance)
   - `CORS_ORIGINS=["https://your-vercel-domain.vercel.app"]`
   - `GEMINI_API_KEY` (optional; deterministic grounded fallback runs automatically if omitted)
4. Verify live backend health at `https://<your-backend-domain>/health` and Swagger docs at `https://<your-backend-domain>/docs`.

### Step A2 — Deploy React Frontend (Vercel)

1. Import the GitHub repository in **Vercel**.
2. Set **Root Directory** to `frontend` (which contains `frontend/vercel.json` for client-side React Router rewrites).
3. Add Environment Variable in Vercel Project Settings:
   - `VITE_API_BASE_URL=https://<your-backend-domain>`
4. Trigger deployment (`vite build`).
5. Copy the resulting `.vercel.app` URL back into the backend's `CORS_ORIGINS` env var.

---

## 3. Option B: Full-Stack Containerized Local / VM Run (Docker Compose)

To start **only PostgreSQL** for local backend development:

```bash
docker compose up -d postgres
```

To build and launch **PostgreSQL + FastAPI Backend + Nginx Frontend** together:

```bash
docker compose --profile fullstack up --build -d
```

- Frontend: `http://localhost:3000` (Nginx proxies `/api/*` directly to `backend:8000`)
- Backend API / Docs: `http://127.0.0.1:8000/docs`
