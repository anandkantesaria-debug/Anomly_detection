# Item 1 — Containerization (Docker & Docker Compose)

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Containerization packages your Python runtime (`3.12`), exact system libraries, `uv.lock` package versions, and source code (`src/pronostia`) into a portable image. Instead of *"it works on my Windows machine,"* anyone can run training, inference, or the dashboard identically on Linux, macOS, GitHub Actions, or AWS Lambda.

**Resume Signal:** Shows you understand multi-stage builds, build-context hygiene (`.dockerignore` so you don't bake a 2.5 GB dataset into an image), and multi-service orchestration with `docker-compose.yml`.

---

## 2. How It Fits Into This Project
Right now, you run `uv run pronostia-train` and `uv run streamlit run app/dashboard.py` directly inside `.venv`. After Item 1:
- A single `Dockerfile` builds clean images for local development and serving.
- `docker-compose.yml` starts the Streamlit dashboard (`:8501`), and later the FastAPI server (`:8000`) and MLflow UI (`:5000`), sharing `./data` and `./models` via local volume mounts.

```mermaid
flowchart LR
  SRC["src/ + app/ + pyproject.toml + uv.lock"] -->|".dockerignore excludes data/raw & .venv"| BUILD["Docker Build (python:3.12-slim + uv)"]
  BUILD --> IMG["pronostia:runtime"]
  IMG -->|"Volume mount ./data & ./models"| DC["docker-compose.yml\nDashboard + API + MLflow"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `Dockerfile`**:
  - Base image: `python:3.12-slim`.
  - Copies `uv` binary cleanly from `ghcr.io/astral-sh/uv:latest`.
  - Installs locked dependencies (`uv sync --frozen --no-dev`) before copying `src/` and `app/` so Docker caches layers when you only edit code.
  - Exposes a `dev` stage (with test tools) and a `runtime` stage.
- **[NEW] `.dockerignore`**:
  - Excludes `.venv/`, `data/raw/`, `.git/`, `__pycache__/`, `*.parquet`, `mlruns/`.
  - Prevents Docker from sending ~2.5 GB of raw CSVs into the build daemon.
- **[NEW] `docker-compose.yml`**:
  - Defines local demo services with bind mounts (`./data:/app/data`, `./models:/app/models`) so re-training updates artifacts immediately without rebuilding images.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**. Everything runs on your laptop using Docker Desktop / Docker Engine.
- **Keep images small:** Never `COPY data/raw` inside the `Dockerfile`. Mount `data/` at runtime locally so the image stays lightweight and fast to rebuild.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 1 in the codebase)*

```powershell
# 1. Build the local runtime image
docker build -t pronostia:runtime --target runtime .

# 2. Verify pronostia imports inside the Linux container
docker run --rm pronostia:runtime uv run python -c "import pronostia, sklearn, scipy, streamlit; print('container ok')"

# 3. Start the local stack via Docker Compose
docker compose up --build
```

Open `http://localhost:8501` in your browser and confirm the Streamlit dashboard loads your `./data/processed/predictions.parquet` via the mounted volume.

---

## 6. Interview Talking Points
> *"I containerized the PRONOSTIA PHM project using a multi-stage Dockerfile backed by `uv.lock` for deterministic builds. I used `.dockerignore` to exclude the 2.5 GB raw vibration dataset and mounted volumes in Docker Compose so model weights and Parquet predictions stay decoupled from the container image."*
