# Item 2 — FastAPI Inference Microservice

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Currently, `app/dashboard.py` directly reads pre-computed `data/processed/predictions.parquet`. In real MLOps systems, **model inference lives behind an HTTP/REST service** separate from the frontend UI. Item 2 creates a FastAPI microservice (`src/pronostia/api.py`) that loads `models/bearing_phm_pipeline.joblib` once at startup and serves predictions over JSON.

**Resume Signal:** Demonstrates service-oriented ML architecture, strict request/response schema validation with Pydantic, clean separation between signal-processing inference and UI presentation, and readiness for serverless/container deployment.

---

## 2. How It Fits Into This Project
Instead of Streamlit being coupled to local Parquet files:
- **FastAPI (`src/pronostia/api.py`)** exposes:
  - `GET /health` — returns model status, expected feature count, and alert thresholds.
  - `POST /predict/features` — accepts pre-computed feature rows for a bearing and runs `BearingPHMPipeline.predict_bearing()`.
  - `POST /predict/snapshot` — accepts raw 25.6 kHz horizontal & vertical acceleration arrays (or an uploaded `acc_*.csv`), extracts time/Welch PSD/Hilbert features via `extract_axis_features()`, and returns `{health_index, pred_rul_pct, pred_rul_min, alert_state, failure_flag}`.
- **Streamlit (`app/dashboard.py`)** gains an optional **"Live API Mode"** toggle (`API_URL` env var) so during a demo you can click a snapshot and watch the dashboard call the API in real time and render the JSON response + round-trip latency.

```mermaid
flowchart LR
  UI["Streamlit Dashboard\n(Local or Render)"] -->|"POST /predict/snapshot\n(25.6 kHz waveform)"| API["FastAPI Service\nsrc/pronostia/api.py"]
  API --> FE["extract_axis_features()\n(src/pronostia/features.py)"]
  FE --> MOD["BearingPHMPipeline\n(models/bearing_phm_pipeline.joblib)"]
  MOD -->|"JSON: health_index, pred_rul_min, alert_state"| UI
```

---

## 3. Files Created / Modified in This Step
- **[MODIFY] `pyproject.toml`**:
  - Adds `fastapi`, `uvicorn[standard]`, `pydantic`, and `httpx` (plus optional dependency groups).
- **[NEW] `src/pronostia/api.py`**:
  - Loads `MODEL_PATH` (`models/bearing_phm_pipeline.joblib` by default) via FastAPI lifespan/singleton cache.
  - Defines Pydantic schemas (`SnapshotRequest`, `FeatureBatchRequest`, `PredictionResponse`, `HealthResponse`).
  - Returns clean `422` validation errors on malformed payloads and `503` if model artifacts haven't been trained yet.
- **[MODIFY] `app/dashboard.py`**:
  - Adds a sidebar input/toggle for `API_URL` (e.g., `http://localhost:8000` or later the AWS Lambda URL) to score the currently selected snapshot live against the API.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**. Runs locally via `uvicorn` or Docker Compose, and works smoothly on Render's free web service tier or AWS Lambda Always Free (Item 6).
- Uses the exact same Python feature extraction (`features.py`) and model (`model.py`), so there is **zero training-serving skew**.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 2)*

```powershell
# 1. Start the FastAPI server locally
uv run uvicorn pronostia.api:app --reload --port 8000

# 2. Check health endpoint
curl http://localhost:8000/health

# 3. Interactive Swagger docs (great for demos!)
# Open http://localhost:8000/docs in your browser

# 4. Run Streamlit and test Live API Mode pointing to http://localhost:8000
uv run streamlit run app/dashboard.py
```

---

## 6. Interview Talking Points
> *"I decoupled inference from the Streamlit frontend by building a FastAPI microservice with Pydantic validation. It reuses the exact Welch PSD and Hilbert envelope feature extractor from training to eliminate training-serving skew, and exposes `/health` and `/predict/snapshot` endpoints that the dashboard can query live."*
