# Item 2 — FastAPI Inference Microservice

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Currently, `app/dashboard.py` directly reads pre-computed `data/processed/predictions.parquet`. In real MLOps systems, **model inference lives behind an HTTP/REST service** separate from the frontend UI. Item 2 creates a FastAPI microservice (`src/pronostia/api.py`) that loads `models/bearing_phm_pipeline.joblib` once at startup and serves predictions over JSON.

**Resume Signal:** Demonstrates service-oriented ML architecture, strict request/response schema validation with Pydantic, clean separation between signal-processing inference and UI presentation, and readiness for serverless/container deployment.

---

## 2. How It Fits Into This Project
Because the PHM model relies on trajectory history (EWMA, rolling slope, baseline ratios, and 3-snapshot alert hysteresis), the FastAPI service (`src/pronostia/api.py`) supports **two complementary scoring paths**:
1. **Stateless Batch-Identical Path (`POST /predict/features`)**: Accepts pre-extracted feature rows from snapshot `0` up to the current snapshot, runs `BearingPHMPipeline.predict_bearing()`, and returns the latest prediction (plus optional full trajectory). This is what `app/dashboard.py` calls—its output matches `predictions.parquet` down to floating-point precision (`< 1e-6`).
2. **Stateful Streaming Snapshot Path (`POST /predict/snapshot` & `POST /predict/snapshot/csv`)**: Maintains an in-memory per-`bearing_id` session (`GET /sessions`, `DELETE /sessions/{bearing_id}`). Each call appends one raw 25.6 kHz snapshot (JSON arrays or uploaded `,`/`;`-delimited `acc_*.csv`), extracts dual-axis features via `snapshot_feature_row()`, recomputes trend features across the session history via `add_trend_features()`, and returns the latest `{health_index, pred_rul_pct, pred_rul_min, alert_state, failure_flag}` plus `h_rms`, `v_rms`, `h_kurtosis`.
   - *Demo caveat:* Sessions are stored in-memory (fine for a single-process demo, not multi-worker production), and because the `*_rel` baseline median uses the first 10% of snapshots seen *so far* in the session, early session predictions match the full-trajectory batch output only approximately until enough run-in snapshots accumulate.

- **Service Discovery & Health (`GET /`, `GET /health`)**: `/health` reports `status` (`"ok"` or `"model_missing"`), `model_loaded`, `model_version`, `n_feature_cols`, and `alert_thresholds` (returning HTTP `200` even when the model is missing).
- **Environment Configuration**:
  - `PORT` (default `8000`, honoring Render's dynamic port assignment)
  - `PRONOSTIA_MODEL_PATH` (default `models/bearing_phm_pipeline.joblib`)
  - `API_URL` (used by `app/dashboard.py`; on **Render**, set `API_URL` to your deployed AWS Lambda Function URL once Item 6/8 is live)
- **Streamlit (`app/dashboard.py`)** includes a **"Live API Scoring"** sidebar toggle that posts the current bearing's feature prefix to `POST /predict/features` and displays latency plus a live batch-parity check.

```mermaid
flowchart LR
  UI["Streamlit Dashboard\n(Local or Render via API_URL)"] -->|"POST /predict/features\n(batch-identical parity)"| API["FastAPI Service\nsrc/pronostia/api.py"]
  EDGE["Sensor / CSV Client"] -->|"POST /predict/snapshot or /csv\n(in-memory session)"| API
  API --> FE["parse_snapshot_text / snapshot_feature_row / add_trend_features\n(src/pronostia/features.py)"]
  FE --> MOD["BearingPHMPipeline\n(models/bearing_phm_pipeline.joblib)"]
  MOD -->|"JSON: health_index, pred_rul_min, alert_state"| UI
```

---

## 3. Files Created / Modified in This Step
- **[MODIFY] `pyproject.toml`**:
  - Adds `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `python-multipart>=0.0.9`, and `httpx>=0.27`, plus the `pronostia-api = "pronostia.api:run"` CLI entry point.
- **[MODIFY] `src/pronostia/features.py`**:
  - Extracts `add_trend_features()`, `snapshot_feature_row()`, and `parse_snapshot_text()` so training and live API inference share identical signal processing.
- **[NEW] `src/pronostia/api.py`**:
  - Thread-safe lazy model loader (`get_model()`, `reset_model_cache()`), in-memory session store (`_sessions`), Pydantic schemas (`HealthResponse`, `FeatureBatchRequest`, `FeatureBatchResponse`, `SnapshotRequest`, `SnapshotResponse`, `PredictionRow`), and endpoints (`GET /`, `GET /health`, `POST /predict/features`, `POST /predict/snapshot`, `POST /predict/snapshot/csv`, `GET /sessions`, `DELETE /sessions/{bearing_id}`).
- **[MODIFY] `app/dashboard.py`**:
  - Adds the sidebar `API URL` input (`API_URL` env var) and `Score current snapshot via API` toggle, rendering API latency and batch parity check.
- **[MODIFY] `docker-compose.yml`**:
  - Adds the `api` service on port `8000` and wires `API_URL=http://api:8000` into `dashboard`.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**. Runs locally via `uvicorn` or Docker Compose, and works smoothly on Render's free web service tier or AWS Lambda Always Free (Item 6).
- Uses the exact same Python feature extraction (`features.py`) and model (`model.py`), so there is **zero training-serving skew**.

---

## 5. Step-by-Step Commands to Build, Run & Verify

```powershell
# 1. Start the FastAPI server locally (honors PORT and PRONOSTIA_MODEL_PATH env vars)
uv run pronostia-api

# 2. Check health endpoint
curl.exe http://localhost:8000/health

# 3. Upload a raw PRONOSTIA CSV snapshot to the stateful session endpoint
curl.exe -F bearing_id=b13 -F condition=1 -F file=@data/raw/Full_Test_Set/Bearing1_3/acc_00001.csv http://localhost:8000/predict/snapshot/csv

# 4. Interactive Swagger docs (great for demos!)
# Open http://localhost:8000/docs in your browser

# 5. Run Streamlit and enable "Score current snapshot via API" with API URL http://localhost:8000
uv run streamlit run app/dashboard.py
```

---

## 6. Interview Talking Points
> *"I decoupled inference from the Streamlit frontend by building a FastAPI microservice with Pydantic validation. It reuses the exact Welch PSD and Hilbert envelope feature extractor from training to eliminate training-serving skew, and exposes `/health` and `/predict/snapshot` endpoints that the dashboard can query live."*
