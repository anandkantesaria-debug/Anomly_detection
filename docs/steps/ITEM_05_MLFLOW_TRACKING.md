# Item 5 — Experiment Tracking & Model Registry with MLflow

## 1. What This Item Does & Why It Matters for Your MLOps Resume
When you tune `HistGradientBoostingRegressor` depth, EWMA span, or `AlertConfig` thresholds (`warning_hi=0.35`, `critical_hi=0.70`, `persistence=3`), overwriting `models/metrics.json` destroys your experiment history. **MLflow** records every training run side-by-side — hyperparameters, `rul_pct_mae`, `rul_min_mae`, per-bearing warning lead times, and the serialized model — and provides a **Model Registry** (`Staging` → `Production`).

**Resume Signal:** MLflow is the single most requested experiment-tracking & model-registry tool in MLOps job descriptions.

---

## 2. How It Fits Into This Project
`src/pronostia/train.py` stays clean and lightweight while delegating experiment logging to a dedicated helper `src/pronostia/tracking.py`:
1. `pronostia-train --track-mlflow` fits `BearingPHMPipeline` and computes `evaluate_predictions()`.
2. `tracking.py` logs:
   - **Parameters:** `hi_pca_components=3`, `iso_contamination=0.05`, `hgb_max_depth=5`, `hgb_learning_rate=0.05`, `hgb_max_iter=250`, `warning_hi=0.35`, `critical_hi=0.70`, `persistence=3`, `train_bearings_count`, `test_bearings_count`.
   - **Overall Metrics:** `rul_pct_mae`, `rul_pct_rmse`, `rul_min_mae`.
   - **Per-Bearing Metrics:** e.g., `Bearing1_3_warning_lead_min`, `Bearing1_3_critical_lead_min`.
   - **Artifacts & Registry:** logs `models/bearing_phm_pipeline.joblib` + `models/metrics.json` and registers a new version under `pronostia-bearing-phm`.

```mermaid
flowchart LR
  TR["pronostia-train --track-mlflow"] --> PIPE["BearingPHMPipeline.fit() + evaluate_predictions()"]
  PIPE --> MLT["src/pronostia/tracking.py"]
  MLT -->|"Metrics + Params + Model Version"| DB[("Local SQLite: mlflow.db\n+ ./mlruns")]
  DB --> UI["MLflow UI\nhttp://localhost:5000"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `src/pronostia/tracking.py`**:
  - Configures `mlflow.set_tracking_uri("sqlite:///mlflow.db")` (or reads `MLFLOW_TRACKING_URI` env var).
  - Implements `log_training_run(pipeline, metrics, model_path, metrics_path, train_df, test_df, register_model=True)`.
- **[MODIFY] `src/pronostia/train.py`**:
  - Adds `--track-mlflow` CLI flag (and optional `--mlflow-uri`) so MLflow tracking is modular and non-intrusive.
- **[MODIFY] `.gitignore`**:
  - Adds `mlflow.db` and `mlruns/` so local experiment databases stay out of Git.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**.
  - Instead of hosting an AWS EC2 + RDS PostgreSQL MLflow server (~$30–50/month), run MLflow locally against **SQLite (`sqlite:///mlflow.db`)** + `./mlruns`.
  - If you ever want a shareable cloud MLflow URL for free, **DagsHub** includes a free hosted MLflow tracking server (`MLFLOW_TRACKING_URI=https://dagshub.com/...`) at `$0.00`.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 5)*

```powershell
# 1. Run training with MLflow tracking enabled
uv run pronostia-train --track-mlflow

# 2. Launch the local MLflow UI (in a second terminal or Docker Compose)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# 3. Open http://localhost:5000 in your browser
# Inspect Experiments -> pronostia-phm -> compare runs & Model Registry -> pronostia-bearing-phm
```

---

## 6. Interview Talking Points
> *"I integrated MLflow backed by SQLite for zero-cost experiment tracking and model registry. Every `pronostia-train` run logs AlertConfig hysteresis parameters, HistGradientBoosting hyperparameters, overall RUL MAE/RMSE, and per-bearing early-warning lead times, registering versioned artifacts under `pronostia-bearing-phm`."*
