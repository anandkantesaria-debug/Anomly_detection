# Item 9 — Production Monitoring, Prediction Logging & Data Drift Detection

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Deploying a model is only half of MLOps — the second half is **observing it after deployment**. When vibration distributions shift (due to a new operating load, sensor miscalibration, or mounting change), silent model degradation occurs. **Item 9 adds:**
1. **Prediction & Telemetry Logging (`src/pronostia/monitoring.py`)**: Records every `/predict` output (`health_index`, `pred_rul_min`, `alert_state`, key features `h_rms`, `v_rms`, `h_kurtosis`, latency) to DynamoDB (in AWS) or local `data/monitoring/predictions_log.jsonl` (offline).
2. **Statistical Data Drift Detection (`src/pronostia/drift.py`)**: Compares live/recent inference feature distributions against the `Learning_set` training reference using two-sample **Kolmogorov–Smirnov (KS) tests** and **Population Stability Index (PSI)** across `HI_DRIVER_COLS` and Welch PSD bands, writing a clear drift report (`reports/drift_report.json` / `.html`).

**Resume Signal:** *"Production monitoring + data drift detection (KS test / PSI / Evidently)"* closes the MLOps feedback loop and shows you know how to detect covariate shift before bad RUL predictions cause unscheduled downtime.

---

## 2. How It Fits Into This Project
```mermaid
flowchart LR
  API["FastAPI / Lambda Inference"] -->|"Logs prediction + features"| MON["src/pronostia/monitoring.py"]
  MON -->|"AWS mode"| DDB[("DynamoDB: pronostia_predictions")]
  MON -->|"Local demo mode"| JSONL[("data/monitoring/predictions_log.jsonl")]
  DDB --> DRIFT["src/pronostia/drift.py\n(KS Test + PSI vs Learning_set)"]
  JSONL --> DRIFT
  REF["data/processed/features.parquet\n(Learning_set reference)"] --> DRIFT
  DRIFT --> REP["reports/drift_report.json\n(+ drifted feature flags)"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `src/pronostia/monitoring.py`**:
  - Implements `log_prediction(record: dict)` with non-blocking try/except so monitoring never crashes an inference request.
  - Supports two backends controlled by `PREDICTION_LOG_BACKEND`:
    - `local` (default, `$0`): appends structured JSON lines to `data/monitoring/predictions_log.jsonl`.
    - `dynamodb`: writes to `DDB_TABLE_NAME` via `boto3` (AWS Lambda Always Free).
- **[MODIFY] `src/pronostia/api.py`**:
  - Calls `log_prediction()` on every `/predict/snapshot` and `/predict/features` call, and exposes `GET /monitoring/recent` so the dashboard can show recent live predictions!
- **[NEW] `src/pronostia/drift.py`**:
  - Loads reference distributions from `data/processed/features.parquet` (`split == "Learning_set"`).
  - Loads recent inference logs (from DynamoDB or local JSONL).
  - Runs `scipy.stats.ks_2samp` (`p_value < 0.01` → drift flagged) and PSI (`> 0.2` → significant shift) on key vibration features (`h_rms`, `v_rms`, `h_kurtosis`, `v_kurtosis`, `h_env_rms`, `v_env_rms`, PSD band ratios).
  - Writes `reports/drift_report.json` and prints a summary table in the terminal (plus optional Evidently HTML export).

---

## 4. Zero-Cost Strategy for This Step
- **Local Mode (`$0.00`):** Works completely offline with `predictions_log.jsonl` and `scipy.stats.ks_2samp` (using `scipy`, which is already installed!).
- **AWS Mode (`$0.00`):**
  - **DynamoDB:** Always Free up to `25 GB` storage + `25 WCU / 25 RCU` (~200M requests/month).
  - **CloudWatch Logs & Default Metrics:** Lambda invocations, duration, errors, and throttles are **automatically free** in CloudWatch Metrics; 7-day log retention keeps log ingestion tiny (<5 GB Always Free).
  - **Scheduled Drift Checks:** Run `uv run python -m pronostia.drift` manually during demos, or via a weekly GitHub Actions cron workflow (`$0.00`) instead of paying for a running AWS server.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 9)*

```powershell
# 1. Start the API and send 20+ snapshots from Bearing1_3 (healthy -> degraded)
uv run uvicorn pronostia.api:app --port 8000
uv run python -m pronostia.drift --simulate-stream 30

# 2. Inspect locally logged predictions
Get-Content data/monitoring/predictions_log.jsonl -Tail 5

# 3. Run drift analysis comparing recent snapshots against Learning_set
uv run python -m pronostia.drift --output reports/drift_report.json

# 4. View drift report summary
Get-Content reports/drift_report.json
```

---

## 6. Interview Talking Points
> *"To close the MLOps loop, I added non-blocking telemetry logging to DynamoDB (with a local JSONL fallback for offline testing) and built a statistical drift detector using two-sample Kolmogorov–Smirnov tests and PSI. Comparing live incoming vibration snapshots against the Learning_set baseline automatically flags covariate shift in RMS, kurtosis, and Hilbert envelope bands before RUL predictions silently degrade."*
