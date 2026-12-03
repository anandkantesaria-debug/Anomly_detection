# Item 4 — Data & Pipeline Versioning with DVC (AWS S3 + Local Remote)

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Your raw PRONOSTIA dataset (`data/raw`) contains **38,848 CSVs (~2.5 GB)**, so `data/` and binary model checkpoints (`models/*.joblib`) must stay outside Git. **DVC (Data Version Control)** solves: *"Which exact raw dataset splits, hyperparameters (`params.yaml`), and feature matrix produced `bearing_phm_pipeline.joblib` at commit `abc123`?"*

**Resume Signal:** Demonstrates reproducible multi-stage ML pipelines (`dvc repro`), parameter-driven training (`params.yaml`), Git-tracked metric diffs (`dvc metrics show`), and cost-aware AWS S3 remote caching.

---

## 2. How It Fits Into This Project
We split training into a **2-stage DVC pipeline** (`dvc.yaml`) paired with `params.yaml`:

```mermaid
flowchart LR
  RAW["data/raw/{Learning_set,Full_Test_Set,Test_set}\n(38,848 acc_*.csv — tracked as deps)"] --> FE["Stage 1: extract_features\n(uv run pronostia-features)"]
  FE --> FEAT["data/processed/features.parquet\n(15.0 MB — DVC cached)"]
  FEAT --> TR["Stage 2: train\n(uv run pronostia-train --reuse-features)"]
  PARAMS["params.yaml\n(alert + model)"] --> TR
  TR --> PRED["data/processed/predictions.parquet\n(16.5 MB — DVC cached)"]
  TR --> MOD["models/bearing_phm_pipeline.joblib\n(2.2 MB — DVC cached)"]
  TR --> MET["models/metrics.json\n(Git-tracked metric)"]
```

- **Why 2 stages + `--reuse-features`:** Tuning `AlertConfig` thresholds or `ModelConfig` hyperparameters in `params.yaml` only re-runs Stage 2 (`train --reuse-features`), loading `features.parquet` in <1 second instead of re-parsing 38,848 CSVs.
- **Dual-Remote Configuration:**
  - Committed in `.dvc/config`: **`s3remote`** (`s3://pronostia-phm-dvc-store/artifacts`, `region = us-east-1`) as the default cloud remote.
  - Local override in gitignored `.dvc/config.local`: **`localstore`** (`../pronostia-dvc-storage`) so `dvc push`, `dvc pull`, and `dvc status -c` run 100% offline at `$0.00` until AWS S3 is provisioned in Item 8.

---

## 3. Files Created / Modified in This Step
- **[NEW] `.dvc/config`, `.dvc/.gitignore`, `.dvcignore`**: DVC configuration (`s3remote` default, `core.analytics = false`, `localstore` backup).
- **[NEW] `params.yaml`**: Centralizes `alert:` (`warning_hi`, `critical_hi`, `warning_rul_pct`, `critical_rul_pct`, `persistence`) and `model:` (`pca_components`, `iso_n_estimators`, `iso_contamination`, `hgb_*`, `random_state`).
- **[NEW] `dvc.yaml` & `dvc.lock`**: Defines and locks the `extract_features` and `train` stages with MD5 hashes.
- **[NEW] `models/.gitignore`** (and `git rm --cached models/bearing_phm_pipeline.joblib`): Moves the binary `.joblib` model out of Git history into DVC cache while keeping `models/metrics.json` in Git.
- **[MODIFY] `src/pronostia/features.py` & `pyproject.toml`**: Adds standalone `pronostia-features` CLI (`--raw-dir`, `--output`).
- **[MODIFY] `src/pronostia/model.py` & `src/pronostia/train.py`**: Adds `ModelConfig`, `load_params()`, `--params`, and `--reuse-features`.
- **[MODIFY] `app/dashboard.py`**: Adds `bootstrap_synthetic_demo()` fallback (`PRONOSTIA_AUTO_BOOTSTRAP=1`) so Render mobile demos self-initialize synthetic predictions if DVC artifacts aren't present on container boot.
- **[NEW] `tests/test_dvc.py`**: Tests `params.yaml` / `dvc.yaml` schema, custom `load_params()` overrides, and `--reuse-features` end-to-end.
- **[MODIFY] `.github/workflows/ci.yml`**: Validates `uv run dvc dag` and `uv run dvc metrics show` in CI.

---

## 4. Zero-Cost Strategy & S3 Free-Tier Safeguard
- **Avoiding the S3 2,000-PUT Free-Tier Trap:** AWS S3 Free Tier allows **5 GB storage** and **2,000 PUT requests/month**. Pushing all 38,848 individual raw CSVs in `data/raw` would consume ~19× your monthly free PUT quota on the first push.
- Instead, `dvc.yaml` tracks the three raw split folders as stage `deps:` (recording their directory hashes in `dvc.lock` and skipping `data/raw/.git`), while DVC caches and pushes **only the 3 compiled binary outputs**:
  - `data/processed/features.parquet` (~15.0 MB)
  - `data/processed/predictions.parquet` (~16.5 MB)
  - `models/bearing_phm_pipeline.joblib` (~2.2 MB)
  - **Total S3 footprint:** **~33.6 MB across 3 PUT requests** (<0.7% of the 5 GB limit, `$0.00`).

---

## 5. Step-by-Step Commands to Build, Run & Verify

```powershell
# 1. Inspect the pipeline DAG & status locally
uv run dvc dag
uv run dvc status

# 2. Reproduce training cleanly (skips extract_features when raw CSVs haven't changed)
uv run dvc repro

# 3. Inspect tracked metrics
uv run dvc metrics show

# 4. Push cached artifacts to localstore (offline $0)
uv run dvc push
uv run dvc status -c

# 5. Later, once Item 8 provisions the S3 bucket and AWS CLI credentials are set:
uv run dvc push -r s3remote
uv run dvc pull -r s3remote
```

---

## 6. Interview Talking Points
> *"To avoid committing 2.5 GB of vibration CSVs or hitting S3's 2,000-PUT free-tier cap with 38,848 raw files, I structured a 2-stage DVC pipeline (`extract_features` -> `train --reuse-features`) backed by `params.yaml`. Raw split hashes are locked in `dvc.lock`, while only the 33.6 MB of Parquet features, predictions, and serialized `BearingPHMPipeline` are pushed to S3—and hyperparameter changes retrain in seconds without re-parsing raw waveforms."*
