# PRONOSTIA / FEMTO-ST Bearing Failure Monitor

An end-to-end industrial Prognostics & Health Management (PHM) project built for the **PRONOSTIA (IEEE PHM 2012)** bearing vibration dataset.

## What It Produces
1. **Continuous Health Indicator (0–100%)**: Unsupervised PCA + Isolation Forest degradation index calibrated on each bearing's healthy run-in period.
2. **Remaining Useful Life (RUL)**: `HistGradientBoostingRegressor` predicting remaining life (% and minutes) with strict bearing-level train/test splits.
3. **Early-Warning Failure Flag**: 3-stage state machine (`HEALTHY` → `WARNING` → `CRITICAL`) with persistence hysteresis to prevent single-spike false alarms.
4. **Interactive Streamlit Dashboard**: Live replay of bearing vibration waveforms, FFT spectra, Health Index curves, RUL countdowns, and alert triggers.

## Quick Start

```powershell
# 1. Install dependencies
uv sync

# 2a. Option A: Fast local test with synthetic PRONOSTIA-format data (seconds)
uv run pronostia-download --synthetic

# 2b. Option B: Download the real PRONOSTIA dataset from GitHub (~2.5 GB full, or use --learning-only)
uv run pronostia-download --learning-only

# 3. Extract vibration features, train models, and evaluate
uv run pronostia-train

# 4. Run the inference API (Swagger at http://localhost:8000/docs)
uv run pronostia-api

# 5. Launch the interactive monitoring dashboard
uv run streamlit run app/dashboard.py

# 6. Run linter and automated test suite
uv run ruff check src app tests
uv run pytest -v

# 7. Reproduce DVC pipeline and inspect tracked metrics
uv run dvc dag
uv run dvc repro
uv run dvc metrics show
```

## Project Layout
- `src/pronostia/download.py` — Downloads the real IEEE PHM 2012 PRONOSTIA dataset or generates a physics-based synthetic PRONOSTIA dataset.
- `src/pronostia/features.py` — 25.6 kHz time-domain, Welch PSD frequency-band, and Hilbert envelope feature extraction (`pronostia-features` CLI; handles `,` and `;` delimiters).
- `src/pronostia/model.py` — Health Indicator, RUL regressor, alert state machine, and evaluation metrics.
- `src/pronostia/train.py` — End-to-end feature extraction, bearing-level split training, `params.yaml` loading, and evaluation CLI.
- `src/pronostia/api.py` — FastAPI inference service (`/health`, `/predict/features`, `/predict/snapshot`, `/predict/snapshot/csv`, `/sessions`).
- `app/dashboard.py` — Interactive Streamlit + Plotly industrial monitoring dashboard (with Render synthetic auto-bootstrap).
- `params.yaml` & `dvc.yaml` — Hyperparameter config and 2-stage reproducible DVC pipeline (`extract_features` -> `train`).
- `tests/` — Synthetic-fixture `pytest` suite covering signal processing (`test_features.py`), PHM model & hysteresis (`test_model.py`), FastAPI endpoints (`test_api.py`), and DVC/params (`test_dvc.py`).
- `.github/workflows/ci.yml` — GitHub Actions CI running `ruff`, `pytest`, DVC DAG/metrics checks, and Docker image build verification.
