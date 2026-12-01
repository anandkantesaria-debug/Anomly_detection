# Item 3 — Automated Testing (`pytest`) & GitHub Actions CI

## 1. What This Item Does & Why It Matters for Your MLOps Resume
A production-ready ML repo proves its signal processing, model training, alert hysteresis logic, and API endpoints actually work on every commit. Item 3 adds a fast `pytest` suite (using tiny synthetic data so tests finish in seconds) and runs it automatically on GitHub Actions whenever you push or open a PR.

**Resume Signal:** Separates "notebook/script code" from real software engineering. Recruiter checklists explicitly look for automated ML tests (feature invariants, leakage checks, state-machine hysteresis tests, API contract tests) and CI pipelines.

---

## 2. How It Fits Into This Project
```mermaid
flowchart LR
  PUSH["git push / Pull Request"] --> GHA["GitHub Actions CI (.github/workflows/ci.yml)"]
  GHA --> LINT["Ruff Lint & Format Check"]
  GHA --> TEST["pytest Suite (Synthetic Data, <15s)"]
  TEST --> T1["test_features.py\nCSV delimiters + 48 features + no NaNs"]
  TEST --> T2["test_model.py\nFit/Predict + Hysteresis Spike Rejection"]
  TEST --> T3["test_api.py\nFastAPI TestClient /health & /predict"]
  TEST --> DOCK["Docker Build Smoke Check"]
```

---

## 3. Files Created / Modified in This Step
- **[MODIFY] `pyproject.toml` & `uv.lock`**:
  - Adds `pytest>=8.2` and `ruff>=0.6` as dev dependencies plus `[tool.pytest.ini_options]` and `[tool.ruff]` (`E`, `F`, `W` rules).
- **[NEW] `tests/conftest.py`**:
  - Session-scoped fixtures (`synthetic_raw_dir` and `trained_artifacts`) generating a compact synthetic PRONOSTIA dataset (`512` samples/snapshot) in `tmp_path_factory` so all 17 tests run in seconds with zero dependency on `data/raw/`.
- **[NEW] `tests/test_features.py`** (7 tests):
  - Tests condition parsing, `,` and `;` delimiter parsing (`load_snapshot_csv` & `parse_snapshot_text`), 18 per-axis feature invariants, `snapshot_feature_row` + `add_trend_features`, and `FileNotFoundError` guards.
- **[NEW] `tests/test_model.py`** (5 tests):
  - Tests `BearingPHMPipeline` bounds (57 features, 10 HI drivers), `AlertConfig(persistence=4)` spike rejection, monotonic `HEALTHY` → `WARNING` → `CRITICAL` latching, `evaluate_predictions`, and `pronostia.train` `Learning_set`-only fallback (`*_2`).
- **[NEW] `tests/test_api.py`** (5 tests):
  - Uses `fastapi.testclient.TestClient` to test `GET /`, `GET /health` (`ok` vs `model_missing` + `503`), `POST /predict/features` exact batch parity (`< 1e-6`), `POST /predict/snapshot` sessions + `;`-delimited CSV upload + `409` condition mismatch, and `422` validation errors.
- **[MODIFY] `Dockerfile`**:
  - Copies `tests/` into the `dev` stage so `docker build --target dev` produces a self-contained test container.
- **[NEW] `.github/workflows/ci.yml`**:
  - Runs two jobs on `ubuntu-latest` (`push`/`pull_request` on `main` + `workflow_dispatch`):
    1. `lint-and-test`: `uv sync --frozen`, `uv run ruff check src app tests`, `uv run pytest -v`.
    2. `docker-build`: builds `runtime` and `dev` targets and executes `pytest` inside `pronostia:dev`.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**.
  - On **public GitHub repositories**, GitHub Actions standard Linux runners are **100% unlimited and free**.
  - On **private GitHub repositories**, you get **2,000 free minutes/month**. Because our tests use tiny synthetic snapshots instead of the 2.5 GB dataset, each CI run takes **<1 minute**.

---

## 5. Step-by-Step Commands to Build, Run & Verify

```powershell
# 1. Run linter
uv run ruff check src app tests

# 2. Run all 17 unit & API tests locally
uv run pytest -v

# 3. Inspect CI status on GitHub Actions
# https://github.com/anandkantesaria-debug/Anomly_detection/actions
```

---

## 6. Interview Talking Points
> *"I built a deterministic pytest suite that validates both comma and semicolon PRONOSTIA CSV parsing, tests our PCA + IsolationForest + HistGradientBoosting pipeline end-to-end on synthetic vibration data, and specifically asserts that our 3-snapshot hysteresis state machine blocks transient single-spike false alarms—all gated by GitHub Actions CI."*
