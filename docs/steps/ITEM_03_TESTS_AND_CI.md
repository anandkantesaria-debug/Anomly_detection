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
- **[NEW] `tests/test_features.py`**:
  - Generates a tiny 20-snapshot synthetic bearing using `generate_synthetic_pronostia()`, tests both `,` and `;` delimiter parsing in `load_snapshot_csv()`, verifies all 18 per-axis features + EWMA/slope/relative features, and asserts zero `NaN` or `inf` values.
- **[NEW] `tests/test_model.py`**:
  - Tests `BearingPHMPipeline.fit()` and `.predict_bearing()`.
  - **Critical behavioral test:** Feeds a trajectory with a single extreme vibration spike (`health_index = 0.95` for 1 snapshot, then healthy) and asserts `alert_state` remains `HEALTHY` because `AlertConfig.persistence = 3` prevents single-spike false alarms.
  - Verifies monotonic latching (`CRITICAL` never reverts to `WARNING`).
- **[NEW] `tests/test_api.py`**:
  - Uses `fastapi.testclient.TestClient` with a temporary trained model fixture to verify `GET /health` (`200`), `POST /predict/snapshot` (`200` + valid schema), and bad payload rejection (`422`).
- **[NEW] `.github/workflows/ci.yml`**:
  - Runs on `ubuntu-latest`: sets up `uv`, runs `uv sync --extra dev`, `ruff check`, `pytest -v`, and verifies `docker build` succeeds.

---

## 4. Zero-Cost Strategy for This Step
- **Cost: `$0.00`**.
  - On **public GitHub repositories**, GitHub Actions standard Linux runners are **100% unlimited and free**.
  - On **private GitHub repositories**, you get **2,000 free minutes/month**. Because our tests use tiny synthetic snapshots instead of the 2.5 GB dataset, each CI run takes **<1 minute**.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 3)*

```powershell
# 1. Run all unit & API tests locally
uv run pytest -v

# 2. Run linter
uv run ruff check src app tests

# 3. Push to GitHub and inspect the Actions tab for a green checkmark
git add .
git commit -m "Add pytest suite and GitHub Actions CI"
git push
```

---

## 6. Interview Talking Points
> *"I built a deterministic pytest suite that validates both comma and semicolon PRONOSTIA CSV parsing, tests our PCA + IsolationForest + HistGradientBoosting pipeline end-to-end on synthetic vibration data, and specifically asserts that our 3-snapshot hysteresis state machine blocks transient single-spike false alarms—all gated by GitHub Actions CI."*
