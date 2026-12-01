# PRONOSTIA Bearing Monitor — Application Mechanics, Value Dictionary & Live Sensor Integration

This document explains **how the application works**, **every input value, engineered feature, model output, and dashboard chart it produces**, and **how to connect real-time streaming sensor hardware in the future**.

---

## 1. How the Application Works End-to-End

The system monitors rolling-element bearings using high-frequency vibration snapshots (25.6 kHz) and answers three industrial maintenance questions at every 10-second interval:
1. **How degraded is the bearing right now?** → `health_index` (`0%` = healthy baseline, `100%` = severe failure).
2. **How much useful life remains?** → `pred_rul_pct` (`%` remaining) and `pred_rul_min` (minutes remaining).
3. **Should maintenance be alerted?** → `alert_state` (`HEALTHY` → `WARNING` → `CRITICAL`).

```mermaid
flowchart TD
    RAW["Raw Vibration Snapshot\nacc_*.csv (2,560 samples @ 25.6 kHz = 0.1s)"] --> FE["Signal Processing (features.py)\nTime + Welch PSD + Hilbert Envelope + EWMA/Slope/Rel"]
    FE -->|"48 engineered features + 3 condition vars"| SPLIT{"Split / Trajectory"}
    SPLIT -->|"Learning_set (first 20% life)"| HI_FIT["Health Indicator Fit (model.py)\nRobustScaler -> PCA(3) + IsolationForest"]
    SPLIT -->|"Learning_set (all snapshots)"| RUL_FIT["RUL Regressor Fit (model.py)\nStandardScaler -> HistGradientBoostingRegressor"]
    HI_FIT --> SCORE["Trajectory Scoring (predict_bearing)"]
    RUL_FIT --> SCORE
    SCORE -->|"health_index + pred_rul_pct"| SM["Alert State Machine\n3-snapshot persistence + forward latch"]
    SM --> PARQUET["data/processed/predictions.parquet"]
    PARQUET --> UI["Streamlit Dashboard (app/dashboard.py)\nKPIs + Trajectory + Waveform + PSD"]
    RAW --> UI
```

### Offline Batch Flow (Current Behavior)
1. **Acquire (`pronostia-download`)**: Clones the IEEE PHM 2012 dataset (`Learning_set`, `Full_Test_Set`, `Test_set`) or generates synthetic vibration data under `data/raw/`.
2. **Extract & Train (`pronostia-train`)**:
   - Reads every `acc_*.csv` per bearing in chronological order (`extract_bearing_features`).
   - Splits strictly by **bearing** (`Learning_set` for training; `Full_Test_Set` / `Test_set` for evaluation — zero snapshot leakage across splits).
   - Fits `BearingPHMPipeline` and scores all trajectories.
   - Saves `data/processed/features.parquet`, `data/processed/predictions.parquet`, `models/bearing_phm_pipeline.joblib`, and `models/metrics.json`.
3. **Visualize (`streamlit run app/dashboard.py`)**:
   - Reads `predictions.parquet` and `metrics.json` for fast interactive replay.
   - Reads the raw `acc_*.csv` for the slider-selected snapshot to plot the live 0.1s waveform and Welch FFT spectrum.

---

## 2. Complete Dictionary of Values Provided & Shown

### 2.1 Raw Input Values (`acc_*.csv`)
Each PRONOSTIA snapshot file (`acc_00001.csv`, `acc_00002.csv`, …) represents a **0.1-second burst sampled at 25,600 Hz** (`FS_HZ = 25600.0`), recorded once every **10 seconds** (`SNAPSHOT_INTERVAL_SEC = 10.0`).

| Column Index | Meaning | Units / Format | Example |
| :--- | :--- | :--- | :--- |
| `0` | Hour of day | Integer (`0–23`) | `9` |
| `1` | Minute | Integer (`0–59`) | `39` |
| `2` | Second | Integer (`0–59`) | `39` |
| `3` | Microsecond within the 0.1s window | Integer (`0–999999`) | `65664` |
| `4` | **Horizontal acceleration** (`horiz`) | `g` (gravitational units) | `0.552` |
| `5` | **Vertical acceleration** (`vert`) | `g` (gravitational units) | `-0.146` |

> Note: `load_snapshot_csv()` auto-detects both `,` and `;` delimiters (because `Bearing1_4` in the real IEEE PHM 2012 dataset uses semicolons).

### 2.2 Operating Conditions (`parse_bearing_condition`)
Parsed from the bearing folder name (e.g., `Bearing2_3` → Condition `2`):

| Condition ID | Shaft Speed (`rpm`) | Shaft Frequency | Radial Load (`load_n`) | Bearings |
| :--- | ---: | ---: | ---: | :--- |
| `1` | `1800 RPM` | `30.0 Hz` | `4,000 N` | `Bearing1_1` – `Bearing1_7` |
| `2` | `1650 RPM` | `27.5 Hz` | `4,200 N` | `Bearing2_1` – `Bearing2_7` |
| `3` | `1500 RPM` | `25.0 Hz` | `5,000 N` | `Bearing3_1` – `Bearing3_3` |

### 2.3 Metadata & Ground-Truth Columns
Added per snapshot row inside `extract_bearing_features()`:

| Column | Formula / Definition | Purpose |
| :--- | :--- | :--- |
| `split` | `"Learning_set"`, `"Full_Test_Set"`, or `"Test_set"` | Prevents leakage between train and test bearings |
| `bearing` | Folder name (e.g. `"Bearing1_3"`) | Asset identifier |
| `snapshot_idx` | `0, 1, ..., N-1` | Chronological ordering index |
| `file_name` | e.g. `"acc_01420.csv"` | Links back to raw waveform CSV for dashboard plotting |
| `elapsed_min` | `(idx * 10.0) / 60.0` | Minutes since bearing test started |
| `rul_min` | `((N - 1 - idx) * 10.0) / 60.0` | Ground-truth minutes left until failure |
| `rul_pct` | `(N - 1 - idx) / max(1, N - 1)` | Ground-truth normalized Remaining Useful Life (`1.0` → `0.0`) |

### 2.4 Engineered Signal Features (57 Model Input Features Total)

#### A. Per-Axis Static Features (`18` for Horizontal `h_*` + `18` for Vertical `v_*` = `36`)
All signals are zero-meaned (`x = x - mean(x)`) before extraction in `extract_axis_features()`:

| Feature Suffix | Domain | What It Measures Physically | Why It Matters for Bearing Failure |
| :--- | :--- | :--- | :--- |
| `*_rms` | Time | Root-mean-square vibration energy (`g`) | Increases steadily as wear & friction grow |
| `*_peak` | Time | Maximum absolute amplitude `max(|x|)` (`g`) | Captures sudden mechanical impacts |
| `*_p2p` | Time | Peak-to-peak swing `max(x) - min(x)` (`g`) | Overall oscillation span |
| `*_crest` | Time | `peak / rms` | High during early spalling (sharp impacts over quiet background) |
| `*_impulse` | Time | `peak / mean(|x|)` | Sensitive to early localized cracks |
| `*_shape` | Time | `rms / mean(|x|)` | Waveform distribution shape change |
| `*_kurtosis` | Time | 4th standardized moment (Fisher=False; Gaussian = `3.0`) | Spikes dramatically (`> 5–10+`) when micro-pitting causes impulsive hits |
| `*_skew` | Time | Asymmetry of acceleration distribution | Detects directional binding or asymmetric rub |
| `*_energy` | Time | Mean squared acceleration `mean(x^2)` | Total mechanical vibration power |
| `*_spec_centroid` | Frequency | Center of mass of Welch PSD (Hz) | Shifts upward as high-frequency resonance excites |
| `*_spec_entropy` | Frequency | Shannon entropy of normalized PSD | Drops when a fault locks into sharp harmonic peaks; rises under broadband rubbing |
| `*_dom_freq` | Frequency | Frequency bin with peak PSD power (Hz) | Tracks dominant shaft/fault/resonance frequency |
| `*_band_0_2k_ratio` | Frequency | Fraction of PSD power in `0–2,000 Hz` | Shaft harmonics & low-order structural modes |
| `*_band_2_5k_ratio` | Frequency | Fraction of PSD power in `2,000–5,000 Hz` | Bearing housing & outer-race resonance band |
| `*_band_5_9k_ratio` | Frequency | Fraction of PSD power in `5,000–9,000 Hz` | High-frequency bearing defect impacts |
| `*_band_9_12k_ratio` | Frequency | Fraction of PSD power in `9,000–12,800 Hz` | Ultra-high-frequency metal-on-metal micro-spalling |
| `*_env_rms` | Envelope | RMS of Hilbert analytic envelope `|hilbert(x)|` | Isolates amplitude modulation caused by rolling elements hitting a crack |
| `*_env_kurtosis` | Envelope | Kurtosis of Hilbert envelope | Gold-standard early fault indicator even when raw RMS still looks normal |

#### B. Temporal Trend & Baseline-Normalized Features (`18` Features)
Computed across `6` core signals (`h_rms`, `v_rms`, `h_kurtosis`, `v_kurtosis`, `h_env_rms`, `v_env_rms`):
- `*_ewma` (6 features): Exponentially Weighted Moving Average (`span=10`) — removes one-off sensor noise spikes.
- `*_slope` (6 features): `ewma.diff(periods=5)` — rate of change over the last 50 seconds (5 snapshots).
- `*_rel` (6 features): `current / median(first_10%_snapshots)` — **self-calibrated degradation ratio** relative to that specific bearing's healthy run-in period (`1.0` = baseline, `3.0` = 3× baseline vibration).

#### C. Operating Context Features (`3` Features)
- `condition` (`1`, `2`, `3`), `rpm` (`1800`, `1650`, `1500`), `load_n` (`4000`, `4200`, `5000`).

---

### 2.5 Model Outputs & What the Dashboard Shows

| Output / KPI | How It Is Calculated (`model.py`) | What It Shows in `app/dashboard.py` |
| :--- | :--- | :--- |
| **`health_index`** (`0–100%`) | Uses 10 `HI_DRIVER_COLS` (`*_rms_rel`, `*_rms_ewma`, `*_kurtosis_ewma`, `*_env_rms_ewma`, `*_peak`). Fits `RobustScaler` + `PCA(3)` + `IsolationForest` on healthy run-in (`rul_pct >= 0.80`). Combines `0.65 * ||PCA|| + 0.35 * (-iso_score)`, scales between training 5th & 97th percentiles, clips to `[0, 1]`, and EWMA-smooths (`span=8`). | **Top KPI #2** (`Health Index (Degradation)` + 5-snapshot delta) and **Chart 1** (blue curve). `0–35%` = normal wear, `35–70%` = accelerating degradation, `70–100%` = severe failure risk. |
| **`pred_rul_pct`** (`0–100%`) | `StandardScaler` + `HistGradientBoostingRegressor` trained on all 57 features predicting `rul_pct`, clipped to `[0, 1]`, EWMA-smoothed (`span=6`). | **Chart 2** (green solid line) plotted against ground-truth `rul_pct` (grey dotted line). |
| **`pred_rul_min`** (minutes) | Blends elapsed runtime estimate `elapsed_min / max(1 - pred_rul_pct, 0.05)` with condition nominal median life `median_life_by_cond[cond]` (capped at `2.5 × nominal_life`), multiplied by `pred_rul_pct`. | **Top KPI #3** (`Predicted RUL` in minutes, with `% life left` subtitle). |
| **`alert_state`** (`HEALTHY`, `WARNING`, `CRITICAL`) | **State machine with hysteresis (`AlertConfig`)**: <br>• `WARNING` condition: `health_index >= 0.35` **OR** `pred_rul_pct <= 0.30`<br>• `CRITICAL` condition: `health_index >= 0.70` **OR** `pred_rul_pct <= 0.12`<br>• Requires **`persistence = 3` consecutive snapshots** (30 seconds) before transitioning.<br>• **Forward-latched**: never downgrades from `CRITICAL` back to `WARNING` or `HEALTHY` until maintenance resets the bearing. | **Top KPI #1** (color-coded badge: Green/Amber/Red) and **Diamond Markers** on Chart 1 showing exact minute of first `WARNING` and `CRITICAL` flags. |
| **Raw Waveform & Welch PSD** | Loaded directly from `data/raw/<split>/<bearing>/<file_name>` via `load_snapshot_csv()`. Plots 0.1s time series (`0–100 ms`) and `10 * log10(Welch PSD)` (`0–12.8 kHz`). | **Bottom Diagnostics Row**: visually proves *why* the model alerted (impulsive spikes in the time waveform + broadband energy rise in the 2–9 kHz spectrum). |
| **Test Set Evaluation Metrics** | `evaluate_predictions()` writes `models/metrics.json`: overall `rul_pct_mae`, `rul_pct_rmse`, `rul_min_mae`, plus per-bearing `warning_lead_min` and `critical_lead_min` (how early before actual failure the alarm triggered). | **Bottom Expander** (`Test Set Evaluation Metrics`). |

---

## 3. How to Integrate Live Real-Time Sensor Data in the Future

Right now, `extract_bearing_features()` processes a complete run-to-failure folder in batch mode (`df[col].iloc[:baseline_n]`, `ewm(...)`, `diff(5)`). To make the app work **live on real factory machinery**, only the ingestion and state-buffering layer changes — the trained `BearingPHMPipeline` stays identical.

### 3.1 Physical Hardware → Cloud Pipeline
```mermaid
flowchart LR
  ACC["Industrial Accelerometers\n(2x IEPE or MEMS @ 25.6 kHz\nHoriz + Vert axes)"] --> EDGE["Edge DAQ / Gateway\n(NI CompactDAQ / Raspberry Pi + ADC)\nCaptures 2,560 samples every 10s"]
  EDGE -->|"HTTPS POST /predict/snapshot\nor AWS IoT Core / MQTT"| API["FastAPI / AWS Lambda\nLiveBearingStreamProcessor"]
  API -->|"Reads & updates rolling state"| STATE["State Store\n(Redis / DynamoDB / In-Memory Ring Buffer)"]
  API -->|"Logs prediction"| DDB["DynamoDB / TimescaleDB"]
  API -->|"If alert_state == CRITICAL"| SNS["AWS SNS / PagerDuty / Slack Alert"]
  STATE --> UI["Live Dashboard\n(Auto-refresh / WebSocket every 10s)"]
```

### 3.2 Critical Architectural Requirement: Stateful Streaming Buffer
Because `extract_bearing_features()` and `predict_bearing()` rely on **history**, live snapshot #412 cannot be scored in total isolation. For each active `bearing_id`, maintain a lightweight state object containing:

1. **Run-In Baseline Buffer** (first ~15–30 healthy snapshots after installation): stores median values of `h_rms`, `v_rms`, `h_kurtosis`, `v_kurtosis`, `h_env_rms`, `v_env_rms` to compute `*_rel` in real time.
2. **EWMA & Slope Ring Buffer** (last 6 snapshots):
   - Updates `ewma_t = alpha * x_t + (1 - alpha) * ewma_{t-1}` where `alpha = 2 / (10 + 1)` for `span=10` (and `alpha = 2 / (8 + 1)` / `2 / (6 + 1)` for `health_index` and `pred_rul_pct`).
   - Keeps the last 5 `ewma` values to compute `*_slope = ewma_t - ewma_{t-5}`.
3. **Alert Latch State**: stores `{warn_streak, crit_streak, latched_state}` so a single sensor bump never causes a false alarm, and resets only when a technician clicks **"Acknowledge / Bearing Replaced"**.

### 3.3 Reference Python Pattern for Live Streaming
When you are ready to connect live sensors, implement a `LiveBearingStreamProcessor` inside `src/pronostia/streaming.py` following this pattern:

```python
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from pronostia.features import extract_axis_features, OPERATING_CONDITIONS

@dataclass
class BearingStreamState:
    bearing_id: str
    condition: int = 1
    snapshot_count: int = 0
    # Calibration buffer for first 15 healthy snapshots
    baseline_samples: dict[str, list[float]] = field(default_factory=dict)
    baseline_medians: dict[str, float] = field(default_factory=dict)
    # Online EWMA state (span=10 -> alpha=2/11) and 5-step history
    ewma: dict[str, float] = field(default_factory=dict)
    ewma_hist: dict[str, deque] = field(default_factory=dict)
    # Output smoothing & alert hysteresis state
    hi_ewma: float | None = None
    rul_ewma: float | None = None
    warn_streak: int = 0
    crit_streak: int = 0
    latched_state: str = "HEALTHY"
```

### 3.4 Changes Needed to Go From Demo to Live Production
| Component | Current Demo Mode | Live Sensor Mode |
| :--- | :--- | :--- |
| **Data Source** | Static `acc_*.csv` files in `data/raw/` | Edge DAQ sending 2,560-sample float arrays every 10s via HTTP/MQTT |
| **Feature Extraction** | Batch DataFrame (`ewm`, `diff(5)`) | Stateful `LiveBearingStreamProcessor` using ring buffers in Redis/DynamoDB |
| **Time Axis** | Synthetic `elapsed_min` from file index | Real UTC timestamps from sensor packet metadata |
| **Dashboard (`app/dashboard.py`)** | Slider + "Simulate Live Stream" button | `st.fragment(run_every="10s")` polling DynamoDB or FastAPI `/stream/latest` |
| **Alerting** | Color badge in UI | AWS SNS email/SMS or webhook trigger when `latched_state` transitions to `WARNING` or `CRITICAL` |
