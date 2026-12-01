"""FastAPI inference microservice for PRONOSTIA bearing Health Indicator, RUL, and alerts."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, model_validator
import uvicorn

from pronostia import __version__
from pronostia.features import (
    OPERATING_CONDITIONS,
    SNAPSHOT_INTERVAL_SEC,
    add_trend_features,
    parse_snapshot_text,
    snapshot_feature_row,
)
from pronostia.model import BearingPHMPipeline

DEFAULT_MODEL_PATH = Path("models/bearing_phm_pipeline.joblib")
MAX_ROWS = 5000
MAX_SESSION_SNAPSHOTS = 3000
MIN_SAMPLES = 256
MAX_SAMPLES = 100_000

AlertState = Literal["HEALTHY", "WARNING", "CRITICAL"]

_model: BearingPHMPipeline | None = None
_model_version: str | None = None
_model_lock = threading.Lock()

_sessions: dict[str, list[dict[str, float | int]]] = {}
_sessions_lock = threading.Lock()


def model_path() -> Path:
    """Resolve the trained model artifact path from PRONOSTIA_MODEL_PATH or default."""
    env_path = os.environ.get("PRONOSTIA_MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


def reset_model_cache() -> None:
    """Clear the cached model instance and version (intended for tests)."""
    global _model, _model_version
    with _model_lock:
        _model = None
        _model_version = None


def get_model() -> tuple[BearingPHMPipeline, str]:
    """Lazily load and cache the serialized BearingPHMPipeline."""
    global _model, _model_version
    if _model is not None and _model_version is not None:
        return _model, _model_version

    with _model_lock:
        if _model is not None and _model_version is not None:
            return _model, _model_version

        path = model_path()
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model not found at {path}. Run `uv run pronostia-train` first.",
            )

        loaded: BearingPHMPipeline = joblib.load(path)
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        _model = loaded
        _model_version = f"pipeline-{mtime}"
        return _model, _model_version


class PredictionRow(BaseModel):
    """Single scored snapshot output."""

    snapshot_idx: int
    elapsed_min: float
    health_index: float
    pred_rul_pct: float
    pred_rul_min: float
    alert_state: AlertState
    failure_flag: bool


class HealthResponse(BaseModel):
    """API health and loaded model metadata."""

    status: Literal["ok", "model_missing"]
    model_loaded: bool
    model_path: str
    model_version: str | None
    n_feature_cols: int
    alert_thresholds: dict[str, float]


class FeatureBatchRequest(BaseModel):
    """Trajectory of pre-extracted feature rows for stateless, batch-identical scoring."""

    bearing_id: str = Field(default="bearing", min_length=1, max_length=64)
    condition: int = Field(ge=1, le=3)
    rows: list[dict[str, float]] = Field(min_length=1, max_length=MAX_ROWS)
    return_all: bool = False


class FeatureBatchResponse(BaseModel):
    """Scored prediction response for a pre-extracted feature trajectory."""

    bearing_id: str
    n_rows: int
    latest: PredictionRow
    trajectory: list[PredictionRow] | None = None
    latency_ms: float
    model_version: str


class SnapshotRequest(BaseModel):
    """Raw 25.6 kHz vibration snapshot payload for stateful session scoring."""

    bearing_id: str = Field(min_length=1, max_length=64)
    condition: int = Field(ge=1, le=3)
    horiz: list[float] = Field(min_length=MIN_SAMPLES, max_length=MAX_SAMPLES)
    vert: list[float] = Field(min_length=MIN_SAMPLES, max_length=MAX_SAMPLES)

    @model_validator(mode="after")
    def _validate_arrays(self) -> "SnapshotRequest":
        if len(self.horiz) != len(self.vert):
            raise ValueError(
                f"horiz and vert must have equal length (got {len(self.horiz)} and {len(self.vert)})."
            )
        h_arr = np.asarray(self.horiz, dtype=np.float64)
        v_arr = np.asarray(self.vert, dtype=np.float64)
        if not (np.isfinite(h_arr).all() and np.isfinite(v_arr).all()):
            raise ValueError("horiz and vert must contain only finite numbers.")
        return self


class SnapshotResponse(PredictionRow):
    """Prediction response for a single streamed raw vibration snapshot."""

    bearing_id: str
    snapshots_in_session: int
    latency_ms: float
    model_version: str
    h_rms: float
    v_rms: float
    h_kurtosis: float


def _to_prediction_row(row: pd.Series) -> PredictionRow:
    return PredictionRow(
        snapshot_idx=int(row["snapshot_idx"]),
        elapsed_min=float(row["elapsed_min"]),
        health_index=float(row["health_index"]),
        pred_rul_pct=float(row["pred_rul_pct"]),
        pred_rul_min=float(row["pred_rul_min"]),
        alert_state=str(row["alert_state"]),  # type: ignore[arg-type]
        failure_flag=bool(row["failure_flag"]),
    )


def _frame_from_rows(req: FeatureBatchRequest, model: BearingPHMPipeline) -> pd.DataFrame:
    df = pd.DataFrame(req.rows)
    cond = OPERATING_CONDITIONS[req.condition]
    df["condition"] = req.condition
    df["rpm"] = cond["rpm"]
    df["load_n"] = cond["load_n"]

    if "snapshot_idx" not in df.columns:
        df["snapshot_idx"] = np.arange(len(df), dtype=int)
    else:
        df["snapshot_idx"] = df["snapshot_idx"].astype(int)

    if "elapsed_min" not in df.columns:
        df["elapsed_min"] = df["snapshot_idx"] * SNAPSHOT_INTERVAL_SEC / 60.0

    missing = [c for c in model.feature_cols if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "missing_feature_columns",
                "n_missing": len(missing),
                "missing": missing[:20],
            },
        )

    feat_values = df[model.feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(feat_values).all():
        raise HTTPException(status_code=422, detail="Feature matrix contains non-finite values.")

    df["bearing"] = req.bearing_id
    df["split"] = "api"
    return df


def _score_snapshot(req: SnapshotRequest) -> SnapshotResponse:
    t0 = time.perf_counter()
    model, version = get_model()

    h = np.asarray(req.horiz, dtype=np.float64)
    v = np.asarray(req.vert, dtype=np.float64)

    with _sessions_lock:
        session = _sessions.setdefault(req.bearing_id, [])
        if session and int(session[0]["condition"]) != req.condition:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Condition mismatch for session '{req.bearing_id}' "
                    f"(expected {int(session[0]['condition'])}, got {req.condition}); "
                    f"DELETE /sessions/{req.bearing_id} first."
                ),
            )
        if len(session) >= MAX_SESSION_SNAPSHOTS:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Session '{req.bearing_id}' is full ({MAX_SESSION_SNAPSHOTS} snapshots); "
                    f"DELETE /sessions/{req.bearing_id} first."
                ),
            )
        feat_row = snapshot_feature_row(h, v, req.condition, len(session))
        session.append(feat_row)
        history = list(session)

    df = add_trend_features(pd.DataFrame(history))
    df["bearing"] = req.bearing_id
    df["split"] = "api"

    out = model.predict_bearing(df)
    last = out.iloc[-1]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return SnapshotResponse(
        bearing_id=req.bearing_id,
        snapshots_in_session=len(history),
        latency_ms=latency_ms,
        model_version=version,
        h_rms=float(last["h_rms"]),
        v_rms=float(last["v_rms"]),
        h_kurtosis=float(last["h_kurtosis"]),
        **_to_prediction_row(last).model_dump(),
    )


app = FastAPI(title="PRONOSTIA Bearing PHM API", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    """Service discovery metadata."""
    return {
        "service": "PRONOSTIA Bearing PHM API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report API readiness and loaded model metadata without failing when model is absent."""
    path_str = str(model_path())
    try:
        model, version = get_model()
        thresholds = {k: float(v) for k, v in asdict(model.alert_config).items()}
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_path=path_str,
            model_version=version,
            n_feature_cols=len(model.feature_cols),
            alert_thresholds=thresholds,
        )
    except HTTPException:
        return HealthResponse(
            status="model_missing",
            model_loaded=False,
            model_path=path_str,
            model_version=None,
            n_feature_cols=0,
            alert_thresholds={},
        )


@app.post("/predict/features", response_model=FeatureBatchResponse)
def predict_features(req: FeatureBatchRequest) -> FeatureBatchResponse:
    """Score pre-extracted trajectory feature rows (stateless, identical to batch inference)."""
    t0 = time.perf_counter()
    model, version = get_model()
    df = _frame_from_rows(req, model)
    out = model.predict_bearing(df)

    latest = _to_prediction_row(out.iloc[-1])
    trajectory = [_to_prediction_row(r) for _, r in out.iterrows()] if req.return_all else None
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return FeatureBatchResponse(
        bearing_id=req.bearing_id,
        n_rows=len(out),
        latest=latest,
        trajectory=trajectory,
        latency_ms=latency_ms,
        model_version=version,
    )


@app.post("/predict/snapshot", response_model=SnapshotResponse)
def predict_snapshot(req: SnapshotRequest) -> SnapshotResponse:
    """Append a raw 25.6 kHz vibration snapshot to the in-memory bearing session and score it."""
    return _score_snapshot(req)


@app.post("/predict/snapshot/csv", response_model=SnapshotResponse)
async def predict_snapshot_csv(
    bearing_id: str = Form(..., min_length=1, max_length=64),
    condition: int = Form(..., ge=1, le=3),
    file: UploadFile = File(...),
) -> SnapshotResponse:
    """Parse an uploaded PRONOSTIA acc_*.csv snapshot and score it in the bearing session."""
    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8", errors="ignore")
    try:
        h, v = parse_snapshot_text(text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        req = SnapshotRequest(
            bearing_id=bearing_id,
            condition=condition,
            horiz=h.tolist(),
            vert=v.tolist(),
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False)) from exc

    return _score_snapshot(req)


@app.get("/sessions")
def list_sessions() -> dict[str, int]:
    """List active in-memory bearing streaming sessions and their snapshot counts."""
    with _sessions_lock:
        return {bearing_id: len(rows) for bearing_id, rows in _sessions.items()}


@app.delete("/sessions/{bearing_id}")
def delete_session(bearing_id: str) -> dict[str, Any]:
    """Reset/delete an in-memory bearing streaming session."""
    with _sessions_lock:
        existed = _sessions.pop(bearing_id, None) is not None
    return {"bearing_id": bearing_id, "deleted": existed}


def run() -> None:
    """Launch the FastAPI service via Uvicorn (honoring HOST and PORT env vars)."""
    uvicorn.run(
        "pronostia.api:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    run()
