"""Unit tests for BearingPHMPipeline, hysteresis alert engine, and training CLI."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pronostia.model import AlertConfig, BearingPHMPipeline, HI_DRIVER_COLS, evaluate_predictions
from pronostia.train import main as train_main

STATE_RANK = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}


def test_pipeline_fit_predict_bounds(trained_artifacts: dict[str, Any]) -> None:
    pipeline: BearingPHMPipeline = trained_artifacts["pipeline"]
    scored_df: pd.DataFrame = trained_artifacts["scored_df"]

    assert len(pipeline.feature_cols) == 57
    assert len(pipeline.hi_cols) == len(HI_DRIVER_COLS) == 10
    assert (scored_df["health_index"] >= 0.0).all() and (scored_df["health_index"] <= 1.0).all()
    assert (scored_df["pred_rul_pct"] >= 0.0).all() and (scored_df["pred_rul_pct"] <= 1.0).all()
    assert (scored_df["pred_rul_min"] >= 0.0).all()
    assert set(scored_df["alert_state"].unique()).issubset(STATE_RANK.keys())


def test_persistence_hysteresis_blocks_single_spike(trained_artifacts: dict[str, Any]) -> None:
    train_df: pd.DataFrame = trained_artifacts["train_df"]
    # Negative RUL thresholds isolate HI-driven alerting cleanly (pred_rul_pct is clipped >= 0.0)
    hi_only_pipeline = BearingPHMPipeline(
        alert_config=AlertConfig(
            warning_hi=0.45,
            critical_hi=0.80,
            warning_rul_pct=-1.0,
            critical_rul_pct=-1.0,
            persistence=4,
        )
    ).fit(train_df)

    healthy_seed = train_df[train_df["bearing"] == "Bearing1_1"].sort_values("snapshot_idx").iloc[:1].copy()

    # Build 12 healthy rows and inject 1 extreme anomaly spike at index 5
    spike_traj = pd.concat([healthy_seed] * 12, ignore_index=True)
    spike_traj["snapshot_idx"] = np.arange(12)
    spike_traj["elapsed_min"] = spike_traj["snapshot_idx"] * (10.0 / 60.0)
    for col in HI_DRIVER_COLS:
        spike_traj.loc[5, col] = float(train_df[col].max()) * 5.0

    spike_out = hi_only_pipeline.predict_bearing(spike_traj)
    # Single spike may elevate smoothed HI briefly, but < 4 consecutive snapshots must stay HEALTHY
    assert (spike_out["health_index"] >= 0.45).sum() < 4
    assert (spike_out["alert_state"] == "HEALTHY").all()

    # Sustained degradation across >= 6 snapshots must breach persistence=4 and latch WARNING/CRITICAL
    sustained_traj = pd.concat([healthy_seed] * 12, ignore_index=True)
    sustained_traj["snapshot_idx"] = np.arange(12)
    sustained_traj["elapsed_min"] = sustained_traj["snapshot_idx"] * (10.0 / 60.0)
    for col in HI_DRIVER_COLS:
        sustained_traj.loc[4:, col] = float(train_df[col].max()) * 5.0

    sustained_out = hi_only_pipeline.predict_bearing(sustained_traj)
    assert (sustained_out["health_index"] >= 0.45).sum() >= 4
    assert sustained_out["alert_state"].iloc[-1] in {"WARNING", "CRITICAL"}


def test_monotonic_alert_latching(trained_artifacts: dict[str, Any]) -> None:
    pipeline: BearingPHMPipeline = trained_artifacts["pipeline"]
    train_df: pd.DataFrame = trained_artifacts["train_df"]
    test_df: pd.DataFrame = trained_artifacts["test_df"]

    degraded_tail = test_df[test_df["bearing"] == "Bearing1_3"].sort_values("snapshot_idx").iloc[-10:]
    healthy_head = train_df[train_df["bearing"] == "Bearing1_1"].sort_values("snapshot_idx").iloc[:10]

    mixed = pd.concat([degraded_tail, healthy_head], ignore_index=True)
    mixed["snapshot_idx"] = np.arange(len(mixed))
    mixed["elapsed_min"] = mixed["snapshot_idx"] * (10.0 / 60.0)

    out = pipeline.predict_bearing(mixed)
    ranks = out["alert_state"].map(STATE_RANK).to_numpy()
    assert np.all(np.diff(ranks) >= 0)
    assert out["alert_state"].iloc[-1] in {"WARNING", "CRITICAL"}
    assert (out["failure_flag"] == out["alert_state"].isin(["WARNING", "CRITICAL"])).all()


def test_evaluate_predictions_metrics(trained_artifacts: dict[str, Any]) -> None:
    scored_df: pd.DataFrame = trained_artifacts["scored_df"]
    test_df: pd.DataFrame = trained_artifacts["test_df"]
    test_preds = scored_df[scored_df["split"] != "Learning_set"]
    metrics = evaluate_predictions(test_preds)

    assert metrics == trained_artifacts["metrics"]
    overall = metrics["overall"]
    assert set(overall.keys()) == {"rul_pct_mae", "rul_pct_rmse", "rul_min_mae"}
    assert all(val >= 0.0 for val in overall.values())
    assert len(metrics["per_bearing"]) == test_df["bearing"].nunique()


def test_train_cli_and_learning_only_fallback(
    synthetic_raw_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    for bearing_name in ("Bearing1_1", "Bearing1_2"):
        shutil.copytree(
            synthetic_raw_dir / "Learning_set" / bearing_name,
            raw_dir / "Learning_set" / bearing_name,
        )

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pronostia-train",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
            "--models-dir",
            str(models_dir),
        ],
    )
    train_main()

    assert (processed_dir / "features.parquet").exists()
    assert (processed_dir / "predictions.parquet").exists()
    assert (models_dir / "bearing_phm_pipeline.joblib").exists()
    metrics_path = models_dir / "metrics.json"
    assert metrics_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert [row["bearing"] for row in metrics["per_bearing"]] == ["Bearing1_2"]
