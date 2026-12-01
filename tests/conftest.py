"""Shared synthetic PRONOSTIA dataset and trained artifact fixtures for pytest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from pronostia.download import OPERATING_CONDITIONS, _simulate_snapshot
from pronostia.features import FS_HZ, build_feature_dataset
from pronostia.model import BearingPHMPipeline, evaluate_predictions

COMPACT_SYNTHETIC_SPEC: dict[str, list[tuple[str, int, int, int]]] = {
    "Learning_set": [
        ("Bearing1_1", 1, 20, 101),
        ("Bearing1_2", 1, 18, 102),
        ("Bearing2_1", 2, 20, 201),
    ],
    "Full_Test_Set": [
        ("Bearing1_3", 1, 20, 103),
        ("Bearing2_3", 2, 18, 203),
    ],
}


@pytest.fixture(scope="session")
def synthetic_raw_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a compact synthetic PRONOSTIA dataset in a temporary directory."""
    raw_dir = tmp_path_factory.mktemp("pronostia_raw")
    samples_per_snapshot = 512
    t = np.arange(samples_per_snapshot, dtype=np.float64) / FS_HZ
    microseconds = np.round(t * 1e6).astype(int)

    for split_name, bearings in COMPACT_SYNTHETIC_SPEC.items():
        for bearing_name, cond_id, n_files, seed in bearings:
            bdir = raw_dir / split_name / bearing_name
            bdir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(seed)
            shaft_hz = OPERATING_CONDITIONS[cond_id]["shaft_hz"]

            for idx in range(1, n_files + 1):
                progress = (idx - 1) / max(1, n_files - 1)
                horiz, vert = _simulate_snapshot(t, progress, shaft_hz, rng)

                total_sec = (idx - 1) * 10
                hour = total_sec // 3600
                minute = (total_sec % 3600) // 60
                second = total_sec % 60

                df = pd.DataFrame(
                    {
                        0: hour,
                        1: minute,
                        2: second,
                        3: microseconds,
                        4: np.round(horiz, 5),
                        5: np.round(vert, 5),
                    }
                )
                df.to_csv(bdir / f"acc_{idx:05d}.csv", header=False, index=False)

    return raw_dir


@pytest.fixture(scope="session")
def trained_artifacts(
    synthetic_raw_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """Extract features, train BearingPHMPipeline, score bearings, and persist temp model."""
    features_df = build_feature_dataset(synthetic_raw_dir)
    train_df = features_df[features_df["split"] == "Learning_set"].copy()
    test_df = features_df[features_df["split"] != "Learning_set"].copy()

    pipeline = BearingPHMPipeline()
    pipeline.fit(train_df)

    scored_df = pipeline.predict(features_df)
    test_preds = scored_df[scored_df["split"] != "Learning_set"]
    metrics = evaluate_predictions(test_preds)

    models_dir = tmp_path_factory.mktemp("pronostia_models")
    model_path = models_dir / "bearing_phm_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    return {
        "raw_dir": synthetic_raw_dir,
        "features_df": features_df,
        "train_df": train_df,
        "test_df": test_df,
        "pipeline": pipeline,
        "scored_df": scored_df,
        "metrics": metrics,
        "model_path": model_path,
    }
