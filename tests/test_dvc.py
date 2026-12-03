"""Unit tests for DVC pipeline configuration, params.yaml loading, and feature-reuse training."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from pronostia.features import main as features_main
from pronostia.model import AlertConfig, BearingPHMPipeline, ModelConfig
from pronostia.train import load_params, main as train_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dvc_and_params_yaml_schema() -> None:
    params = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    alert_cfg = AlertConfig(**params["alert"])
    model_cfg = ModelConfig(**params["model"])
    assert alert_cfg.persistence >= 1
    assert model_cfg.pca_components >= 1

    dvc_cfg = yaml.safe_load((PROJECT_ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    assert set(dvc_cfg["stages"].keys()) == {"extract_features", "train"}
    assert (PROJECT_ROOT / "dvc.lock").exists()


def test_load_params_custom_overrides(
    trained_artifacts: dict[str, Any],
    tmp_path: Path,
) -> None:
    custom_params = tmp_path / "params.yaml"
    custom_params.write_text(
        yaml.safe_dump(
            {
                "alert": {"persistence": 5},
                "model": {"pca_components": 2, "hgb_max_iter": 40},
            }
        ),
        encoding="utf-8",
    )
    alert_cfg, model_cfg = load_params(custom_params)
    pipeline = BearingPHMPipeline(alert_config=alert_cfg, model_config=model_cfg).fit(
        trained_artifacts["train_df"]
    )

    assert pipeline.alert_config.persistence == 5
    assert pipeline.hi_pca.n_components == 2
    assert pipeline.rul_model.named_steps["regressor"].max_iter == 40


def test_features_cli_and_train_reuse_features(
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
    features_path = processed_dir / "features.parquet"
    models_dir = tmp_path / "models"

    monkeypatch.setattr(
        sys,
        "argv",
        ["pronostia-features", "--raw-dir", str(raw_dir), "--output", str(features_path)],
    )
    features_main()
    assert features_path.exists()

    # Delete raw CSVs to verify --reuse-features trains solely from features.parquet
    shutil.rmtree(raw_dir)
    assert not raw_dir.exists()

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
            "--params",
            str(PROJECT_ROOT / "params.yaml"),
            "--reuse-features",
        ],
    )
    train_main()

    predictions_path = processed_dir / "predictions.parquet"
    assert predictions_path.exists()
    assert (models_dir / "bearing_phm_pipeline.joblib").exists()
    assert (models_dir / "metrics.json").exists()

    preds_df = pd.read_parquet(predictions_path)
    assert len(preds_df) > 0
