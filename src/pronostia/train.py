"""End-to-end training & evaluation CLI for the PRONOSTIA bearing monitor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from pronostia.features import build_feature_dataset
from pronostia.model import AlertConfig, BearingPHMPipeline, ModelConfig, evaluate_predictions


def load_params(params_path: Path | None) -> tuple[AlertConfig, ModelConfig]:
    """Load alert and model hyperparameters from YAML, falling back to defaults if absent."""
    if params_path is None or not params_path.exists():
        return AlertConfig(), ModelConfig()

    raw = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    alert_cfg = AlertConfig(**raw.get("alert", {}))
    model_cfg = ModelConfig(**raw.get("model", {}))
    return alert_cfg, model_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract features and train PRONOSTIA PHM models.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Raw PRONOSTIA dataset root.")
    parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed"), help="Directory for extracted features."
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory for model artifacts.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"), help="Path to YAML hyperparameters file.")
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Load existing processed features.parquet instead of re-extracting raw CSVs.",
    )
    args = parser.parse_args()

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    features_path = args.processed_dir / "features.parquet"
    if args.reuse_features:
        if not features_path.exists():
            raise FileNotFoundError(
                f"Pre-extracted features not found at {features_path}. Run `uv run pronostia-features` first."
            )
        features_df = pd.read_parquet(features_path)
        print(
            f"[OK] Loaded {len(features_df):,} pre-extracted snapshots across "
            f"{features_df['bearing'].nunique()} bearings <- {features_path}"
        )
    else:
        features_df = build_feature_dataset(args.raw_dir)
        features_df.to_parquet(features_path, index=False)
        print(
            f"[OK] Saved {len(features_df):,} snapshots across "
            f"{features_df['bearing'].nunique()} bearings -> {features_path}"
        )

    # Strict bearing-level train/test split (no snapshot leakage)
    train_df = features_df[features_df["split"] == "Learning_set"].copy()
    test_df = features_df[features_df["split"] != "Learning_set"].copy()

    if test_df.empty:
        # Fallback if only Learning_set was downloaded: hold out Bearing*_2 for testing
        is_test = train_df["bearing"].str.endswith("_2")
        test_df = train_df[is_test].copy()
        train_df = train_df[~is_test].copy()

    print(
        f"[TRAIN] Train bearings: {sorted(train_df['bearing'].unique())} | "
        f"Test bearings: {sorted(test_df['bearing'].unique())}"
    )

    alert_cfg, model_cfg = load_params(args.params)
    pipeline = BearingPHMPipeline(alert_config=alert_cfg, model_config=model_cfg)
    pipeline.fit(train_df)

    scored_all = pipeline.predict(features_df)
    scored_path = args.processed_dir / "predictions.parquet"
    scored_all.to_parquet(scored_path, index=False)

    test_preds = scored_all[scored_all["bearing"].isin(test_df["bearing"].unique())]
    metrics = evaluate_predictions(test_preds)

    model_path = args.models_dir / "bearing_phm_pipeline.joblib"
    metrics_path = args.models_dir / "metrics.json"
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Test Set Evaluation ===")
    print(json.dumps(metrics, indent=2))
    print(f"\n[OK] Model saved -> {model_path}")
    print(f"[OK] Predictions saved -> {scored_path}")


if __name__ == "__main__":
    main()
