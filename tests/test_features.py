"""Unit tests for PRONOSTIA signal processing and feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pronostia.features import (
    FREQ_BANDS,
    FS_HZ,
    TREND_BASE_COLS,
    add_trend_features,
    build_feature_dataset,
    extract_axis_features,
    extract_bearing_features,
    load_snapshot_csv,
    parse_bearing_condition,
    parse_snapshot_text,
    snapshot_feature_row,
)


def test_parse_bearing_condition() -> None:
    assert parse_bearing_condition("Bearing1_1") == 1
    assert parse_bearing_condition("Bearing2_3") == 2
    assert parse_bearing_condition("bearing3_2") == 3
    assert parse_bearing_condition("unknown_asset") == 1


@pytest.mark.parametrize("sep", [",", ";"])
def test_csv_and_text_parsers_comma_and_semicolon(tmp_path: Path, sep: str) -> None:
    n = 32
    lines = [f"9{sep}39{sep}39{sep}{i * 39}{sep}{0.1 * i:.5f}{sep}{-0.05 * i:.5f}" for i in range(n)]
    text = "\n".join(lines) + "\n"
    csv_path = tmp_path / "acc_00001.csv"
    csv_path.write_text(text, encoding="utf-8")

    h_file, v_file = load_snapshot_csv(csv_path)
    h_text, v_text = parse_snapshot_text(text)

    assert len(h_file) == n
    assert np.allclose(h_file, h_text)
    assert np.allclose(v_file, v_text)
    assert np.isclose(h_file[-1], 0.1 * (n - 1))
    assert np.isclose(v_file[-1], -0.05 * (n - 1))


def test_parse_snapshot_text_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty snapshot CSV"):
        parse_snapshot_text("   \n \t \n")


def test_extract_axis_features_invariants() -> None:
    t = np.arange(2560, dtype=np.float64) / FS_HZ
    x = 0.8 * np.sin(2 * np.pi * 120.0 * t) + 0.3 * np.sin(2 * np.pi * 3200.0 * t)

    feats = extract_axis_features(x, prefix="h")

    assert len(feats) == 18
    assert all(k.startswith("h_") for k in feats)
    assert all(np.isfinite(val) for val in feats.values())
    assert feats["h_rms"] > 0.0

    band_ratios = [feats[f"h_{name}_ratio"] for name, _, _ in FREQ_BANDS]
    assert all(0.0 <= ratio <= 1.0 for ratio in band_ratios)
    assert sum(band_ratios) <= 1.0001


def test_snapshot_feature_row_and_trend_features() -> None:
    t = np.arange(512, dtype=np.float64) / FS_HZ
    horiz = 0.5 * np.sin(2 * np.pi * 60.0 * t)
    vert = 0.4 * np.cos(2 * np.pi * 60.0 * t)

    rows = [snapshot_feature_row(horiz, vert, condition=2, snapshot_idx=idx) for idx in range(12)]
    df = add_trend_features(pd.DataFrame(rows))

    assert (df["condition"] == 2).all()
    assert (df["rpm"] == 1650.0).all()
    assert (df["load_n"] == 4200.0).all()

    for base_col in TREND_BASE_COLS:
        for suffix in ("_ewma", "_slope", "_rel"):
            col = f"{base_col}{suffix}"
            assert col in df.columns
            assert np.isfinite(df[col].to_numpy(dtype=np.float64)).all()
        assert np.allclose(df[f"{base_col}_rel"], 1.0, atol=1e-6)


def test_feature_dataset_and_missing_dir_error(
    trained_artifacts: dict[str, Any],
    tmp_path: Path,
) -> None:
    features_df: pd.DataFrame = trained_artifacts["features_df"]
    numeric_cols = [c for c in features_df.columns if pd.api.types.is_numeric_dtype(features_df[c])]
    assert np.isfinite(features_df[numeric_cols].to_numpy(dtype=np.float64)).all()

    for _, bdf in features_df.groupby(["split", "bearing"]):
        bdf_sorted = bdf.sort_values("snapshot_idx")
        assert np.isclose(bdf_sorted["rul_pct"].iloc[0], 1.0)
        assert np.isclose(bdf_sorted["rul_pct"].iloc[-1], 0.0)

    with pytest.raises(FileNotFoundError):
        build_feature_dataset(tmp_path / "empty")

    empty_bearing_dir = tmp_path / "Learning_set" / "Bearing1_9"
    empty_bearing_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        extract_bearing_features(empty_bearing_dir, "Learning_set")
