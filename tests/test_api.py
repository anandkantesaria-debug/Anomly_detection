"""Contract, batch-parity, and session tests for the FastAPI inference service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from pronostia.api import _sessions, _sessions_lock, app, reset_model_cache
from pronostia.features import load_snapshot_csv

NON_FEATURE_COLS = {
    "split",
    "bearing",
    "file_name",
    "rul_min",
    "rul_pct",
    "health_index_raw",
    "health_index",
    "pred_rul_pct",
    "pred_rul_min",
    "alert_state",
    "failure_flag",
}


@pytest.fixture(autouse=True)
def _isolated_api_state(
    trained_artifacts: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    monkeypatch.setenv("PRONOSTIA_MODEL_PATH", str(trained_artifacts["model_path"]))
    reset_model_cache()
    with _sessions_lock:
        _sessions.clear()
    yield
    with _sessions_lock:
        _sessions.clear()
    reset_model_cache()


def test_root_and_health_ok() -> None:
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["health"] == "/health"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_feature_cols"] == 57


def test_health_ok_and_predict_503_when_model_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRONOSTIA_MODEL_PATH", str(tmp_path / "missing.joblib"))
    reset_model_cache()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "model_missing"
    assert body["model_loaded"] is False
    assert body["n_feature_cols"] == 0

    r_pred = client.post(
        "/predict/snapshot",
        json={"bearing_id": "b1", "condition": 1, "horiz": [0.1] * 256, "vert": [0.1] * 256},
    )
    assert r_pred.status_code == 503


def test_predict_features_exact_batch_parity(trained_artifacts: dict[str, Any]) -> None:
    scored_df: pd.DataFrame = trained_artifacts["scored_df"]
    b13 = (
        scored_df[(scored_df["split"] == "Full_Test_Set") & (scored_df["bearing"] == "Bearing1_3")]
        .sort_values("snapshot_idx")
        .reset_index(drop=True)
    )
    feat_cols = [c for c in b13.columns if c not in NON_FEATURE_COLS]
    rows = b13[feat_cols].astype(float).to_dict(orient="records")

    client = TestClient(app)
    resp = client.post(
        "/predict/features",
        json={
            "bearing_id": "Bearing1_3",
            "condition": int(b13["condition"].iloc[0]),
            "rows": rows,
            "return_all": True,
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["n_rows"] == len(b13)
    assert len(payload["trajectory"]) == len(b13)

    latest = payload["latest"]
    ref = b13.iloc[-1]
    assert abs(latest["health_index"] - float(ref["health_index"])) < 1e-6
    assert abs(latest["pred_rul_pct"] - float(ref["pred_rul_pct"])) < 1e-6
    assert abs(latest["pred_rul_min"] - float(ref["pred_rul_min"])) < 1e-6
    assert latest["alert_state"] == str(ref["alert_state"])


def test_predict_snapshot_sessions_and_semicolon_csv(trained_artifacts: dict[str, Any]) -> None:
    raw_dir: Path = trained_artifacts["raw_dir"]
    client = TestClient(app)

    for idx in range(1, 4):
        h, v = load_snapshot_csv(raw_dir / "Full_Test_Set" / "Bearing1_3" / f"acc_{idx:05d}.csv")
        r = client.post(
            "/predict/snapshot",
            json={"bearing_id": "stream_13", "condition": 1, "horiz": h.tolist(), "vert": v.tolist()},
        )
        assert r.status_code == 200, r.text
        assert r.json()["snapshots_in_session"] == idx

    r_sess = client.get("/sessions")
    assert r_sess.status_code == 200
    assert r_sess.json() == {"stream_13": 3}

    h1, v1 = load_snapshot_csv(raw_dir / "Full_Test_Set" / "Bearing1_3" / "acc_00001.csv")
    r_mismatch = client.post(
        "/predict/snapshot",
        json={"bearing_id": "stream_13", "condition": 2, "horiz": h1.tolist(), "vert": v1.tolist()},
    )
    assert r_mismatch.status_code == 409

    semicolon_csv = "\n".join(
        f"9;39;39;{i * 100};{0.25 if i % 2 == 0 else -0.25:.5f};{0.15 if i % 3 == 0 else -0.15:.5f}"
        for i in range(512)
    )
    r_csv = client.post(
        "/predict/snapshot/csv",
        data={"bearing_id": "semi_14", "condition": "1"},
        files={"file": ("acc_00001.csv", semicolon_csv.encode("utf-8"), "text/csv")},
    )
    assert r_csv.status_code == 200, r_csv.text
    assert r_csv.json()["bearing_id"] == "semi_14"

    r_del_true = client.delete("/sessions/stream_13")
    assert r_del_true.status_code == 200
    assert r_del_true.json() == {"bearing_id": "stream_13", "deleted": True}

    r_del_false = client.delete("/sessions/stream_13")
    assert r_del_false.status_code == 200
    assert r_del_false.json() == {"bearing_id": "stream_13", "deleted": False}


def test_validation_errors_422() -> None:
    client = TestClient(app)

    r_short = client.post(
        "/predict/snapshot",
        json={"bearing_id": "bad", "condition": 1, "horiz": [0.0] * 10, "vert": [0.0] * 10},
    )
    assert r_short.status_code == 422

    r_len_mismatch = client.post(
        "/predict/snapshot",
        json={"bearing_id": "bad", "condition": 1, "horiz": [0.0] * 256, "vert": [0.0] * 300},
    )
    assert r_len_mismatch.status_code == 422

    r_cond = client.post(
        "/predict/snapshot",
        json={"bearing_id": "bad", "condition": 5, "horiz": [0.0] * 256, "vert": [0.0] * 256},
    )
    assert r_cond.status_code == 422

    r_missing_cols = client.post(
        "/predict/features",
        json={"bearing_id": "bad", "condition": 1, "rows": [{"h_rms": 1.0}]},
    )
    assert r_missing_cols.status_code == 422

    r_empty_csv = client.post(
        "/predict/snapshot/csv",
        data={"bearing_id": "empty", "condition": "1"},
        files={"file": ("acc_00001.csv", b"   \n  ", "text/csv")},
    )
    assert r_empty_csv.status_code == 422
