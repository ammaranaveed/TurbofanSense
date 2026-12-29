"""Tests for the NumPy inference engine, the bundle export and the FastAPI application."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from api.engine import INPUT_COLUMNS, Bundle, NumpyModel, health_status, validate_rows
from api.main import create_app
from src.data.loader import load_rul, load_test
from src.inference.export import (
    export_demo_engines, export_model, export_results, select_demo_engines, write_manifest,
)
from src.inference.predictor import RULPredictor
from src.training.pipeline import RunSettings, run_experiment
from src.utils.config import load_config

COMBOS = [("FD001", "mlp"), ("FD001", "cnn"), ("FD001", "lstm"),
          ("FD002", "mlp"), ("FD002", "cnn"), ("FD002", "lstm")]


@pytest.fixture(scope="module")
def trained(synthetic_raw_dir, tmp_path_factory):
    """Tiny trained PyTorch models (no MLflow) for single- and multi-condition subsets."""
    out = {}
    root = tmp_path_factory.mktemp("runs")
    for subset, architecture in COMBOS:
        settings = RunSettings.from_config(load_config(), subset=subset, architecture=architecture, epochs=2,
                                           hidden_size=8, num_layers=2, batch_size=64, patience=5)
        out[(subset, architecture)] = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=root)
    return out


def torch_predictor(result) -> RULPredictor:
    return RULPredictor(result.model, result.prepared.preprocessor, result.prepared.metadata)


@pytest.fixture(scope="module")
def bundle_dir(trained, synthetic_raw_dir, tmp_path_factory):
    """A real exported bundle: FD001 with an LSTM and FD002 with a CNN."""
    out = tmp_path_factory.mktemp("bundle")
    entries = {}
    for subset, architecture in (("FD001", "lstm"), ("FD002", "cnn")):
        entries[subset] = export_model(subset, torch_predictor(trained[(subset, architecture)]), out,
                                       metrics={"val_rmse": 1.0, "test_rmse": 2.0},
                                       registry={"name": "X", "version": "1", "alias": f"champion_{subset.lower()}"})
        export_demo_engines(subset, load_test(subset, synthetic_raw_dir), load_rul(subset, synthetic_raw_dir), out, n=4)
    write_manifest(out, entries, "X")
    (out / "results.json").write_text(json.dumps({"benchmark": []}), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def client(bundle_dir):
    return TestClient(create_app(bundle_dir))


# ------------------------------ numpy == torch ----------------------------- #
@pytest.mark.parametrize("combo", COMBOS)
def test_numpy_network_matches_pytorch(trained, bundle_dir, combo):
    model = trained[combo].model.eval()
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    x = np.random.default_rng(0).normal(size=(9, 30, model.n_features)).astype("float32")
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    actual = NumpyModel(combo[1], weights, 30)(x)
    assert np.allclose(expected, actual, atol=1e-4), np.abs(expected - actual).max()


@pytest.mark.parametrize("combo", COMBOS)
def test_full_pipeline_matches_the_registry_predictor(trained, synthetic_raw_dir, tmp_path, combo):
    """Preprocessing + window padding + model in NumPy equal the PyTorch RULPredictor."""
    subset, architecture = combo
    result = trained[combo]
    reference = torch_predictor(result)
    entry = export_model(subset, reference, tmp_path)
    write_manifest(tmp_path, {subset: entry}, "X")
    bundle = Bundle.load(tmp_path)
    test = load_test(subset, synthetic_raw_dir)
    expected = reference.predict_engines(test).set_index("unit_id")["predicted_rul"]
    for unit, group in test.groupby("unit_id"):  # includes the 12-cycle engine that needs padding
        rows = validate_rows(group.sort_values("cycle")[INPUT_COLUMNS].to_numpy())
        assert bundle.predictor(subset).predict_last(rows) == pytest.approx(expected[unit], abs=1e-3)


def test_trajectory_is_consistent_with_single_predictions(trained, bundle_dir):
    bundle = Bundle.load(bundle_dir)
    engine = bundle.demo_engines("FD001")["engines"][-1]
    rows = validate_rows(engine["rows"])
    predictor = bundle.predictor("FD001")
    trajectory = predictor.trajectory(rows)
    assert trajectory.shape == (len(rows),) and (trajectory >= 0).all()
    assert trajectory[-1] == pytest.approx(predictor.predict_last(rows), abs=1e-4)
    for end in (0, 5, len(rows) // 2):  # a prefix of the history gives the same answer
        assert trajectory[end] == pytest.approx(predictor.predict_last(rows[: end + 1]), abs=1e-4)


def test_demo_engines_are_lossless_and_spread_over_the_rul_range(synthetic_raw_dir, bundle_dir):
    actual = load_rul("FD001", synthetic_raw_dir)
    chosen = select_demo_engines(actual, 3)
    values = sorted(actual[chosen])
    assert len(chosen) == 3 and values[0] == actual.min() and values[-1] == actual.max()
    data = json.loads(gzip.open(bundle_dir / "engines_FD001.json.gz", "rt").read())
    original = load_test("FD001", synthetic_raw_dir)
    engine = data["engines"][0]
    expected = original[original["unit_id"] == engine["unit_id"]].sort_values("cycle")[INPUT_COLUMNS].to_numpy()
    assert np.allclose(np.array(engine["rows"]), expected, atol=1e-4)


# ------------------------------ helpers ------------------------------------ #
def test_health_status_bands():
    assert [health_status(v)["key"] for v in (130, 80, 79.9, 40, 39, 15, 14.9, 0)] == [
        "healthy", "healthy", "watch", "watch", "warning", "warning", "critical", "critical"]


def test_validate_rows_rejects_bad_tables():
    good = np.zeros((5, 24))
    assert validate_rows(good).shape == (5, 24)
    for bad in (np.zeros((5, 20)), np.zeros((0, 24)), np.full((3, 24), np.nan), [["a"] * 24], np.zeros((3001, 24))):
        with pytest.raises(ValueError):
            validate_rows(bad)


def test_export_results_reads_the_report_files(tmp_path):
    pd.DataFrame([{"subset": "FD001", "architecture": "lstm", "n_parameters": 1, "best_epoch": 3, "epochs_run": 5,
                   "train_seconds": 2.0, "val_rmse": 1.0, "val_mae": 1.0, "test_rmse": 2.0, "test_mae": 1.5,
                   "test_nasa_score": 10.0, "test_capped_rmse": 1.9}]).to_csv(tmp_path / "benchmark_results.csv", index=False)
    (tmp_path / "tuning_summary_FD001_lstm.json").write_text(json.dumps({
        "subset": "FD001", "architecture": "lstm", "n_trials": 2, "best_params": {"hidden_size": 32},
        "best_validation_rmse": 1.5, "baseline": {"val_rmse": 2.0},
        "tuned": {"val_rmse": 1.5, "test_rmse": 2.5, "test_mae": 1.0, "test_nasa_score": 5.0, "run_dir": "x"},
        "verdict": "ok"}), encoding="utf-8")
    pd.DataFrame([{"number": 0, "value": 1.5, "state": "COMPLETE", "params_hidden_size": 32}]).to_csv(
        tmp_path / "optuna_trials_FD001_lstm.csv", index=False)
    results = export_results(tmp_path, tmp_path)
    assert results["benchmark"][0]["test_rmse"] == 2.0
    assert results["tuning"][0]["trials"][0]["params"] == {"hidden_size": 32}
    assert "run_dir" not in results["tuning"][0]["tuned"]


# ------------------------------ the API ------------------------------------ #
def test_health_and_root(client):
    assert client.get("/").json()["docs"] == "/docs"
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["subsets"] == ["FD001", "FD002"]


def test_overview_contains_models_and_columns(client):
    data = client.get("/api/overview").json()
    assert set(data["manifest"]["subsets"]) == {"FD001", "FD002"}
    assert data["input_columns"] == INPUT_COLUMNS
    assert data["manifest"]["subsets"]["FD001"]["architecture"] == "lstm"


def test_fleet_lists_demo_engines_with_status(client):
    data = client.get("/api/fleet/FD001").json()
    assert len(data["engines"]) == 4 and data["model"]["window_size"] == 30
    for engine in data["engines"]:
        assert engine["predicted_rul"] >= 0 and engine["status"]["key"] in {"healthy", "watch", "warning", "critical"}
        assert engine["error"] == pytest.approx(engine["predicted_rul"] - engine["actual_rul"], abs=0.01)
        assert 1 <= len(engine["sparkline"]) <= 40
        assert engine["sparkline"][-1] == pytest.approx(engine["predicted_rul"], abs=0.1)  # ends at the prediction


def test_engine_detail_arrays_line_up(client):
    unit = client.get("/api/fleet/FD002").json()["engines"][0]["unit_id"]
    detail = client.get(f"/api/engines/FD002/{unit}").json()
    n = len(detail["cycles"])
    assert len(detail["trajectory"]) == len(detail["implied_actual"]) == len(detail["regimes"]) == n
    assert detail["implied_actual"][-1] == detail["actual_rul"]
    assert len(detail["rows"]) == n and len(detail["rows"][0]) == 24
    assert set(detail["raw"]) == set(detail["features"]) == set(detail["normalised"])
    assert all(len(v) == n for v in detail["raw"].values())
    assert detail["model"]["condition_aware"] is True and max(detail["regimes"]) > 0


def test_unknown_subset_and_engine_give_404(client):
    assert client.get("/api/fleet/FD009").status_code == 404
    assert client.get("/api/fleet/FD003").status_code == 404  # not in this test bundle
    assert client.get("/api/engines/FD001/99999").status_code == 404


def test_predict_matches_the_fleet_prediction(client, bundle_dir):
    engine = json.loads(gzip.open(bundle_dir / "engines_FD001.json.gz", "rt").read())["engines"][1]
    readings = [dict(zip(INPUT_COLUMNS, row)) for row in engine["rows"]]
    response = client.post("/api/predict", json={"subset": "FD001", "readings": readings})
    assert response.status_code == 200
    body = response.json()
    fleet = {e["unit_id"]: e for e in client.get("/api/fleet/FD001").json()["engines"]}
    assert body["predicted_rul"] == pytest.approx(fleet[engine["unit_id"]]["predicted_rul"], abs=0.01)
    assert body["cycles_observed"] == len(readings) and len(body["trajectory"]) == len(readings)
    assert body["predicted_rul"] >= 0 and body["status"]["key"]


def test_predict_without_trajectory_and_short_history_is_padded(client):
    row = dict(zip(INPUT_COLUMNS, [0.5] * 24))
    body = client.post("/api/predict", json={"subset": "fd001", "readings": [row], "include_trajectory": False}).json()
    assert body["padded"] is True and "trajectory" not in body and body["predicted_rul"] >= 0


def test_predict_validation_errors(client):
    row = dict(zip(INPUT_COLUMNS, [0.5] * 24))
    incomplete = {k: v for k, v in row.items() if k != "sensor_7"}
    assert client.post("/api/predict", json={"subset": "FD001", "readings": [incomplete]}).status_code == 422
    assert client.post("/api/predict", json={"subset": "FD001", "readings": []}).status_code == 422
    assert client.post("/api/predict", json={"subset": "FD001", "readings": [dict(row, sensor_2="abc")]}).status_code == 422
    assert client.post("/api/predict", json={"subset": "FD001"}).status_code == 422
    assert client.post("/api/predict", json={"subset": "FD777", "readings": [row]}).status_code == 404
    too_many = [row] * 3001
    assert client.post("/api/predict", json={"subset": "FD001", "readings": too_many}).status_code == 422


def test_cors_headers_are_present(client):
    response = client.get("/api/health", headers={"Origin": "https://example.vercel.app"})
    assert response.headers["access-control-allow-origin"] in ("*", "https://example.vercel.app")


def test_app_without_a_bundle_degrades_gracefully(tmp_path):
    broken = TestClient(create_app(tmp_path / "missing"))
    assert broken.get("/api/health").json()["status"] == "degraded"
    assert broken.get("/api/overview").status_code == 503
    assert broken.get("/").status_code == 200
