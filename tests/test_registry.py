"""Tests for model selection, the MLflow Model Registry and fresh-process prediction."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.data.loader import load_rul, load_test
from src.inference.predictor import RULPredictor
from src.tracking.mlflow_logger import TrackingConfig
from src.tracking.registry import (
    Candidate, alias_for, choose_best, collect_candidates, register_best, selection_report,
)
from src.training.benchmark import run_benchmark
from src.utils.config import PROJECT_ROOT, load_config


def candidate(label, val, test, arch="lstm", run_id="abc"):
    return Candidate("FD001", arch, label, run_id, val, test, 10.0, 100.0, 30)


# ------------------------------ selection (no MLflow) ---------------------- #
def test_best_candidate_is_chosen_by_validation_not_test():
    best = choose_best([candidate("default", 13.0, 10.0), candidate("tuned", 11.0, 20.0, run_id="t")])
    assert best.label == "tuned"  # lowest validation RMSE wins even though its test RMSE is worse


def test_choose_best_rejects_empty_list():
    with pytest.raises(ValueError):
        choose_best([])


def test_collect_candidates_reads_benchmark_and_tuning_files(tmp_path):
    pd.DataFrame([
        {"subset": "FD001", "architecture": "mlp", "val_rmse": 14.0, "test_rmse": 15.0, "test_mae": 11.0,
         "test_nasa_score": 300.0, "window_size": 30, "mlflow_run_id": "run_mlp"},
        {"subset": "FD001", "architecture": "lstm", "val_rmse": 13.0, "test_rmse": 15.0, "test_mae": 11.0,
         "test_nasa_score": 400.0, "window_size": 30, "mlflow_run_id": ""},  # not logged -> skipped
        {"subset": "FD002", "architecture": "mlp", "val_rmse": 9.0, "test_rmse": 9.0, "test_mae": 9.0,
         "test_nasa_score": 9.0, "window_size": 30, "mlflow_run_id": "other_subset"},
    ]).to_csv(tmp_path / "benchmark_results.csv", index=False)
    (tmp_path / "tuning_summary_FD001_lstm.json").write_text(json.dumps({
        "architecture": "lstm",
        "tuned": {"val_rmse": 10.8, "test_rmse": 15.7, "test_mae": 11.2, "test_nasa_score": 328.0,
                  "mlflow_run_id": "run_tuned", "settings": {"window_size": 50}}}), encoding="utf-8")
    found = collect_candidates("FD001", tmp_path)
    assert {(c.architecture, c.label, c.run_id) for c in found} == {("mlp", "default", "run_mlp"),
                                                                    ("lstm", "tuned", "run_tuned")}
    assert choose_best(found).label == "tuned"


def test_collect_candidates_without_results_gives_clear_error(tmp_path):
    with pytest.raises(ValueError, match="benchmark"):
        collect_candidates("FD001", tmp_path)


def test_alias_name():
    assert alias_for("FD004") == "champion_fd004"


# ------------------------------ registry + predictor ----------------------- #
@pytest.fixture(scope="module")
def registered(synthetic_raw_dir, tmp_path_factory):
    """Run a tiny benchmark, then register the best FD001 model in a temporary registry."""
    tmp = tmp_path_factory.mktemp("registry")
    config = load_config()
    config["model"].update({"hidden_size": 8, "num_layers": 1})
    tracking = TrackingConfig(
        tracking_uri=f"sqlite:///{(tmp / 'mlflow.db').as_posix()}", experiment_name="pytest_registry",
        registered_model_name="PytestRUL", artifact_location=(tmp / "mlartifacts").as_uri())
    results = run_benchmark(config, ["FD001"], ["mlp", "lstm"], epochs=2, tracking=tracking,
                            results_csv=tmp / "benchmark_results.csv", artifacts_root=tmp / "runs",
                            raw_dir=synthetic_raw_dir)
    best, version, candidates = register_best("FD001", tracking, tmp, extra_aliases=("champion",))
    return {"tracking": tracking, "tmp": tmp, "best": best, "version": version,
            "candidates": candidates, "results": results}


def test_best_model_is_registered_with_tags_and_aliases(registered):
    tracking, best = registered["tracking"], registered["best"]
    assert best.val_rmse == min(c.val_rmse for c in registered["candidates"])
    client = MlflowClient(tracking_uri=tracking.tracking_uri)
    for alias in ("champion", "champion_fd001"):
        version = client.get_model_version_by_alias("PytestRUL", alias)
        assert version.run_id == best.run_id
        assert version.tags["subset"] == "FD001" and version.tags["architecture"] == best.architecture
    assert (registered["tmp"] / "model_selection_FD001.md").read_text().count("**chosen**") == 1


def test_registering_twice_does_not_create_a_duplicate_version(registered):
    best, version, _ = register_best("FD001", registered["tracking"], registered["tmp"])
    assert str(version.version) == str(registered["version"].version)
    client = MlflowClient(tracking_uri=registered["tracking"].tracking_uri)
    assert len(client.search_model_versions("name='PytestRUL'")) == 1


def test_selection_report_marks_the_chosen_model(registered):
    text = selection_report(registered["candidates"], registered["best"], registered["version"])
    assert "validation RMSE" in text and "champion_fd001" in text


def test_predictor_matches_the_training_pipeline(registered, synthetic_raw_dir):
    predictor = RULPredictor.from_registry("FD001", registered["tracking"])
    assert predictor.info.version == str(registered["version"].version)
    test, actual = load_test("FD001", synthetic_raw_dir), load_rul("FD001", synthetic_raw_dir)
    result = predictor.predict_engines(test)
    assert len(result) == len(actual) and (result["predicted_rul"] >= 0).all()
    from src.utils.metrics import rmse
    expected = registered["results"].query("mlflow_run_id == @registered['best'].run_id")["test_rmse"].iloc[0]
    assert rmse(actual.to_numpy(), result["predicted_rul"]) == pytest.approx(expected, abs=1e-3)


def test_predict_single_engine_pads_short_histories(registered, synthetic_raw_dir):
    predictor = RULPredictor.from_registry("FD001", registered["tracking"])
    test = load_test("FD001", synthetic_raw_dir)
    short = test[test["unit_id"] == 1]  # the synthetic fixture makes engine 1 only 12 cycles long
    assert len(short) < predictor.window_size
    value = predictor.predict_engine(short)
    assert isinstance(value, float) and value >= 0
    no_ids = short.drop(columns=["unit_id", "cycle"])  # id and cycle columns are optional
    assert predictor.predict_engine(no_ids) == pytest.approx(value)


def test_predictor_rejects_bad_input(registered, synthetic_raw_dir):
    predictor = RULPredictor.from_registry("FD001", registered["tracking"])
    test = load_test("FD001", synthetic_raw_dir)
    with pytest.raises(ValueError, match="empty"):
        predictor.predict_engine(test.iloc[0:0])
    with pytest.raises(ValueError, match="missing required columns"):
        predictor.predict_engine(test.drop(columns=["sensor_3"]))
    bad = test[test["unit_id"] == 2].copy()
    bad.iloc[0, bad.columns.get_loc("sensor_2")] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        predictor.predict_engine(bad)
    with pytest.raises(ValueError, match="exactly one engine"):
        predictor.predict_engine(test)


def test_missing_alias_gives_clear_error(registered):
    with pytest.raises(LookupError, match="register_model.py"):
        RULPredictor.from_registry("FD004", registered["tracking"])


def run_predict_script(registered, synthetic_raw_dir, *extra):
    """Start scripts/predict.py as a brand-new Python process."""
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / "predict.py"), "--subset", "FD001",
               "--tracking-uri", registered["tracking"].tracking_uri, "--model-name", "PytestRUL",
               "--raw-dir", str(synthetic_raw_dir), *extra]
    return subprocess.run(command, capture_output=True, text=True, cwd=PROJECT_ROOT)


def test_prediction_script_works_in_a_fresh_python_process(registered, synthetic_raw_dir):
    single = run_predict_script(registered, synthetic_raw_dir, "--engine", "2", "--json")
    assert single.returncode == 0, single.stderr
    output = json.loads(single.stdout)
    assert output["model"]["alias"] == "champion_fd001" and output["model"]["subset"] == "FD001"
    row = output["predictions"][0]
    assert row["unit_id"] == 2 and row["predicted_rul"] >= 0
    in_process = RULPredictor.from_registry("FD001", registered["tracking"]).predict_engine(
        load_test("FD001", synthetic_raw_dir).query("unit_id == 2"))
    assert row["predicted_rul"] == pytest.approx(in_process, abs=0.01)  # same answer in another process

    everything = run_predict_script(registered, synthetic_raw_dir, "--all-test", "--json")
    metrics = json.loads(everything.stdout)["metrics"]
    expected = registered["results"].query("mlflow_run_id == @registered['best'].run_id")["test_rmse"].iloc[0]
    assert metrics["rmse"] == pytest.approx(expected, abs=1e-3)


def test_prediction_script_reports_errors_cleanly(registered, synthetic_raw_dir, tmp_path):
    unknown_engine = run_predict_script(registered, synthetic_raw_dir, "--engine", "999")
    assert unknown_engine.returncode == 1 and "valid ids" in unknown_engine.stderr
    missing_model = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict.py"), "--subset", "FD004", "--engine", "1",
         "--tracking-uri", registered["tracking"].tracking_uri, "--model-name", "PytestRUL",
         "--raw-dir", str(synthetic_raw_dir)], capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert missing_model.returncode == 1 and "register_model.py" in missing_model.stderr
    assert "Traceback" not in missing_model.stderr


def test_prediction_script_reads_an_input_file(registered, synthetic_raw_dir, tmp_path):
    engine = load_test("FD001", synthetic_raw_dir).query("unit_id == 3")
    path = tmp_path / "engine.txt"
    engine.to_csv(path, sep=" ", header=False, index=False)
    result = run_predict_script(registered, synthetic_raw_dir, "--input", str(path), "--json")
    assert result.returncode == 0, result.stderr
    predicted = json.loads(result.stdout)["predictions"][0]["predicted_rul"]
    expected = RULPredictor.from_registry("FD001", registered["tracking"]).predict_engine(engine)
    assert predicted == pytest.approx(expected, abs=0.01)