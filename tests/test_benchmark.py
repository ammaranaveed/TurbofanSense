"""Tests for the benchmark runner and the comparison report."""
from __future__ import annotations

import pandas as pd
import pytest
from mlflow import MlflowClient

from src.tracking.mlflow_logger import TrackingConfig
from src.training.benchmark import run_benchmark, summarise
from src.utils.config import load_config
from src.utils.reporting import (
    append_result, best_by_validation, build_summary_markdown, group_means, load_results,
)


def fake_row(subset, architecture, val, test, nasa=100.0):
    return {"subset": subset, "architecture": architecture, "val_rmse": val, "test_rmse": test,
            "test_mae": test * 0.8, "test_nasa_score": nasa, "train_seconds": 5.0}


@pytest.fixture()
def fake_results():
    rows = [fake_row("FD001", "mlp", 20, 25), fake_row("FD001", "cnn", 15, 22), fake_row("FD001", "lstm", 12, 19),
            fake_row("FD002", "mlp", 30, 35), fake_row("FD002", "cnn", 28, 31), fake_row("FD002", "lstm", 29, 30)]
    return pd.DataFrame(rows)


def test_best_model_is_chosen_by_validation_not_test(fake_results):
    fake_results.loc[(fake_results.subset == "FD002") & (fake_results.architecture == "cnn"), "test_rmse"] = 99
    best = best_by_validation(fake_results).set_index("subset")
    assert best.loc["FD001", "architecture"] == "lstm"
    assert best.loc["FD002", "architecture"] == "cnn"  # best validation, even though its test RMSE is bad


def test_append_result_replaces_older_run_of_same_model(tmp_path):
    path = tmp_path / "results.csv"
    append_result(path, fake_row("FD001", "mlp", 20, 25))
    append_result(path, fake_row("FD001", "mlp", 10, 15))
    append_result(path, fake_row("FD001", "cnn", 12, 16))
    table = load_results(path)
    assert len(table) == 2 and table.loc[table.architecture == "mlp", "val_rmse"].iloc[0] == 10


def test_load_results_of_missing_file_is_empty(tmp_path):
    assert load_results(tmp_path / "nothing.csv").empty


def test_group_means_by_operating_conditions(fake_results):
    table = group_means(fake_results, "operating_conditions")
    assert list(table.index) == [1, 6]
    assert table.loc[1, "mlp"] == 25 and table.loc[6, "lstm"] == 30


def test_summary_markdown_contains_real_numbers(fake_results):
    text = build_summary_markdown(fake_results)
    assert "Best model per subset" in text and "FD001" in text and "lstm" in text
    assert "19.00" in text  # the measured FD001 LSTM test RMSE appears in the table


def test_empty_results_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        best_by_validation(pd.DataFrame())
    with pytest.raises(ValueError, match="Run the benchmark"):
        summarise(tmp_path / "missing.csv")


def test_benchmark_creates_parent_and_child_runs_and_report(synthetic_raw_dir, tmp_path):
    config = load_config()
    config["training"].update({"batch_size": 64, "early_stopping_patience": 3})
    config["model"].update({"hidden_size": 8, "num_layers": 1})
    tracking = TrackingConfig(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        experiment_name="pytest_benchmark",
        artifact_location=(tmp_path / "mlartifacts").as_uri(),
    )
    csv = tmp_path / "results" / "benchmark_results.csv"
    results = run_benchmark(config, ["FD001", "FD002"], ["mlp", "cnn", "lstm"], epochs=2, tracking=tracking,
                            results_csv=csv, artifacts_root=tmp_path / "runs", raw_dir=synthetic_raw_dir)
    assert len(results) == 6 and set(results["subset"]) == {"FD001", "FD002"}
    assert results["test_rmse"].notna().all()

    files = summarise(csv, tracking=tracking, results_dir=tmp_path / "results", figures_dir=tmp_path / "figs")
    assert all(path.is_file() for path in files.values())

    client = MlflowClient(tracking_uri=tracking.tracking_uri)
    experiment = client.get_experiment_by_name("pytest_benchmark")
    runs = client.search_runs([experiment.experiment_id])
    parents = {r.info.run_name: r for r in runs if r.data.tags.get("run_type") == "benchmark_parent"}
    assert set(parents) == {"FD001-benchmark", "FD002-benchmark"}
    for subset in ("FD001", "FD002"):
        parent = parents[f"{subset}-benchmark"]
        children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
        assert sorted(c.info.run_name for c in children) == [f"{subset}-cnn", f"{subset}-lstm", f"{subset}-mlp"]
        assert parent.data.tags["best_architecture_by_val_rmse"] in {"mlp", "cnn", "lstm"}
    assert any(r.info.run_name == "benchmark-summary" for r in runs)


def test_benchmark_without_mlflow_still_writes_results(synthetic_raw_dir, tmp_path):
    config = load_config()
    config["model"].update({"hidden_size": 8, "num_layers": 1})
    csv = tmp_path / "r.csv"
    results = run_benchmark(config, ["FD003"], ["mlp"], epochs=2, tracking=None, results_csv=csv,
                            artifacts_root=tmp_path / "runs", raw_dir=synthetic_raw_dir)
    assert len(results) == 1 and pd.isna(results.loc[0, "mlflow_run_id"])  # nothing was logged to MLflow