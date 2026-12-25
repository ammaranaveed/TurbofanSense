"""End-to-end smoke tests: data -> training -> evaluation -> MLflow -> reload."""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pytest
import torch
from mlflow import MlflowClient

from src.tracking.mlflow_logger import TrackingConfig, resolve_tracking_uri
from src.training.pipeline import RunSettings, run_experiment
from src.utils.config import load_config

SMALL = dict(epochs=2, hidden_size=8, num_layers=1, batch_size=64, patience=5, window_size=30)


@pytest.fixture()
def tracking(tmp_path):
    return TrackingConfig(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        experiment_name="pytest_experiment",
        artifact_location=(tmp_path / "mlartifacts").as_uri(),
    )


def test_run_settings_from_config_and_overrides():
    settings = RunSettings.from_config(load_config(), architecture="cnn", epochs=7)
    assert settings.architecture == "cnn" and settings.epochs == 7
    assert settings.window_size == 30 and settings.rul_cap == 125
    with pytest.raises(ValueError, match="Unknown settings"):
        RunSettings.from_config(load_config(), banana=1)


def test_resolve_tracking_uri_makes_sqlite_path_absolute():
    resolved = resolve_tracking_uri("sqlite:///mlflow.db")
    assert resolved.startswith("sqlite:///") and resolved.endswith("/mlflow.db")
    assert resolved != "sqlite:///mlflow.db"
    assert resolve_tracking_uri("http://localhost:5000") == "http://localhost:5000"


@pytest.mark.parametrize("architecture", ["mlp", "cnn", "lstm"])
def test_smoke_run_without_mlflow(architecture, synthetic_raw_dir, tmp_path):
    settings = RunSettings.from_config(load_config(), architecture=architecture, **SMALL)
    result = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=tmp_path / "runs")
    assert result.run_id is None
    assert result.train_result.epochs_run == 2
    assert set(result.test_metrics) >= {"test_rmse", "test_mae", "test_nasa_score"}
    for relative in ("checkpoints/best_model.pt", "plots/training_curves.png", "plots/predicted_vs_actual.png",
                     "plots/residuals.png", "reports/per_engine_results.csv", "reports/evaluation_report.json",
                     "preprocessing/preprocessor.joblib", "preprocessing/metadata.json"):
        assert (result.run_dir / relative).is_file(), relative
    report = json.loads((result.run_dir / "reports" / "evaluation_report.json").read_text())
    assert report["test_rmse"] == pytest.approx(result.test_metrics["test_rmse"])


def test_tuning_mode_never_touches_the_test_set(synthetic_raw_dir, tmp_path):
    settings = RunSettings.from_config(load_config(), architecture="mlp", **SMALL)
    result = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=tmp_path / "runs",
                            evaluate_test=False)
    assert result.test_metrics is None and "val_rmse" in result.val_metrics
    assert not (result.run_dir / "reports" / "per_engine_results.csv").exists()


def test_mlflow_run_logs_params_metrics_artifacts_and_reloadable_model(synthetic_raw_dir, tmp_path, tracking):
    settings = RunSettings.from_config(load_config(), architecture="lstm", **SMALL)
    result = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=tmp_path / "runs",
                            tracking=tracking, registered_model_name="TestRUL")

    client = MlflowClient(tracking_uri=tracking.tracking_uri)
    run = client.get_run(result.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["architecture"] == "lstm" and run.data.params["hidden_size"] == "8"
    for key in ("train_loss", "val_loss", "val_rmse", "val_mae", "test_rmse", "test_mae",
                "test_nasa_score", "best_epoch"):
        assert key in run.data.metrics, key
    assert len(client.get_metric_history(result.run_id, "val_loss")) == 2  # one point per epoch
    names = {a.path for a in client.list_artifacts(result.run_id)}
    assert {"checkpoints", "plots", "preprocessing", "reports"} <= names

    mlflow.set_tracking_uri(tracking.tracking_uri)
    reloaded = mlflow.pytorch.load_model(f"runs:/{result.run_id}/model").eval()
    X = result.prepared.X_test[:4]
    with torch.no_grad():
        expected = result.model.eval()(torch.from_numpy(X)).numpy()
        actual = reloaded(torch.from_numpy(X)).numpy()
    assert np.allclose(expected, actual, atol=1e-5)
    assert client.get_registered_model("TestRUL").name == "TestRUL"
    assert len(client.search_model_versions("name='TestRUL'")) == 1


def test_nested_child_runs_share_a_parent(synthetic_raw_dir, tmp_path, tracking):
    from src.tracking.mlflow_logger import setup_mlflow
    setup_mlflow(tracking)
    settings = RunSettings.from_config(load_config(), architecture="mlp", **SMALL)
    with mlflow.start_run(run_name="parent") as parent:
        child = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=tmp_path / "runs",
                               tracking=tracking, nested=True, log_model=False)
    run = MlflowClient(tracking_uri=tracking.tracking_uri).get_run(child.run_id)
    assert run.data.tags["mlflow.parentRunId"] == parent.info.run_id


def test_mismatched_prepared_data_is_rejected(synthetic_raw_dir, tmp_path):
    settings = RunSettings.from_config(load_config(), architecture="mlp", **SMALL)
    prepared = run_experiment(settings, raw_dir=synthetic_raw_dir, artifacts_root=tmp_path / "r").prepared
    with pytest.raises(ValueError, match="does not match"):
        run_experiment(settings.with_changes(window_size=20), prepared=prepared, artifacts_root=tmp_path / "r")


def test_missing_dataset_gives_clear_error(tmp_path):
    from src.data.loader import DatasetFileError
    settings = RunSettings.from_config(load_config(), **SMALL)
    with pytest.raises(DatasetFileError, match="Could not find all 12"):
        run_experiment(settings, raw_dir=tmp_path, artifacts_root=tmp_path / "r")