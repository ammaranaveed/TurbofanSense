"""Tests for the Optuna tuner (small search space so the tests stay fast)."""
from __future__ import annotations

import json

import optuna
import pytest
from mlflow import MlflowClient

from src.optimization.optuna_tuner import SEARCH_SPACE, suggest_settings, tune
from src.tracking.mlflow_logger import TrackingConfig
from src.training.pipeline import RunSettings
from src.utils.config import load_config

TINY_SPACE = {
    "learning_rate": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True},
    "batch_size": {"type": "categorical", "choices": [64]},
    "hidden_size": {"type": "categorical", "choices": [8, 16]},
    "num_layers": {"type": "int", "low": 1, "high": 2},
    "dropout": {"type": "float", "low": 0.0, "high": 0.2, "step": 0.1},
    "window_size": {"type": "categorical", "choices": [20, 30]},
}


@pytest.fixture()
def tiny_config():
    config = load_config()
    config["training"].update({"early_stopping_patience": 2})
    return config


def test_suggested_values_stay_inside_the_search_space():
    base = RunSettings.from_config(load_config())
    study = optuna.create_study()
    for _ in range(15):
        trial = study.ask()
        settings = suggest_settings(trial, base)
        assert 1e-4 <= settings.learning_rate <= 5e-3 and 1e-6 <= settings.weight_decay <= 1e-2
        assert settings.batch_size in (64, 128, 256) and settings.hidden_size in (32, 64, 96, 128)
        assert 1 <= settings.num_layers <= 3 and 0.0 <= settings.dropout <= 0.5
        assert settings.window_size in (20, 30, 40, 50)
        assert settings.architecture == base.architecture and settings.subset == base.subset  # untouched
        study.tell(trial, 1.0)


def test_search_space_covers_all_required_hyperparameters():
    assert set(SEARCH_SPACE) == {"learning_rate", "weight_decay", "batch_size", "hidden_size",
                                 "num_layers", "dropout", "window_size"}


def test_unknown_search_space_type_is_rejected():
    study = optuna.create_study()
    with pytest.raises(ValueError, match="Unknown search-space type"):
        suggest_settings(study.ask(), RunSettings(), {"x": {"type": "banana"}})


def test_tuning_writes_study_files_mlflow_runs_and_never_uses_the_test_set(synthetic_raw_dir, tmp_path, tiny_config):
    tracking = TrackingConfig(
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", experiment_name="pytest_optuna",
        artifact_location=(tmp_path / "mlartifacts").as_uri())
    storage = f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}"
    baseline = tmp_path / "baseline.csv"
    baseline.write_text("subset,architecture,val_rmse,test_rmse,test_mae,test_nasa_score\n"
                        "FD001,lstm,99.0,99.0,99.0,999.0\n", encoding="utf-8")
    common = dict(epochs=2, tracking=tracking, storage=storage, raw_dir=synthetic_raw_dir,
                  artifacts_root=tmp_path / "runs", results_dir=tmp_path / "results", figures_dir=tmp_path / "figs",
                  baseline_csv=baseline, search_space=TINY_SPACE)

    outcome = tune(tiny_config, "FD001", "lstm", 3, **common)
    assert outcome.n_trials_total == 3 and len(outcome.study.trials) == 3
    assert set(outcome.best_params) == set(TINY_SPACE)
    assert outcome.final is not None and outcome.final.test_metrics is not None
    for key in ("trials", "best_params", "history_plot", "summary_md", "summary_json"):
        assert outcome.files[key].is_file(), key
    best = json.loads(outcome.files["best_params"].read_text())
    assert best["best_params"] == outcome.best_params and best["architecture"] == "lstm"
    verdict = outcome.summary["verdict"]
    assert verdict.startswith("Validation RMSE changed") or "did NOT" in verdict
    assert "99.00" in verdict  # compared against the baseline row we wrote above

    client = MlflowClient(tracking_uri=tracking.tracking_uri)
    runs = client.search_runs([client.get_experiment_by_name("pytest_optuna").experiment_id])
    parent = next(r for r in runs if r.data.tags.get("run_type") == "optuna_parent")
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
    trials = [r for r in children if r.data.tags.get("run_type") == "optuna_trial"]
    finals = [r for r in children if r.data.tags.get("run_type") == "optuna_final"]
    assert len(trials) == 3 and len(finals) == 1
    for run in trials:  # the official test set must stay untouched during tuning
        assert not any(key.startswith("test_") for key in run.data.metrics)
        assert "val_rmse" in run.data.metrics
    assert "test_rmse" in finals[0].data.metrics

    # resuming: asking for the same total runs nothing new, a bigger total adds trials
    again = tune(tiny_config, "FD001", "lstm", 3, run_final=False, **common)
    assert len(again.study.trials) == 3
    more = tune(tiny_config, "FD001", "lstm", 4, run_final=False, **common)
    assert len(more.study.trials) == 4


def test_invalid_trial_count_is_rejected(synthetic_raw_dir, tiny_config):
    with pytest.raises(ValueError, match="n_trials"):
        tune(tiny_config, "FD001", "lstm", 0, raw_dir=synthetic_raw_dir)