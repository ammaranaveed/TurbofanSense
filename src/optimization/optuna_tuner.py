"""Hyperparameter search with Optuna, tracked in MLflow with nested runs.

* The objective is the VALIDATION RMSE. The official test set is never used
  while tuning (``evaluate_test=False``).
* Every trial is stored in a persistent SQLite study, so tuning can be resumed.
* After the search, the best parameters are retrained once ("final tuned run")
  and compared with the default (benchmark) settings.
"""
from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd

from src.data.preprocessing import PreparedData, build_prepared_data
from src.tracking.mlflow_logger import TrackingConfig, resolve_tracking_uri, setup_mlflow
from src.training.pipeline import ExperimentResult, RunSettings, run_experiment
from src.utils.config import PROJECT_ROOT
from src.utils.reporting import load_results

logger = logging.getLogger(__name__)
DEFAULT_BASELINE_CSV = PROJECT_ROOT / "reports" / "results" / "benchmark_results.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Search space (also saved with the results, so it can be shown in the viva).
SEARCH_SPACE: dict[str, dict] = {
    "learning_rate": {"type": "float", "low": 1e-4, "high": 5e-3, "log": True},
    "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": True},
    "batch_size": {"type": "categorical", "choices": [64, 128, 256]},
    "hidden_size": {"type": "categorical", "choices": [32, 64, 96, 128]},
    "num_layers": {"type": "int", "low": 1, "high": 3},
    "dropout": {"type": "float", "low": 0.0, "high": 0.5, "step": 0.1},
    "window_size": {"type": "categorical", "choices": [20, 30, 40, 50]},
}


def suggest_settings(trial: optuna.Trial, base: RunSettings, space: dict[str, dict] = SEARCH_SPACE) -> RunSettings:
    """Ask Optuna for one combination of hyperparameters."""
    changes: dict = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            value = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False),
                                        step=spec.get("step"))
            changes[name] = round(value, 6) if spec.get("step") else value
        elif kind == "int":
            changes[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif kind == "categorical":
            changes[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type '{kind}' for '{name}'.")
    return base.with_changes(**changes)


@dataclass
class TuningOutcome:
    """Everything produced by one tuning session."""

    study: optuna.Study
    best_params: dict
    best_value: float
    n_trials_total: int
    baseline: dict | None
    final: ExperimentResult | None
    files: dict[str, Path]
    summary: dict


# ----------------------------------------------------------------------------- #
# Plots and exports
# ----------------------------------------------------------------------------- #
def plot_optimization_history(trials: pd.DataFrame, path: Path, baseline_val_rmse: float | None = None) -> Path:
    """Validation RMSE of every trial and the best value found so far."""
    done = trials[trials["state"] == "COMPLETE"].sort_values("number")
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(done["number"], done["value"], "o", color="#2f6db5", label="trial")
    axis.plot(done["number"], done["value"].cummin(), "-", color="#d9622b", label="best so far")
    if baseline_val_rmse is not None:
        axis.axhline(baseline_val_rmse, color="gray", linestyle="--", label="default settings (benchmark)")
    axis.set_xlabel("trial number")
    axis.set_ylabel("validation RMSE (cycles)")
    axis.set_title("Optuna optimisation history")
    axis.legend()
    axis.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_param_importance(study: optuna.Study, path: Path) -> Path | None:
    """Bar chart of how much each hyperparameter mattered (needs enough trials)."""
    try:
        importances = optuna.importance.get_param_importances(study)
    except (ValueError, RuntimeError) as error:
        logger.warning("Parameter importance skipped: %s", error)
        return None
    names, values = list(importances.keys())[::-1], list(importances.values())[::-1]
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.barh(names, values, color="#2f6db5")
    axis.set_xlabel("relative importance")
    axis.set_title("Hyperparameter importance (from the finished trials)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _baseline_row(baseline_csv: Path | str, subset: str, architecture: str) -> dict | None:
    """Default-settings result of the benchmark for the same subset and model."""
    table = load_results(baseline_csv)
    if table.empty:
        return None
    match = table[(table["subset"] == subset) & (table["architecture"] == architecture)]
    if match.empty:
        return None
    row = match.iloc[0]
    return {key: float(row[key]) for key in ("val_rmse", "test_rmse", "test_mae", "test_nasa_score")}


def _summary_markdown(summary: dict) -> str:
    base, tuned = summary["baseline"], summary["tuned"]
    lines = [f"# Tuning summary: {summary['architecture'].upper()} on {summary['subset']}", "",
             f"Trials finished: {summary['n_trials']} (objective: validation RMSE, test set not used).", "",
             "## Best hyperparameters", "", "| parameter | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["best_params"].items()]
    lines += ["", "## Default settings vs tuned settings", ""]
    if base:
        lines += ["| | validation RMSE | test RMSE | test MAE | test NASA score |", "|---|---|---|---|---|",
                  f"| default (benchmark) | {base['val_rmse']:.2f} | {base['test_rmse']:.2f} | "
                  f"{base['test_mae']:.2f} | {base['test_nasa_score']:,.1f} |"]
    else:
        lines += ["| | validation RMSE | test RMSE | test MAE | test NASA score |", "|---|---|---|---|---|"]
    lines += [f"| tuned | {tuned['val_rmse']:.2f} | {tuned['test_rmse']:.2f} | "
              f"{tuned['test_mae']:.2f} | {tuned['test_nasa_score']:,.1f} |", "", summary["verdict"], ""]
    return "\n".join(lines)


def _verdict(baseline: dict | None, tuned_val: float) -> str:
    """A plain statement based only on the measured validation RMSE."""
    if baseline is None:
        return "No benchmark baseline was found, so no comparison is made."
    change = baseline["val_rmse"] - tuned_val
    if change > 0:
        return (f"Validation RMSE changed from {baseline['val_rmse']:.2f} to {tuned_val:.2f} "
                f"({change:.2f} cycles lower). This is a single-seed measurement.")
    return (f"The tuned settings did NOT lower the validation RMSE ({baseline['val_rmse']:.2f} default vs "
            f"{tuned_val:.2f} tuned), so the default settings remain the better choice by validation.")


# ----------------------------------------------------------------------------- #
# Main entry point
# ----------------------------------------------------------------------------- #
def tune(
    config: dict,
    subset: str,
    architecture: str,
    n_trials: int,
    *,
    epochs: int | None = None,
    tracking: TrackingConfig | None = None,
    storage: str | None = None,
    study_name: str | None = None,
    raw_dir: Path | str | None = None,
    artifacts_root: Path | str | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    baseline_csv: Path | str = DEFAULT_BASELINE_CSV,
    search_space: dict[str, dict] = SEARCH_SPACE,
    run_final: bool = True,
) -> TuningOutcome:
    """Run (or resume) a study until it has ``n_trials`` finished trials in total."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    raw_dir = raw_dir if raw_dir is not None else config["data"]["raw_dir"]
    opt_cfg = config.get("optuna", {})
    storage = storage or resolve_tracking_uri(opt_cfg.get("storage", "sqlite:///optuna_study.db"))
    prefix = opt_cfg.get("study_prefix", "turbofansense")
    study_name = study_name or f"{prefix}_{subset.lower()}_{architecture}"
    base = RunSettings.from_config(config, subset=subset, architecture=architecture, epochs=epochs)

    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=base.seed, n_startup_trials=int(opt_cfg.get("n_startup_trials", 5))),
    )
    finished = sum(1 for t in study.trials if t.state.is_finished())
    remaining = max(0, n_trials - finished)
    logger.info("Study '%s': %d trials finished, running %d more.", study_name, finished, remaining)

    prepared_cache: dict[int, PreparedData] = {}

    def prepared_for(settings: RunSettings) -> PreparedData:
        """Reuse preprocessed data for trials with the same window size.

Caching avoids repeated preprocessing when multiple Optuna
trials use an identical window size, reducing tuning overhead.
"""
        if settings.window_size not in prepared_cache:
            prepared_cache[settings.window_size] = build_prepared_data(
                subset=settings.subset, window_size=settings.window_size, stride=settings.stride,
                rul_cap=settings.rul_cap, val_fraction=settings.val_fraction, n_clusters=settings.n_clusters,
                std_threshold=settings.constant_std_threshold, seed=settings.seed, raw_dir=raw_dir,
            )
        return prepared_cache[settings.window_size]

    if tracking is not None:
        setup_mlflow(tracking)
    parent_context = (
        mlflow.start_run(run_name=f"{subset}-optuna-{architecture}",
                         tags={"run_type": "optuna_parent", "subset": subset, "architecture": architecture})
        if tracking is not None else contextlib.nullcontext()
    )
    with parent_context as parent:
        if parent is not None:
            mlflow.log_params({"study_name": study_name, "objective": "minimize validation RMSE",
                               "search_space": json.dumps(search_space), "sampler": "TPE",
                               "target_trials": n_trials})

        def objective(trial: optuna.Trial) -> float:
            settings = suggest_settings(trial, base, search_space)
            try:
                result = run_experiment(
                    settings, raw_dir=raw_dir, artifacts_root=artifacts_root, tracking=tracking,
                    prepared=prepared_for(settings), run_name=f"trial-{trial.number:03d}",
                    nested=parent is not None, evaluate_test=False, log_model=False,
                    tags={"run_type": "optuna_trial", "trial_number": str(trial.number)},
                )
            except RuntimeError as error:  # e.g. the loss diverged for this combination
                logger.warning("Trial %d failed (%s) and is pruned.", trial.number, error)
                raise optuna.TrialPruned() from error
            trial.set_user_attr("mlflow_run_id", result.run_id or "")
            trial.set_user_attr("best_epoch", result.train_result.best_epoch)
            return result.val_metrics["val_rmse"]

        if remaining:
            study.optimize(objective, n_trials=remaining)

        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            raise ValueError("No trial finished successfully, so there is no best result.")
        best_trial = study.best_trial
        best_settings = base.with_changes(**best_trial.params)
        baseline = _baseline_row(baseline_csv, subset, architecture)

        # --- exports ---------------------------------------------------------
        tag = f"{subset}_{architecture}"
        results_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}
        trials_df = study.trials_dataframe()
        files["trials"] = results_dir / f"optuna_trials_{tag}.csv"
        trials_df.to_csv(files["trials"], index=False)
        files["best_params"] = results_dir / f"optuna_best_params_{tag}.json"
        files["best_params"].write_text(json.dumps({
            "study_name": study_name, "subset": subset, "architecture": architecture,
            "best_trial": best_trial.number, "best_validation_rmse": best_trial.value,
            "best_params": best_trial.params, "search_space": search_space,
        }, indent=2), encoding="utf-8")
        files["history_plot"] = plot_optimization_history(
            trials_df, figures_dir / f"optuna_history_{tag}.png", baseline["val_rmse"] if baseline else None)
        importance_plot = plot_param_importance(study, figures_dir / f"optuna_importance_{tag}.png")
        if importance_plot is not None:
            files["importance_plot"] = importance_plot

        # --- final run with the best parameters (test metrics appear only here)
        final = None
        if run_final:
            logger.info("Retraining the best configuration (trial %d) for the final report.", best_trial.number)
            final = run_experiment(
                best_settings, raw_dir=raw_dir, artifacts_root=artifacts_root, tracking=tracking,
                prepared=prepared_for(best_settings), run_name=f"{subset}-{architecture}-tuned",
                nested=parent is not None, evaluate_test=True, log_model=True,
                tags={"run_type": "optuna_final", "source_trial": str(best_trial.number)},
            )

        summary = {
            "subset": subset, "architecture": architecture, "study_name": study_name,
            "n_trials": len(completed), "best_trial": best_trial.number,
            "best_params": best_trial.params, "best_validation_rmse": best_trial.value,
            "baseline": baseline,
            "tuned": None if final is None else {
                "val_rmse": final.val_metrics["val_rmse"], "test_rmse": final.test_metrics["test_rmse"],
                "test_mae": final.test_metrics["test_mae"], "test_nasa_score": final.test_metrics["test_nasa_score"],
                "mlflow_run_id": final.run_id, "run_dir": str(final.run_dir),
                "settings": asdict(final.settings),
            },
        }
        if final is not None:
            summary["verdict"] = _verdict(baseline, summary["tuned"]["val_rmse"])
            files["summary_md"] = results_dir / f"tuning_summary_{tag}.md"
            files["summary_md"].write_text(_summary_markdown(summary), encoding="utf-8")
            files["summary_json"] = results_dir / f"tuning_summary_{tag}.json"
            files["summary_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if parent is not None:
            mlflow.log_params({f"best_{k}": v for k, v in best_trial.params.items()})
            mlflow.log_metric("best_trial_val_rmse", best_trial.value)
            mlflow.log_metric("n_trials_finished", len(completed))
            if baseline:
                mlflow.log_metric("baseline_val_rmse", baseline["val_rmse"])
            for path in files.values():
                mlflow.log_artifact(str(path), "optuna")

    return TuningOutcome(study, best_trial.params, best_trial.value, len(completed), baseline, final, files, summary)
