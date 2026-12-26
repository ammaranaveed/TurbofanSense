"""Benchmark MLP, CNN and LSTM on the C-MAPSS subsets with MLflow parent/child runs."""
from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import mlflow
import pandas as pd

from src.data.preprocessing import build_prepared_data
from src.models import count_parameters
from src.tracking.mlflow_logger import TrackingConfig, setup_mlflow
from src.training.pipeline import ExperimentResult, RunSettings, run_experiment
from src.utils.config import PROJECT_ROOT
from src.utils.reporting import SUBSET_INFO, append_result, load_results, write_summary_files

logger = logging.getLogger(__name__)
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "reports" / "results" / "benchmark_results.csv"


def result_to_row(result: ExperimentResult) -> dict:
    """Flatten one experiment into a row of the results table."""
    s, train = result.settings, result.train_result
    return {
        "subset": s.subset, "architecture": s.architecture,
        "n_parameters": count_parameters(result.model),
        "best_epoch": train.best_epoch, "epochs_run": train.epochs_run,
        "train_seconds": round(train.train_seconds, 1),
        **result.val_metrics, **(result.test_metrics or {}),
        "window_size": s.window_size, "hidden_size": s.hidden_size, "num_layers": s.num_layers,
        "learning_rate": s.learning_rate, "dropout": s.dropout, "batch_size": s.batch_size,
        "mlflow_run_id": result.run_id or "", "run_dir": str(result.run_dir),
    }


def run_benchmark(
    config: dict,
    subsets: list[str],
    architectures: list[str],
    *,
    epochs: int | None = None,
    tracking: TrackingConfig | None = None,
    results_csv: Path | str = DEFAULT_RESULTS_CSV,
    artifacts_root: Path | str | None = None,
    raw_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Train every architecture on every subset.

All architectures within a subset share the same prepared data
for a consistent comparison. When MLflow tracking is enabled,
each subset has a parent run and each model has a nested child run.
"""
    raw_dir = raw_dir if raw_dir is not None else config["data"]["raw_dir"]
    if tracking is not None:
        setup_mlflow(tracking)

    for subset in subsets:
        base = RunSettings.from_config(config, subset=subset, epochs=epochs)
        prepared = build_prepared_data(  # preprocessed once, shared by the three models
            subset=subset, window_size=base.window_size, stride=base.stride, rul_cap=base.rul_cap,
            val_fraction=base.val_fraction, n_clusters=base.n_clusters,
            std_threshold=base.constant_std_threshold, seed=base.seed, raw_dir=raw_dir,
        )
        conditions, faults = SUBSET_INFO[subset]
        parent_context = (
            mlflow.start_run(run_name=f"{subset}-benchmark", tags={"run_type": "benchmark_parent", "subset": subset})
            if tracking is not None else contextlib.nullcontext()
        )
        with parent_context as parent:
            if parent is not None:
                mlflow.log_params({"subset": subset, "operating_conditions": conditions, "fault_modes": faults,
                                   "architectures": ",".join(architectures), "window_size": base.window_size,
                                   "epochs_max": base.epochs, "seed": base.seed})
            rows = []
            for architecture in architectures:
                logger.info("===== %s / %s =====", subset, architecture.upper())
                result = run_experiment(
                    base.with_changes(architecture=architecture),
                    raw_dir=raw_dir, artifacts_root=artifacts_root, tracking=tracking, prepared=prepared,
                    run_name=f"{subset}-{architecture}", nested=parent is not None,
                    tags={"run_type": "benchmark_child"},
                )
                row = result_to_row(result)
                append_result(results_csv, row)  # saved after every model, so nothing is lost
                rows.append(row)
            if parent is not None:
                best = min(rows, key=lambda r: r["val_rmse"])
                mlflow.set_tag("best_architecture_by_val_rmse", best["architecture"])
                mlflow.log_metrics({"best_val_rmse": best["val_rmse"], "best_test_rmse": best["test_rmse"]})
    return load_results(results_csv)


def summarise(
    results_csv: Path | str = DEFAULT_RESULTS_CSV,
    tracking: TrackingConfig | None = None,
    results_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Write the comparison report and charts (and log them to MLflow)."""
    results = load_results(results_csv)
    if results.empty:
        raise ValueError(f"No benchmark results found in {results_csv}. Run the benchmark first.")
    files = write_summary_files(
        results,
        results_dir or Path(results_csv).parent,
        figures_dir or PROJECT_ROOT / "reports" / "figures",
    )
    if tracking is not None:
        setup_mlflow(tracking)
        with mlflow.start_run(run_name="benchmark-summary", tags={"run_type": "benchmark_summary"}):
            mlflow.log_param("subsets", ",".join(sorted(results["subset"].unique())))
            for _, row in results.iterrows():
                mlflow.log_metric(f"test_rmse_{row['subset']}_{row['architecture']}", float(row["test_rmse"]))
            mlflow.log_artifact(str(results_csv), "benchmark")
            for path in files.values():
                mlflow.log_artifact(str(path), "benchmark")
    return files
