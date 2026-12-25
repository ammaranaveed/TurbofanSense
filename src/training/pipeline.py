"""One complete experiment: data -> model -> training -> evaluation -> MLflow.

``run_experiment`` is shared by ``scripts/train.py``, the benchmark and the
Optuna tuner, so the training logic is written exactly once.
"""
from __future__ import annotations

import contextlib
import json
import logging
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch

from src.data.dataset import build_dataloaders
from src.data.preprocessing import PreparedData, build_prepared_data
from src.models import build_model, count_parameters
from src.models.base import RULModel
from src.tracking.mlflow_logger import TrackingConfig, make_epoch_callback, setup_mlflow
from src.training.evaluator import evaluate_arrays, per_engine_table
from src.training.trainer import TrainResult, fit
from src.utils.config import PROJECT_ROOT
from src.utils.reproducibility import get_device, set_seed
from src.utils.visualization import (
    plot_per_engine, plot_predicted_vs_actual, plot_residuals, plot_training_curves,
)

logger = logging.getLogger(__name__)
DEFAULT_ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts" / "runs"


@dataclass(frozen=True)
class RunSettings:
    """Every setting of one experiment (all come from config.yaml by default)."""

    subset: str = "FD001"
    architecture: str = "lstm"
    window_size: int = 30
    stride: int = 1
    rul_cap: int = 125
    val_fraction: float = 0.2
    n_clusters: int = 6
    constant_std_threshold: float = 1e-6
    seed: int = 42
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    patience: int = 10
    grad_clip: float = 1.0
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2

    @classmethod
    def from_config(cls, config: dict, **overrides) -> "RunSettings":
        """Read config.yaml; keyword arguments override single values."""
        data, training, model = config["data"], config["training"], config["model"]
        values = {
            "subset": data["subset"], "architecture": model["architecture"],
            "window_size": data["window_size"], "stride": data["stride"],
            "rul_cap": data["rul_cap"], "val_fraction": data["val_fraction"],
            "n_clusters": data["n_clusters"],
            "constant_std_threshold": data["constant_std_threshold"],
            "seed": config["project"]["seed"],
            "batch_size": training["batch_size"], "learning_rate": training["learning_rate"],
            "weight_decay": training["weight_decay"], "epochs": training["epochs"],
            "patience": training["early_stopping_patience"],
            "grad_clip": training.get("grad_clip", 1.0),
            "hidden_size": model["hidden_size"], "num_layers": model["num_layers"],
            "dropout": model["dropout"],
        }
        unknown = set(overrides) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def with_changes(self, **changes) -> "RunSettings":
        return replace(self, **changes)


@dataclass
class ExperimentResult:
    """What ``run_experiment`` returns."""

    settings: RunSettings
    train_result: TrainResult
    val_metrics: dict[str, float]
    test_metrics: dict[str, float] | None
    run_id: str | None
    run_dir: Path
    model: RULModel
    prepared: PreparedData


def _write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, default=float), encoding="utf-8")


def run_experiment(
    settings: RunSettings,
    *,
    raw_dir: Path | str | None = None,
    artifacts_root: Path | str | None = None,
    tracking: TrackingConfig | None = None,
    prepared: PreparedData | None = None,
    run_name: str | None = None,
    nested: bool = False,
    evaluate_test: bool = True,
    log_model: bool = True,
    registered_model_name: str | None = None,
    tags: dict[str, str] | None = None,
) -> ExperimentResult:
    """Train one model with ``settings`` and (optionally) log everything to MLflow.

    ``evaluate_test=False`` is used while tuning, so the official test set is
    never touched when hyperparameters are chosen.
    """
    set_seed(settings.seed)
    if prepared is None:
        prepared = build_prepared_data(
            subset=settings.subset, window_size=settings.window_size, stride=settings.stride,
            rul_cap=settings.rul_cap, val_fraction=settings.val_fraction,
            n_clusters=settings.n_clusters, std_threshold=settings.constant_std_threshold,
            seed=settings.seed, raw_dir=raw_dir,
        )
    elif prepared.X_train.shape[1] != settings.window_size or prepared.subset != settings.subset:
        raise ValueError("The supplied prepared data does not match the run settings.")

    device = get_device()
    train_loader, val_loader, _ = build_dataloaders(prepared, settings.batch_size, settings.seed)
    n_features = prepared.X_train.shape[2]
    model = build_model(
        settings.architecture, settings.window_size, n_features,
        hidden_size=settings.hidden_size, num_layers=settings.num_layers, dropout=settings.dropout,
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    run_dir = Path(artifacts_root or DEFAULT_ARTIFACTS_ROOT) / f"{settings.subset}_{settings.architecture}_{stamp}"
    plots_dir, reports_dir = run_dir / "plots", run_dir / "reports"
    name = run_name or f"{settings.subset}-{settings.architecture}"

    if tracking is not None:
        setup_mlflow(tracking)
        run_context = mlflow.start_run(run_name=name, nested=nested)
    else:
        run_context = contextlib.nullcontext()

    with run_context as active_run:
        run_id = active_run.info.run_id if active_run is not None else None
        n_parameters = count_parameters(model)
        if active_run is not None:
            mlflow.log_params({
                **asdict(settings),
                "n_features": n_features, "n_parameters": n_parameters,
                "n_train_windows": len(prepared.X_train), "n_val_windows": len(prepared.X_val),
                "n_test_engines": len(prepared.X_test), "device": str(device),
            })
            mlflow.set_tags({"subset": settings.subset, "architecture": settings.architecture,
                             **(tags or {})})

        logger.info("Training %s on %s (%d parameters, %d features)",
                    settings.architecture.upper(), settings.subset, n_parameters, n_features)
        train_result = fit(
            model, train_loader, val_loader,
            epochs=settings.epochs, learning_rate=settings.learning_rate,
            weight_decay=settings.weight_decay, patience=settings.patience,
            grad_clip=settings.grad_clip, device=device,
            checkpoint_path=run_dir / "checkpoints" / "best_model.pt",
            checkpoint_extra={
                "architecture": settings.architecture, "model_config": model.config(),
                "feature_columns": prepared.metadata["feature_columns"],
                "settings": asdict(settings),
            },
            epoch_callback=make_epoch_callback() if active_run is not None else None,
        )

        # Final scores use the best weights; predictions are clipped at 0.
        val_eval = evaluate_arrays(model, prepared.X_val, prepared.y_val, device)
        val_metrics = {"val_rmse": val_eval.metrics["rmse"], "val_mae": val_eval.metrics["mae"]}
        test_metrics = None
        report: dict = {"settings": asdict(settings), "best_epoch": train_result.best_epoch,
                        "epochs_run": train_result.epochs_run, "stopped_early": train_result.stopped_early,
                        "n_parameters": n_parameters, **val_metrics}

        plot_training_curves(
            train_result.history, train_result.best_epoch, plots_dir / "training_curves.png",
            title=f"{settings.architecture.upper()} on {settings.subset}",
        )
        if evaluate_test:
            official = evaluate_arrays(model, prepared.X_test, prepared.y_test, device)
            capped = evaluate_arrays(model, prepared.X_test, prepared.y_test_capped, device)
            test_metrics = {
                **{f"test_{k}": v for k, v in official.metrics.items()},
                **{f"test_capped_{k}": v for k, v in capped.metrics.items()},
            }
            report.update(test_metrics)
            table = per_engine_table(prepared.test_unit_ids, official.y_true, official.y_pred)
            reports_dir.mkdir(parents=True, exist_ok=True)
            table.to_csv(reports_dir / "per_engine_results.csv", index=False)
            title = f"{settings.architecture.upper()} on {settings.subset} (official test)"
            plot_predicted_vs_actual(official.y_true, official.y_pred, plots_dir / "predicted_vs_actual.png", title)
            plot_residuals(table["error"], plots_dir / "residuals.png", title)
            plot_per_engine(official.y_true, official.y_pred, plots_dir / "per_engine_rul.png", title)

        _write_json(reports_dir / "evaluation_report.json", report)
        _write_json(reports_dir / "run_settings.json", asdict(settings))
        (run_dir / "preprocessing").mkdir(parents=True, exist_ok=True)
        prepared.preprocessor.save(run_dir / "preprocessing" / "preprocessor.joblib")
        _write_json(run_dir / "preprocessing" / "metadata.json", prepared.metadata)

        if active_run is not None:
            mlflow.log_metrics({
                **val_metrics, **(test_metrics or {}),
                "best_epoch": float(train_result.best_epoch),
                "epochs_run": float(train_result.epochs_run),
                "train_seconds": train_result.train_seconds,
            })
            mlflow.log_artifacts(str(run_dir))
            if log_model:
                mlflow.pytorch.log_model(
                    model, name="model",
                    serialization_format="pickle",  # reload gives a normal nn.Module
                    registered_model_name=registered_model_name,
                    input_example=prepared.X_val[:1].astype("float32"),
                )

    logger.info("Finished %s/%s: best epoch %d, val RMSE %.2f%s",
                settings.subset, settings.architecture, train_result.best_epoch, val_metrics["val_rmse"],
                f", test RMSE {test_metrics['test_rmse']:.2f}" if test_metrics else "")
    return ExperimentResult(settings, train_result, val_metrics, test_metrics, run_id, run_dir, model, prepared)