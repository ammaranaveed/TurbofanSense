"""MLflow setup helpers (local SQLite tracking store, local artifact folder)."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlflow

from src.utils.config import PROJECT_ROOT

SQLITE_PREFIX = "sqlite:///"


def resolve_tracking_uri(uri: str) -> str:
    """Turn a relative ``sqlite:///name.db`` into an absolute path in the project.

    This way the same database is used no matter which folder you run from.
    """
    if not uri.startswith(SQLITE_PREFIX):
        return uri
    db_path = Path(uri[len(SQLITE_PREFIX):])
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    return f"{SQLITE_PREFIX}{db_path.as_posix()}"


@dataclass(frozen=True)
class TrackingConfig:
    """Where MLflow stores runs and artifacts."""

    tracking_uri: str
    experiment_name: str
    registered_model_name: str = "TurbofanSense-RUL"
    artifact_location: str | None = None  # None -> <project>/mlartifacts

    @classmethod
    def from_config(cls, config: dict) -> "TrackingConfig":
        section = config["mlflow"]
        return cls(
            tracking_uri=resolve_tracking_uri(section["tracking_uri"]),
            experiment_name=section["experiment_name"],
            registered_model_name=section.get("registered_model_name", "TurbofanSense-RUL"),
        )


def setup_mlflow(tracking: TrackingConfig) -> str:
    """Point MLflow at our database and make sure the experiment exists."""
    logging.getLogger("alembic").setLevel(logging.WARNING)
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("mlflow.pytorch").setLevel(logging.ERROR)  # hides the pickle notice
    logging.getLogger("mlflow.utils.requirements_utils").setLevel(logging.ERROR)
    mlflow.set_tracking_uri(tracking.tracking_uri)
    experiment = mlflow.get_experiment_by_name(tracking.experiment_name)
    if experiment is None:
        location = tracking.artifact_location or (PROJECT_ROOT / "mlartifacts").as_uri()
        experiment_id = mlflow.create_experiment(tracking.experiment_name, artifact_location=location)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def make_epoch_callback() -> Callable[[int, dict[str, float]], None]:
   """Create a callback for logging training metrics to MLflow.

Args passed to the callback:
    epoch: Training epoch used as the MLflow step.
    metrics: Dictionary of metric names and numeric values.

The callback should be called within an active MLflow run
to associate metrics with the correct training experiment.
"""
    def callback(epoch: int, metrics: dict[str, float]) -> None:
        mlflow.log_metrics(metrics, step=epoch)
    return callback
