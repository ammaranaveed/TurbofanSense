"""Load a registered model together with its preprocessing and predict RUL."""
from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.loader import CYCLE_COLUMN, ID_COLUMN, SENSOR_COLUMNS, SETTING_COLUMNS
from src.data.preprocessing import RULPreprocessor, make_last_windows
from src.tracking.mlflow_logger import TrackingConfig
from src.tracking.registry import alias_for
from src.training.evaluator import predict_array

logger = logging.getLogger(__name__)
REQUIRED_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS


@dataclass(frozen=True)
class ModelInfo:
    """Which registry version is being used."""

    name: str
    version: str
    alias: str
    run_id: str
    subset: str
    architecture: str
    window_size: int
    feature_columns: tuple[str, ...]


class RULPredictor:
    """Predict the Remaining Useful Life of an engine from its sensor history."""

    def __init__(self, model, preprocessor: RULPreprocessor, metadata: dict, info: ModelInfo | None = None) -> None:
        self.model = model.eval()
        self.preprocessor = preprocessor
        self.metadata = metadata
        self.info = info
        self.window_size = int(metadata["window_size"])
        self.feature_columns = list(metadata["feature_columns"])

    @classmethod
    def from_registry(cls, subset: str, tracking: TrackingConfig, alias: str | None = None) -> "RULPredictor":
        """Load ``models:/<name>@<alias>`` and the preprocessing saved with its run."""
        alias = alias or alias_for(subset)
        name = tracking.registered_model_name
        mlflow.set_tracking_uri(tracking.tracking_uri)
        client = MlflowClient(tracking_uri=tracking.tracking_uri)
        try:
            version = client.get_model_version_by_alias(name, alias)
        except MlflowException as error:
            raise LookupError(
                f"No model '{name}' with alias '{alias}' found. "
                "Run `python scripts/register_model.py` first."
            ) from error
        if not version.run_id:
            raise LookupError(f"Model version {version.version} has no source run, cannot find its preprocessing.")

        model = mlflow.pytorch.load_model(f"models:/{name}@{alias}")
        with tempfile.TemporaryDirectory() as folder:
            local = Path(mlflow.artifacts.download_artifacts(
                run_id=version.run_id, artifact_path="preprocessing", dst_path=folder))
            preprocessor = RULPreprocessor.load(local / "preprocessor.joblib")
            metadata = json.loads((local / "metadata.json").read_text(encoding="utf-8"))
        info = ModelInfo(name, str(version.version), alias, version.run_id, metadata["subset"],
                         version.tags.get("architecture", "unknown"), int(metadata["window_size"]),
                         tuple(metadata["feature_columns"]))
        logger.info("Loaded %s version %s (alias %s).", name, info.version, alias)
        return cls(model, preprocessor, metadata, info)

    # ------------------------------------------------------------------ #
    def _prepare(self, history: pd.DataFrame) -> pd.DataFrame:
        """Validate a raw sensor history and add default unit/cycle columns."""
        if not isinstance(history, pd.DataFrame) or history.empty:
            raise ValueError("The engine history is empty.")
        missing = [c for c in REQUIRED_COLUMNS if c not in history.columns]
        if missing:
            raise ValueError(f"The history is missing required columns: {missing}")
        frame = history.copy()
        try:
            frame[REQUIRED_COLUMNS] = frame[REQUIRED_COLUMNS].apply(pd.to_numeric)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Settings and sensor columns must be numeric: {error}") from error
        if not np.isfinite(frame[REQUIRED_COLUMNS].to_numpy(dtype="float64")).all():
            raise ValueError("The history contains NaN or infinite values.")
        if ID_COLUMN not in frame.columns:
            frame[ID_COLUMN] = 1
        if CYCLE_COLUMN not in frame.columns:
            frame[CYCLE_COLUMN] = frame.groupby(ID_COLUMN).cumcount() + 1
        return frame

    def predict_engines(self, history: pd.DataFrame) -> pd.DataFrame:
        """Predict one RUL per engine (``unit_id``) found in ``history``."""
        frame = self._prepare(history)
        transformed = self.preprocessor.transform(frame)
        windows, unit_ids, padded = make_last_windows(transformed, self.feature_columns, self.window_size)
        prediction = np.maximum(predict_array(self.model, windows), 0.0).astype("float64")  # never negative
        return pd.DataFrame({
            ID_COLUMN: unit_ids,
            "cycles_observed": frame.groupby(ID_COLUMN)[CYCLE_COLUMN].count().reindex(unit_ids).to_numpy(),
            "predicted_rul": prediction,
        })

    def predict_engine(self, history: pd.DataFrame) -> float:
        """Predict the RUL of a single engine."""
        result = self.predict_engines(history)
        if len(result) != 1:
            raise ValueError(f"Expected the history of exactly one engine, found {len(result)}.")
        return float(result["predicted_rul"].iloc[0])