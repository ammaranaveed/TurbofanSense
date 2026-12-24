"""Preprocessing for C-MAPSS: RUL targets, normalisation, engine split, windows.

Everything that *learns* from data (KMeans, means, standard deviations, the list
of constant sensors) is fitted on the training engines only. Validation and
official test data are only ever transformed, never fitted. This prevents
data leakage.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.data.loader import (
    CYCLE_COLUMN,
    ID_COLUMN,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    load_rul,
    load_test,
    load_train,
)

logger = logging.getLogger(__name__)

MULTI_CONDITION_SUBSETS = ("FD002", "FD004")
RUL_COLUMN = "rul"


# --------------------------------------------------------------------------- #
# RUL targets and engine split
# --------------------------------------------------------------------------- #
def add_rul(frame: pd.DataFrame, rul_cap: int | None) -> pd.DataFrame:
    """Add a ``rul`` column to complete run-to-failure training trajectories.

    RUL = (last cycle of the engine) - (current cycle), clipped at ``rul_cap``.
    Clipping is used because early in an engine's life there is no visible
    degradation, so "300 cycles left" and "200 cycles left" look the same to
    the sensors. A cap makes the target realistic and easier to learn.
    The input frame is never modified.
    """
    if rul_cap is not None and rul_cap <= 0:
        raise ValueError(f"rul_cap must be positive or None, got {rul_cap}")
    result = frame.copy()
    last_cycle = result.groupby(ID_COLUMN)[CYCLE_COLUMN].transform("max")
    rul = last_cycle - result[CYCLE_COLUMN]
    if rul_cap is not None:
        rul = rul.clip(upper=rul_cap)
    result[RUL_COLUMN] = rul.astype("float32")
    return result


def split_engines(
    unit_ids, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split whole engines (not windows) into train and validation ids."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}")
    ids = np.array(sorted({int(u) for u in unit_ids}))
    if len(ids) < 2:
        raise ValueError("Need at least two engines to create a validation split.")
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_val = min(max(1, int(round(len(ids) * val_fraction))), len(ids) - 1)
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
class RULPreprocessor:
    """Sensor normaliser fitted on training data only.

    * FD001 / FD003 (one operating condition): one global standardisation.
    * FD002 / FD004 (six operating conditions): KMeans on the three operational
      settings finds the regime of every row, then each sensor is standardised
      *inside its own regime*.

    After normalisation, sensors that carry no information (constant) are
    removed. The retained sensor names are stored in ``feature_columns``.
    """

    def __init__(
        self,
        condition_aware: bool,
        n_clusters: int = 6,
        std_threshold: float = 1e-6,
        seed: int = 42,
    ) -> None:
        self.condition_aware = condition_aware
        self.n_clusters = n_clusters
        self.std_threshold = std_threshold
        self.seed = seed
        self.kmeans: KMeans | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None
        self.feature_columns: list[str] | None = None
        self.dropped_columns: list[str] | None = None

    @property
    def n_regimes(self) -> int:
        return self.n_clusters if self.condition_aware else 1

    def _regimes(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the operating-regime index of every row."""
        if not self.condition_aware:
            return np.zeros(len(frame), dtype=int)
        return self.kmeans.predict(frame[SETTING_COLUMNS].to_numpy(dtype="float64"))

    def fit(self, train_frame: pd.DataFrame) -> "RULPreprocessor":
        """Learn regimes, means, stds and the retained sensors (train only)."""
        if len(train_frame) == 0:
            raise ValueError("Cannot fit the preprocessor on an empty table.")
        if self.condition_aware:
            self.kmeans = KMeans(
                n_clusters=self.n_clusters, n_init=10, random_state=self.seed
            ).fit(train_frame[SETTING_COLUMNS].to_numpy(dtype="float64"))

        regimes = self._regimes(train_frame)
        sensors = train_frame[SENSOR_COLUMNS].to_numpy(dtype="float64")
        means = np.zeros((self.n_regimes, sensors.shape[1]))
        stds = np.ones((self.n_regimes, sensors.shape[1]))
        for regime in range(self.n_regimes):
            rows = sensors[regimes == regime]
            if len(rows) == 0:
                continue
            means[regime] = rows.mean(axis=0)
            spread = rows.std(axis=0)
            # A (near) constant sensor would divide by ~0, so use 1 instead.
            stds[regime] = np.where(spread < self.std_threshold, 1.0, spread)
        self.means_, self.stds_ = means, stds

        normalised = (sensors - means[regimes]) / stds[regimes]
        keep = normalised.std(axis=0) >= self.std_threshold
        if not keep.any():
            raise ValueError("All sensors were removed as constant; check the data.")
        self.feature_columns = [c for c, k in zip(SENSOR_COLUMNS, keep) if k]
        self.dropped_columns = [c for c, k in zip(SENSOR_COLUMNS, keep) if not k]
        logger.info(
            "Preprocessor fitted: %d regimes, kept %d sensors, dropped %s",
            self.n_regimes, len(self.feature_columns), self.dropped_columns,
        )
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Normalise a table with the fitted statistics (never refits)."""
        if self.feature_columns is None:
            raise RuntimeError("Call fit() before transform().")
        regimes = self._regimes(frame)
        sensors = frame[SENSOR_COLUMNS].to_numpy(dtype="float64")
        normalised = (sensors - self.means_[regimes]) / self.stds_[regimes]
        keep_idx = [SENSOR_COLUMNS.index(c) for c in self.feature_columns]

        result = frame[[ID_COLUMN, CYCLE_COLUMN]].copy()
        if RUL_COLUMN in frame.columns:
            result[RUL_COLUMN] = frame[RUL_COLUMN].to_numpy()
        features = pd.DataFrame(
            normalised[:, keep_idx].astype("float32"),
            columns=self.feature_columns,
            index=frame.index,
        )
        return pd.concat([result, features], axis=1)

    def save(self, path: Path | str) -> None:
        """Save the fitted preprocessor to disk."""
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str) -> "RULPreprocessor":
        """Load a preprocessor saved with :meth:`save`."""
        return joblib.load(path)


# --------------------------------------------------------------------------- #
# Sliding windows
# --------------------------------------------------------------------------- #
def _check_window_args(window_size: int, stride: int) -> None:
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")


def make_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    window_size: int,
    stride: int = 1,
    target_column: str = RUL_COLUMN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut every engine into overlapping windows.

    Returns ``X`` of shape (n_windows, window_size, n_features), ``y`` of shape
    (n_windows,) holding the RUL of the *last* cycle of each window, and the
    engine id of each window. Windows never cross from one engine to another.
    """
    _check_window_args(window_size, stride)
    xs, ys, ids = [], [], []
    skipped = 0
    for unit, group in frame.groupby(ID_COLUMN, sort=True):
        group = group.sort_values(CYCLE_COLUMN)
        if len(group) < window_size:
            skipped += 1
            continue
        features = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group[target_column].to_numpy(dtype=np.float32)
        ends = np.arange(window_size - 1, len(group), stride)
        index = ends[:, None] + np.arange(-window_size + 1, 1)[None, :]
        xs.append(features[index])
        ys.append(targets[ends])
        ids.append(np.full(len(ends), unit, dtype=np.int64))
    if skipped:
        logger.warning("%d engines shorter than window_size=%d were skipped.", skipped, window_size)
    if not xs:
        raise ValueError(f"No windows could be created with window_size={window_size}.")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def make_last_windows(
    frame: pd.DataFrame, feature_columns: list[str], window_size: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Create ONE window per engine: its final ``window_size`` cycles.

    If an engine has fewer cycles than ``window_size`` (this happens in the
    FD002 / FD004 test files), the window is padded at the front by repeating
    the engine's first observation. Returns ``X``, the engine ids (sorted) and
    the number of padded engines.
    """
    _check_window_args(window_size, 1)
    windows, ids, padded = [], [], 0
    for unit, group in frame.groupby(ID_COLUMN, sort=True):
        features = group.sort_values(CYCLE_COLUMN)[feature_columns].to_numpy(dtype=np.float32)
        if len(features) >= window_size:
            window = features[-window_size:]
        else:
            padding = np.repeat(features[:1], window_size - len(features), axis=0)
            window = np.concatenate([padding, features])
            padded += 1
        windows.append(window)
        ids.append(int(unit))
    if not windows:
        raise ValueError("Cannot create test windows from an empty table.")
    return np.stack(windows), np.array(ids, dtype=np.int64), padded


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PreparedData:
    """All arrays and metadata needed to train and evaluate on one subset."""

    subset: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray  # official RUL labels (not clipped)
    y_test_capped: np.ndarray  # official labels clipped at rul_cap
    test_unit_ids: np.ndarray
    preprocessor: RULPreprocessor
    metadata: dict


def build_prepared_data(
    subset: str,
    window_size: int,
    stride: int = 1,
    rul_cap: int | None = 125,
    val_fraction: float = 0.2,
    n_clusters: int = 6,
    std_threshold: float = 1e-6,
    seed: int = 42,
    raw_dir: Path | str | None = None,
) -> PreparedData:
    """Run the whole preprocessing pipeline for one subset."""
    train_full = add_rul(load_train(subset, raw_dir), rul_cap)
    test = load_test(subset, raw_dir)
    test_rul = load_rul(subset, raw_dir)

    train_ids, val_ids = split_engines(train_full[ID_COLUMN].unique(), val_fraction, seed)
    train_part = train_full[train_full[ID_COLUMN].isin(train_ids)]
    val_part = train_full[train_full[ID_COLUMN].isin(val_ids)]

    preprocessor = RULPreprocessor(
        condition_aware=subset in MULTI_CONDITION_SUBSETS,
        n_clusters=n_clusters,
        std_threshold=std_threshold,
        seed=seed,
    ).fit(train_part)  # fitted on training engines ONLY
    features = preprocessor.feature_columns

    X_train, y_train, _ = make_windows(preprocessor.transform(train_part), features, window_size, stride)
    X_val, y_val, _ = make_windows(preprocessor.transform(val_part), features, window_size, stride)
    X_test, test_ids, n_padded = make_last_windows(preprocessor.transform(test), features, window_size)

    if not np.array_equal(test_ids, test_rul.index.to_numpy()):
        raise ValueError("Test engine ids do not match the RUL file; dataset may be corrupted.")
    y_test = test_rul.to_numpy(dtype=np.float32)
    y_test_capped = y_test if rul_cap is None else np.minimum(y_test, rul_cap).astype(np.float32)

    metadata = {
        "subset": subset,
        "condition_aware": preprocessor.condition_aware,
        "n_regimes": preprocessor.n_regimes,
        "feature_columns": features,
        "dropped_columns": preprocessor.dropped_columns,
        "window_size": window_size,
        "stride": stride,
        "rul_cap": rul_cap,
        "val_fraction": val_fraction,
        "seed": seed,
        "train_engine_ids": [int(i) for i in train_ids],
        "val_engine_ids": [int(i) for i in val_ids],
        "n_test_engines_padded": int(n_padded),
        "shapes": {
            "X_train": list(X_train.shape), "y_train": list(y_train.shape),
            "X_val": list(X_val.shape), "y_val": list(y_val.shape),
            "X_test": list(X_test.shape), "y_test": list(y_test.shape),
        },
    }
    return PreparedData(
        subset, X_train, y_train, X_val, y_val, X_test, y_test, y_test_capped,
        test_ids, preprocessor, metadata,
    )


def save_prepared(data: PreparedData, out_dir: Path | str) -> Path:
    """Save arrays, the fitted preprocessor and metadata under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "windows.npz",
        X_train=data.X_train, y_train=data.y_train,
        X_val=data.X_val, y_val=data.y_val,
        X_test=data.X_test, y_test=data.y_test,
        y_test_capped=data.y_test_capped, test_unit_ids=data.test_unit_ids,
    )
    data.preprocessor.save(out / "preprocessor.joblib")
    (out / "metadata.json").write_text(json.dumps(data.metadata, indent=2), encoding="utf-8")
    return out


def load_prepared(in_dir: Path | str) -> PreparedData:
    """Load data saved by :func:`save_prepared`."""
    folder = Path(in_dir)
    npz_path = folder / "windows.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"{npz_path} not found. Run `python scripts/prepare_data.py` first."
        )
    arrays = np.load(npz_path)
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    return PreparedData(
        metadata["subset"],
        arrays["X_train"], arrays["y_train"], arrays["X_val"], arrays["y_val"],
        arrays["X_test"], arrays["y_test"], arrays["y_test_capped"], arrays["test_unit_ids"],
        RULPreprocessor.load(folder / "preprocessor.joblib"), metadata,
    )