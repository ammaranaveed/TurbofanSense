"""Torch-free inference engine for the TurbofanSense web API.

The three trained PyTorch models (MLP, 1D-CNN, LSTM) are re-implemented here with
plain NumPy, using the weights exported by ``scripts/export_bundle.py``. The
preprocessing (operating-regime detection, per-regime normalisation, window
padding) is re-implemented too. Tests check that the outputs are identical to the
PyTorch models, so the API needs only ``numpy`` and no PyTorch, which keeps the
deployment tiny and fast to start.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
INPUT_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS  # 24 numbers per cycle
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MAX_ROWS = 3000

# Illustrative health bands (cycles of remaining life). They are NOT from NASA.
STATUS_BANDS = (
    (80.0, "healthy", "Healthy", "Plenty of life left. Keep to the normal inspection schedule."),
    (40.0, "watch", "Watch", "Wear is visible. Plan the next maintenance window."),
    (15.0, "warning", "Warning", "Schedule maintenance soon and monitor every flight."),
    (0.0, "critical", "Critical", "End of life is close. Ground the engine for inspection."),
)


def health_status(rul: float) -> dict:
    """Map a remaining-life estimate to an easy-to-read status."""
    for threshold, key, label, advice in STATUS_BANDS:
        if rul >= threshold:
            return {"key": key, "label": label, "advice": advice}
    return {"key": "critical", "label": "Critical", "advice": STATUS_BANDS[-1][3]}


# ----------------------------------------------------------------------------- #
# Neural network forward passes in NumPy
# ----------------------------------------------------------------------------- #
def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _indexed_layers(weights: dict, prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(weight, bias), ...] of the layers named ``<prefix>.<index>.weight`` in order."""
    indices = sorted(int(k.split(".")[1]) for k in weights if k.startswith(prefix + ".") and k.endswith(".weight"))
    return [(weights[f"{prefix}.{i}.weight"], weights[f"{prefix}.{i}.bias"]) for i in indices]


def _linear(x: np.ndarray, layer: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    weight, bias = layer
    return x @ weight.T + bias


def _conv1d_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Conv1d with stride 1 and 'same' padding. x: (B, C_in, L) -> (B, C_out, L)."""
    kernel = weight.shape[2]
    padded = np.pad(x, ((0, 0), (0, 0), (kernel // 2, kernel // 2)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel, axis=2)  # (B, C_in, L, k)
    return np.einsum("bilk,oik->bol", windows, weight, optimize=True) + bias[None, :, None]


def _max_pool2(x: np.ndarray) -> np.ndarray:
    batch, channels, length = x.shape
    half = length // 2
    return x[:, :, : half * 2].reshape(batch, channels, half, 2).max(axis=3)


class NumpyModel:
    """Forward pass of the MLP, CNN or LSTM regressor, input (B, W, F) -> output (B,)."""

    def __init__(self, architecture: str, weights: dict[str, np.ndarray], window_size: int) -> None:
        if architecture not in ("mlp", "cnn", "lstm"):
            raise ValueError(f"Unknown architecture '{architecture}'.")
        self.architecture = architecture
        self.weights = weights
        self.window_size = window_size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3 or x.shape[1] != self.window_size:
            raise ValueError(f"Expected input (batch, {self.window_size}, features), got {x.shape}.")
        return getattr(self, f"_{self.architecture}")(x).astype(np.float64)

    def _mlp(self, x: np.ndarray) -> np.ndarray:
        h = x.reshape(len(x), -1)
        for layer in _indexed_layers(self.weights, "body"):
            h = _relu(_linear(h, layer))
        return _linear(h, (self.weights["output.weight"], self.weights["output.bias"]))[:, 0]

    def _cnn(self, x: np.ndarray) -> np.ndarray:
        h = x.transpose(0, 2, 1)  # (B, W, F) -> (B, F, W): sensors become channels
        for weight, bias in _indexed_layers(self.weights, "conv"):
            h = _relu(_conv1d_same(h, weight, bias))
            if h.shape[2] >= 2:  # same rule as the PyTorch model: pool only while length >= 2
                h = _max_pool2(h)
        h = _relu(_linear(h.reshape(len(h), -1), (self.weights["head.1.weight"], self.weights["head.1.bias"])))
        return _linear(h, (self.weights["output.weight"], self.weights["output.bias"]))[:, 0]

    def _lstm(self, x: np.ndarray) -> np.ndarray:
        sequence = x
        layer = 0
        while f"lstm.weight_ih_l{layer}" in self.weights:
            w_ih, w_hh = self.weights[f"lstm.weight_ih_l{layer}"], self.weights[f"lstm.weight_hh_l{layer}"]
            bias = self.weights[f"lstm.bias_ih_l{layer}"] + self.weights[f"lstm.bias_hh_l{layer}"]
            hidden = w_hh.shape[1]
            projected = sequence @ w_ih.T + bias  # (B, T, 4H): the input part of every gate
            h = np.zeros((len(x), hidden), dtype=np.float32)
            c = np.zeros_like(h)
            outputs = []
            for t in range(sequence.shape[1]):
                gates = projected[:, t] + h @ w_hh.T
                i, f, g, o = np.split(gates, 4, axis=1)  # PyTorch gate order: input, forget, cell, output
                c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
                h = _sigmoid(o) * np.tanh(c)
                outputs.append(h)
            sequence = np.stack(outputs, axis=1)
            layer += 1
        last = sequence[:, -1, :]
        h = _relu(_linear(last, (self.weights["head.0.weight"], self.weights["head.0.bias"])))
        return _linear(h, (self.weights["head.3.weight"], self.weights["head.3.bias"]))[:, 0]


# ----------------------------------------------------------------------------- #
# Preprocessing + prediction for one subset
# ----------------------------------------------------------------------------- #
def validate_rows(rows) -> np.ndarray:
    """Return a clean float array of shape (n, 24) or raise ValueError."""
    try:
        array = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"The readings must be numeric: {error}") from error
    if array.ndim != 2 or array.shape[1] != len(INPUT_COLUMNS):
        raise ValueError(f"Expected a table with {len(INPUT_COLUMNS)} columns (3 settings + 21 sensors).")
    if len(array) == 0:
        raise ValueError("At least one cycle of readings is required.")
    if len(array) > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} cycles are accepted per request.")
    if not np.isfinite(array).all():
        raise ValueError("The readings contain NaN or infinite values.")
    return array


class SubsetPredictor:
    """Normalise raw readings exactly like training and predict the RUL."""

    def __init__(self, entry: dict, weights: dict, preprocess: dict) -> None:
        self.entry = entry
        self.window_size = int(entry["window_size"])
        self.feature_columns = list(entry["feature_columns"])
        self.model = NumpyModel(entry["architecture"], weights, self.window_size)
        self.means = preprocess["means"]
        self.stds = preprocess["stds"]
        self.centers = preprocess["centers"]
        self.feature_idx = preprocess["feature_idx"]
        self.condition_aware = bool(entry["condition_aware"])

    def regimes(self, rows: np.ndarray) -> np.ndarray:
        if not self.condition_aware:
            return np.zeros(len(rows), dtype=int)
        distance = ((rows[:, None, :3] - self.centers[None, :, :]) ** 2).sum(axis=2)
        return distance.argmin(axis=1)  # nearest cluster centre, like KMeans.predict

    def normalise(self, rows: np.ndarray) -> np.ndarray:
        regimes = self.regimes(rows)
        sensors = rows[:, 3:]
        normalised = (sensors - self.means[regimes]) / self.stds[regimes]
        return normalised[:, self.feature_idx].astype(np.float32)

    def _windows(self, normalised: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Window ending at each index; shorter histories are padded with the first row."""
        index = ends[:, None] + np.arange(-self.window_size + 1, 1)[None, :]
        return normalised[np.clip(index, 0, None)]

    def predict_last(self, rows: np.ndarray) -> float:
        normalised = self.normalise(rows)
        window = self._windows(normalised, np.array([len(rows) - 1]))
        return float(max(self.model(window)[0], 0.0))  # remaining life is never negative

    def trajectory(self, rows: np.ndarray) -> np.ndarray:
        """Predicted RUL as if the history had ended at every cycle."""
        normalised = self.normalise(rows)
        predictions = self.model(self._windows(normalised, np.arange(len(rows))))
        return np.maximum(predictions, 0.0)


# ----------------------------------------------------------------------------- #
# Bundle (exported models, demo engines, result tables)
# ----------------------------------------------------------------------------- #
class BundleError(RuntimeError):
    """Raised when the exported bundle is missing or incomplete."""


def _read_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(eq=False)  # eq=False keeps the object hashable (needed by lru_cache)
class Bundle:
    manifest: dict
    predictors: dict[str, SubsetPredictor]
    directory: Path
    results: dict

    @classmethod
    def load(cls, directory: Path | str) -> "Bundle":
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise BundleError(f"No model bundle found at {directory}. Run `python scripts/export_bundle.py`.")
        manifest = _read_json(manifest_path)
        predictors = {}
        for subset, entry in manifest["subsets"].items():
            with np.load(directory / f"weights_{subset}.npz") as weights, np.load(directory / f"preprocess_{subset}.npz") as pre:
                predictors[subset] = SubsetPredictor(
                    entry, {k: weights[k].astype(np.float32) for k in weights.files},
                    {k: pre[k] for k in pre.files})
        results_path = directory / "results.json"
        results = _read_json(results_path) if results_path.is_file() else {}
        return cls(manifest, predictors, directory, results)

    def predictor(self, subset: str) -> SubsetPredictor:
        if subset not in self.predictors:
            raise KeyError(subset)
        return self.predictors[subset]

    @lru_cache(maxsize=8)
    def demo_engines(self, subset: str) -> dict:
        path = self.directory / f"engines_{subset}.json.gz"
        if not path.is_file():
            raise KeyError(subset)
        return _read_json(path)

    def engine_summary(self, subset: str, engine: dict) -> dict:
        """Prediction for the end of a demo engine's recorded history."""
        predictor = self.predictor(subset)
        rows = validate_rows(engine["rows"])
        predicted = predictor.predict_last(rows)
        trajectory = predictor.trajectory(rows)
        picks = np.linspace(0, len(trajectory) - 1, num=min(len(trajectory), 40)).round().astype(int)
        return {
            "unit_id": engine["unit_id"], "cycles": len(rows), "actual_rul": engine["actual_rul"],
            "predicted_rul": round(predicted, 2), "error": round(predicted - engine["actual_rul"], 2),
            "status": health_status(predicted), "sparkline": [round(float(trajectory[i]), 1) for i in picks],
            "padded": len(rows) < predictor.window_size,
        }

    def engine_detail(self, subset: str, engine: dict) -> dict:
        predictor = self.predictor(subset)
        rows = validate_rows(engine["rows"])
        norm = predictor.normalise(rows)
        trajectory = predictor.trajectory(rows)
        cycles = engine["cycles"]
        last_cycle = len(rows)
        implied_actual = [engine["actual_rul"] + (last_cycle - i - 1) for i in range(last_cycle)]
        sensors = {name: [round(float(v), 4) for v in rows[:, 3 + SENSOR_COLUMNS.index(name)]]
                   for name in predictor.feature_columns}
        normalised = {name: [round(float(v), 4) for v in norm[:, j]] for j, name in enumerate(predictor.feature_columns)}
        return {
            "unit_id": engine["unit_id"], "cycles": cycles, "actual_rul": engine["actual_rul"],
            "predicted_rul": round(float(trajectory[-1]), 2),
            "status": health_status(float(trajectory[-1])),
            "trajectory": [round(float(v), 2) for v in trajectory],
            "implied_actual": implied_actual,
            "reliable_from_cycle": predictor.window_size,
            "features": predictor.feature_columns, "raw": sensors, "normalised": normalised,
            "regimes": predictor.regimes(rows).tolist(),
            "rows": [[round(float(v), 4) for v in row] for row in rows],  # all 24 inputs, for "load as sample"
        }
