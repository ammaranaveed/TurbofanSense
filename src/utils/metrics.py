"""Evaluation metrics for Remaining Useful Life prediction.

Error sign convention used everywhere in this project:

    error d = predicted RUL - actual RUL

* d < 0  -> the model predicted failure too EARLY  (safe, small penalty)
* d > 0  -> the model predicted failure too LATE   (dangerous, big penalty)
"""
from __future__ import annotations

import numpy as np

NASA_EARLY_DIVISOR = 13.0  # a1: used when d < 0
NASA_LATE_DIVISOR = 10.0  # a2: used when d >= 0


def _prepare(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Convert to 1-D float arrays and validate them."""
    true = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {true.shape} vs y_pred {pred.shape}.")
    if true.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError("y_true or y_pred contains NaN or infinite values.")
    return true, pred


def prediction_errors(y_true, y_pred) -> np.ndarray:
    """Return d = predicted - actual for every sample."""
    true, pred = _prepare(y_true, y_pred)
    return pred - true


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    errors = prediction_errors(y_true, y_pred)
    return float(np.sqrt(np.mean(errors ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(prediction_errors(y_true, y_pred))))


def nasa_score(y_true, y_pred) -> float:
    """NASA asymmetric scoring function (lower is better).

    score = sum( exp(-d/13) - 1  if d < 0
                 exp( d/10) - 1  if d >= 0 )
    Late predictions (d > 0) are punished harder than early ones.
    """
    d = prediction_errors(y_true, y_pred)
    penalty = np.where(
        d < 0,
        np.exp(-d / NASA_EARLY_DIVISOR) - 1.0,
        np.exp(d / NASA_LATE_DIVISOR) - 1.0,
    )
    return float(np.sum(penalty))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Return RMSE, MAE and the NASA score in one dictionary.

RMSE and MAE measure prediction errors in RUL cycles.
The NASA score applies an asymmetric penalty to prediction errors.
Lower values indicate better performance for all three metrics.
"""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }
