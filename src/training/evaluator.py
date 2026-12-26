"""Prediction and evaluation helpers (always in eval mode, without gradients)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.utils.metrics import compute_metrics


@torch.no_grad()  # no gradients are needed when we only predict
def predict_array(
    model: nn.Module, X: np.ndarray, device: torch.device | None = None, batch_size: int = 1024
) -> np.ndarray:
    """Predict RUL for windows ``X`` of shape (n, window, features)."""
    device = device or torch.device("cpu")
    model.eval()  # switches dropout off
    tensor = torch.as_tensor(np.asarray(X, dtype=np.float32))
    outputs = [model(tensor[i:i + batch_size].to(device)).cpu() for i in range(0, len(tensor), batch_size)]
    return torch.cat(outputs).numpy()


@torch.no_grad()
# Weight each batch loss by its sample count so that a smaller
# final batch does not contribute equally to a full batch.
def evaluation_pass(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> float:
    """Return the mean loss of ``model`` over a whole loader (eval mode)."""
    model.eval()
    total, count = 0.0, 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        loss = loss_fn(model(features), targets)
        total += loss.item() * len(targets)
        count += len(targets)
    return total / count


@dataclass
class EvaluationResult:
    """Metrics plus the predictions they were computed from."""

    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray


def evaluate_arrays(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device | None = None,
    clip_min: float | None = 0.0,
) -> EvaluationResult:
    """Predict ``X`` and score against ``y``.

    Predictions are clipped at ``clip_min`` because a negative remaining life
    has no physical meaning.
    """
    predictions = predict_array(model, X, device)
    if clip_min is not None:
        predictions = np.maximum(predictions, clip_min)
    return EvaluationResult(compute_metrics(y, predictions), np.asarray(y, dtype=np.float64), predictions)


def per_engine_table(unit_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """One row per test engine: actual RUL, predicted RUL and the error."""
    table = pd.DataFrame({
        "unit_id": np.asarray(unit_ids, dtype=int),
        "actual_rul": np.asarray(y_true, dtype=float),
        "predicted_rul": np.round(np.asarray(y_pred, dtype=float), 2),
    })
    table["error"] = (table["predicted_rul"] - table["actual_rul"]).round(2)
    table["abs_error"] = table["error"].abs()
    return table
