"""Plots for training curves and prediction quality."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write images to files, never open a window
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_training_curves(history: dict[str, list[float]], best_epoch: int,
                         path: Path | str, title: str = "Training curves") -> Path:
    """Training vs validation loss (left) and validation RMSE (right)."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    left.plot(epochs, history["train_loss"], label="training loss", color="#2f6db5")
    left.plot(epochs, history["val_loss"], label="validation loss", color="#d9622b")
    right.plot(epochs, history["val_rmse"], label="validation RMSE", color="#2e8b57")
    for axis, ylabel in ((left, "loss (MSE)"), (right, "RMSE (cycles)")):
        if best_epoch > 0:
            axis.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch = {best_epoch}")
        axis.set_xlabel("epoch")
        axis.set_ylabel(ylabel)
        axis.legend()
        axis.grid(alpha=0.3)
    fig.suptitle(title)
    return _save(fig, path)


def plot_predicted_vs_actual(y_true, y_pred, path: Path | str, title: str = "Predicted vs actual RUL") -> Path:
    """Visualize predicted RUL against actual RUL using a scatter plot.

Points above the diagonal indicate overestimated remaining life,
while points below it indicate underestimated remaining life.
Points closer to the diagonal represent more accurate predictions.
"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    limit = float(max(y_true.max(), y_pred.max())) * 1.05
    fig, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.scatter(y_true, y_pred, s=18, alpha=0.7, color="#2f6db5")
    axis.plot([0, limit], [0, limit], color="red", linestyle="--", label="perfect prediction")
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.set_xlabel("actual RUL (cycles)")
    axis.set_ylabel("predicted RUL (cycles)")
    axis.set_title(title)
    axis.legend()
    axis.grid(alpha=0.3)
    return _save(fig, path)


def plot_residuals(errors, path: Path | str, title: str = "Residual distribution") -> Path:
    """Histogram of errors d = predicted - actual (right side = predicted too late)."""
    errors = np.asarray(errors)
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.hist(errors, bins=30, color="#2f6db5", edgecolor="white")
    axis.axvline(0, color="red", linestyle="--")
    axis.set_xlabel("error = predicted - actual (cycles)   [left: too early, right: too late]")
    axis.set_ylabel("number of engines")
    axis.set_title(title)
    return _save(fig, path)


def plot_per_engine(y_true, y_pred, path: Path | str, title: str = "Per-engine RUL prediction") -> Path:
    """Engines sorted by true RUL; actual and predicted curves side by side."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    order = np.argsort(y_true)
    fig, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(y_true[order], label="actual RUL", color="black", linewidth=1.5)
    axis.plot(y_pred[order], label="predicted RUL", color="#d9622b", linewidth=1.2, marker="o", markersize=3)
    axis.set_xlabel("test engines sorted by actual RUL")
    axis.set_ylabel("RUL (cycles)")
    axis.set_title(title)
    axis.legend()
    axis.grid(alpha=0.3)
    return _save(fig, path)
