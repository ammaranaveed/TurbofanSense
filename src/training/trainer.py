"""Reusable training engine shared by MLP, CNN and LSTM."""
from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.early_stopping import EarlyStopping
from src.training.evaluator import evaluation_pass
from src.utils.reproducibility import get_device

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Everything we learn from one training run."""

    history: dict[str, list[float]] = field(default_factory=dict)
    best_epoch: int = 0
    best_val_loss: float = math.inf
    best_val_rmse: float = math.inf
    epochs_run: int = 0
    stopped_early: bool = False
    train_seconds: float = 0.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float | None = None,
) -> float:
    """Run one pass over the training data and return the mean training loss."""
    model.train()  # dropout ON
    total, count = 0.0, 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        optimizer.zero_grad()                       # 1. clear old gradients
        predictions = model(features)               # 2. forward pass
        loss = loss_fn(predictions, targets)        # 3. how wrong are we?
        loss.backward()                             # 4. backpropagation: compute gradients
        if grad_clip:                               # 5. stop exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()                            # 6. update the weights
        total += loss.item() * len(targets)
        count += len(targets)
    return total / count


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float = 0.0,
    patience: int = 10,
    grad_clip: float | None = 1.0,
    device: torch.device | None = None,
    checkpoint_path: Path | str | None = None,
    checkpoint_extra: dict | None = None,
    epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
) -> TrainResult:
    """Train ``model`` with early stopping and restore its best weights.

    The loss is mean squared error, so validation RMSE = sqrt(validation loss).
    Training stops when the validation loss has not improved for ``patience``
    epochs. The best epoch's weights are saved to ``checkpoint_path``.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be > 0, got {learning_rate}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")

    device = device or get_device()
    model.to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    stopper = EarlyStopping(patience=patience)
    result = TrainResult(history={"train_loss": [], "val_loss": [], "val_rmse": []})
    best_state = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, grad_clip)
        if not math.isfinite(train_loss):
            raise RuntimeError(
                "Training diverged (loss is NaN or infinite). Try a smaller learning rate."
            )
        val_loss = evaluation_pass(model, val_loader, loss_fn, device)
        val_rmse = math.sqrt(val_loss)

        result.history["train_loss"].append(train_loss)
        result.history["val_loss"].append(val_loss)
        result.history["val_rmse"].append(val_rmse)
        result.epochs_run = epoch

        improved = stopper.step(val_loss, epoch)
        if improved:
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": best_state, "best_epoch": epoch, **(checkpoint_extra or {})},
                           checkpoint_path)

        logger.info(
            "epoch %3d/%d | train_loss %9.2f | val_loss %9.2f | val_rmse %6.2f%s",
            epoch, epochs, train_loss, val_loss, val_rmse, "  *best*" if improved else "",
        )
        if epoch_callback is not None:
            epoch_callback(epoch, {"train_loss": train_loss, "val_loss": val_loss, "val_rmse": val_rmse})
        if stopper.should_stop:
            result.stopped_early = True
            logger.info("Early stopping: no improvement for %d epochs.", patience)
            break

    if best_state is not None:
        model.load_state_dict(best_state)  # go back to the best epoch
    result.best_epoch = stopper.best_epoch
    result.best_val_loss = stopper.best_loss
    result.best_val_rmse = math.sqrt(stopper.best_loss)
    result.train_seconds = time.perf_counter() - started
    return result