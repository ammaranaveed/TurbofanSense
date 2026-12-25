"""Early stopping: stop training when validation loss stops improving."""
from __future__ import annotations

import math


class EarlyStopping:
    """Track the best validation loss and signal when patience runs out.

    Overfitting means the training loss keeps falling while the validation loss
    starts rising. Early stopping halts training shortly after the validation
    loss stops improving, and we keep the weights of the best epoch.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False

    def step(self, loss: float, epoch: int) -> bool:
        """Record one epoch. Returns True if this epoch is the new best."""
        improved = math.isfinite(loss) and loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = loss
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved