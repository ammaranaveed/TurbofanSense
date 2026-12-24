"""Shared base class so MLP, CNN and LSTM have one consistent interface."""
from __future__ import annotations

import torch
from torch import nn


class RULModel(nn.Module):
    """Base class: input (batch, window_size, n_features) -> output (batch,)."""

    def __init__(self, window_size: int, n_features: int, hidden_size: int,
                 num_layers: int, dropout: float) -> None:
        super().__init__()
        if window_size < 1 or n_features < 1:
            raise ValueError("window_size and n_features must be >= 1.")
        if hidden_size < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.window_size = window_size
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

    def check_input(self, x: torch.Tensor) -> None:
        """Raise a clear error if the input tensor has the wrong shape."""
        if x.ndim != 3:
            raise ValueError(
                f"Expected input (batch, {self.window_size}, {self.n_features}), "
                f"got a tensor with {x.ndim} dimensions {tuple(x.shape)}."
            )
        if x.shape[1] != self.window_size or x.shape[2] != self.n_features:
            raise ValueError(
                f"Expected input (batch, {self.window_size}, {self.n_features}), "
                f"got {tuple(x.shape)}."
            )

    def config(self) -> dict:
        """Hyperparameters needed to rebuild this model."""
        return {
            "architecture": type(self).__name__,
            "window_size": self.window_size,
            "n_features": self.n_features,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
        }