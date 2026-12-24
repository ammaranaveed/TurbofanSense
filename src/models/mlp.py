"""Multi-layer perceptron baseline."""
from __future__ import annotations

import torch
from torch import nn

from src.models.base import RULModel


class MLPRegressor(RULModel):
    """Flatten the window, then Linear -> ReLU -> Dropout blocks and one output.

    Shapes: (B, W, F) -> flatten (B, W*F) -> hidden (B, H) -> output (B,)
    """

    def __init__(self, window_size: int, n_features: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__(window_size, n_features, hidden_size, num_layers, dropout)
        layers: list[nn.Module] = [nn.Flatten()]
        in_features = window_size * n_features
        for _ in range(num_layers):
            layers += [nn.Linear(in_features, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            in_features = hidden_size
        self.body = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        return self.output(self.body(x)).squeeze(-1)