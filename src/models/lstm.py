"""LSTM regressor."""
from __future__ import annotations

import torch
from torch import nn

from src.models.base import RULModel


class LSTMRegressor(RULModel):
    """An LSTM reads the window cycle by cycle and remembers the trend.

    Shapes: (B, W, F) -> LSTM output (B, W, H) -> last time step (B, H)
            -> fully connected head -> output (B,)
    """

    def __init__(self, window_size: int, n_features: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__(window_size, n_features, hidden_size, num_layers, dropout)
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # input is (batch, time, features)
            dropout=dropout if num_layers > 1 else 0.0,  # only between LSTM layers
        )
        head_size = max(hidden_size // 2, 8)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, head_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        sequence_output, _ = self.lstm(x)
        last_step = sequence_output[:, -1, :]
        return self.head(last_step).squeeze(-1)