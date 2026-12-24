"""One-dimensional convolutional network over the time axis."""
from __future__ import annotations

import torch
from torch import nn

from src.models.base import RULModel


class CNN1DRegressor(RULModel):
    """Conv1d blocks slide over time and learn local degradation patterns.

    Shapes: (B, W, F) -> transpose (B, F, W) -> conv blocks (B, H, W')
            -> flatten (B, H*W') -> fully connected (B, H) -> output (B,)
    Conv1d wants channels first, so the sensors act as the "channels".
    """

    def __init__(self, window_size: int, n_features: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2, kernel_size: int = 3) -> None:
        super().__init__(window_size, n_features, hidden_size, num_layers, dropout)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd number, got {kernel_size}")
        blocks: list[nn.Module] = []
        in_channels, length = n_features, window_size
        for _ in range(num_layers):
            blocks += [
                nn.Conv1d(in_channels, hidden_size, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
            ]
            if length >= 2:  # halve the time length, but never below 1
                blocks.append(nn.MaxPool1d(2))
                length //= 2
            in_channels = hidden_size
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_size * length, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.check_input(x)
        x = x.transpose(1, 2)  # (B, W, F) -> (B, F, W)
        return self.output(self.head(self.conv(x))).squeeze(-1)