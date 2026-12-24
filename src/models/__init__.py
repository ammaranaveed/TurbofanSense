"""Model factory used by training, tuning and prediction code."""
from __future__ import annotations

from torch import nn

from src.models.base import RULModel
from src.models.cnn import CNN1DRegressor
from src.models.lstm import LSTMRegressor
from src.models.mlp import MLPRegressor

MODEL_REGISTRY: dict[str, type[RULModel]] = {
    "mlp": MLPRegressor,
    "cnn": CNN1DRegressor,
    "lstm": LSTMRegressor,
}


def build_model(architecture: str, window_size: int, n_features: int,
                hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2) -> RULModel:
    """Create a model by name: 'mlp', 'cnn' or 'lstm'."""
    key = architecture.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture '{architecture}'. Choose from {sorted(MODEL_REGISTRY)}.")
    return MODEL_REGISTRY[key](
        window_size=window_size, n_features=n_features,
        hidden_size=hidden_size, num_layers=num_layers, dropout=dropout,
    )


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)