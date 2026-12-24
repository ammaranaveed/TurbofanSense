"""PyTorch Dataset and DataLoader helpers for windowed C-MAPSS data."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import PreparedData


class RULWindowDataset(Dataset):
    """Sliding windows of sensor readings and their RUL targets.

    * ``X`` has shape (n_windows, window_size, n_features)
    * ``y`` has shape (n_windows,)

    ``__getitem__`` returns one ``(window, target)`` pair as float32 tensors with
    shapes ``(window_size, n_features)`` and ``()``. A DataLoader stacks them
    into ``(batch, window_size, n_features)`` and ``(batch,)``.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, window_size: int | None = None) -> None:
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 3:
            raise ValueError(f"X must have 3 dimensions (windows, time, features), got {X.ndim}.")
        if y.ndim != 1:
            raise ValueError(f"y must have 1 dimension, got {y.ndim}.")
        if len(X) == 0:
            raise ValueError("Dataset is empty: X contains no windows.")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} windows but y has {len(y)} targets.")
        if window_size is not None and X.shape[1] != window_size:
            raise ValueError(f"Expected windows of length {window_size}, got {X.shape[1]}.")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("X or y contains NaN or infinite values.")
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]

    @property
    def window_size(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[2])


def make_dataloader(
    dataset: Dataset, batch_size: int, shuffle: bool = False, seed: int = 42
) -> DataLoader:
    """Create a DataLoader that is safe on Windows (no worker processes)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # worker processes are slow and fragile on Windows
        generator=generator if shuffle else None,
    )


def build_dataloaders(
    prepared: PreparedData, batch_size: int, seed: int = 42
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return (train, validation, test) loaders for one prepared subset.

    The test loader uses the official, unclipped RUL labels.
    """
    window = prepared.X_train.shape[1]
    train = RULWindowDataset(prepared.X_train, prepared.y_train, window)
    val = RULWindowDataset(prepared.X_val, prepared.y_val, window)
    test = RULWindowDataset(prepared.X_test, prepared.y_test, window)
    return (
        make_dataloader(train, batch_size, shuffle=True, seed=seed),
        make_dataloader(val, batch_size, shuffle=False),
        make_dataloader(test, batch_size, shuffle=False),
    )