"""Tests for the PyTorch Dataset and DataLoader."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset import RULWindowDataset, make_dataloader


def sample_arrays(n=50, window=30, features=15):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, window, features)), rng.uniform(0, 125, size=n)


def test_dataset_length_and_sample_shapes():
    X, y = sample_arrays()
    dataset = RULWindowDataset(X, y, window_size=30)
    assert len(dataset) == 50
    window, target = dataset[0]
    assert window.shape == (30, 15)
    assert target.shape == ()


def test_dataset_dtypes_are_float32():
    X, y = sample_arrays()  # float64 input must be converted
    window, target = RULWindowDataset(X, y)[3]
    assert window.dtype == torch.float32 and target.dtype == torch.float32


def test_dataloader_batch_shapes():
    X, y = sample_arrays(n=50)
    loader = make_dataloader(RULWindowDataset(X, y), batch_size=16, shuffle=False)
    features, targets = next(iter(loader))
    assert features.shape == (16, 30, 15)
    assert targets.shape == (16,)
    assert len(loader) == 4  # 50 windows -> 3 full batches + 1 partial


def test_dataloader_shuffle_is_reproducible():
    X, y = sample_arrays()
    dataset = RULWindowDataset(X, y)
    first = next(iter(make_dataloader(dataset, 10, shuffle=True, seed=1)))[1]
    second = next(iter(make_dataloader(dataset, 10, shuffle=True, seed=1)))[1]
    assert torch.equal(first, second)


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        RULWindowDataset(np.zeros((0, 30, 15)), np.zeros(0))


def test_wrong_window_size_is_rejected():
    X, y = sample_arrays(window=30)
    with pytest.raises(ValueError, match="length 20"):
        RULWindowDataset(X, y, window_size=20)


def test_mismatched_lengths_are_rejected():
    X, y = sample_arrays(n=10)
    with pytest.raises(ValueError, match="targets"):
        RULWindowDataset(X, y[:5])


def test_wrong_dimensions_are_rejected():
    with pytest.raises(ValueError):
        RULWindowDataset(np.zeros((10, 15)), np.zeros(10))
    with pytest.raises(ValueError):
        RULWindowDataset(np.zeros((10, 30, 15)), np.zeros((10, 1)))


def test_nan_values_are_rejected():
    X, y = sample_arrays()
    X[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        RULWindowDataset(X, y)


def test_invalid_batch_size_is_rejected():
    X, y = sample_arrays()
    with pytest.raises(ValueError):
        make_dataloader(RULWindowDataset(X, y), batch_size=0)