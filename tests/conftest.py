"""Shared pytest fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from test_data import make_frame  # synthetic C-MAPSS-like table generator


@pytest.fixture(scope="session")
def synthetic_raw_dir(tmp_path_factory):
    """A tiny fake dataset in the real C-MAPSS file format (for fast tests only)."""
    folder = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(5)
    for subset, regimes in (("FD001", 1), ("FD002", 6), ("FD003", 1), ("FD004", 6)):
        train = make_frame(list(rng.integers(45, 70, 12)), regimes=regimes, seed=1)
        test_lengths = list(rng.integers(32, 60, 6))
        test_lengths[0] = 12  # a short engine that needs padding
        test = make_frame(test_lengths, regimes=regimes, seed=2)
        train.to_csv(folder / f"train_{subset}.txt", sep=" ", header=False, index=False)
        test.to_csv(folder / f"test_{subset}.txt", sep=" ", header=False, index=False)
        np.savetxt(folder / f"RUL_{subset}.txt", rng.integers(5, 120, 6), fmt="%d")
    return folder