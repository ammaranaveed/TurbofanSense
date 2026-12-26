"""Helpers that make experiments repeatable and force CPU execution."""
from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch to improve reproducibility.

Fixed random seeds help reduce variation between repeated runs,
but identical results across environments are not guaranteed.
"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.debug("Random seed set to %d", seed)


def get_device() -> torch.device:
    """This project always trains on the CPU."""
    return torch.device("cpu")
