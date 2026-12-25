"""Tests for RMSE, MAE and the NASA asymmetric score."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.utils.metrics import compute_metrics, mae, nasa_score, prediction_errors, rmse


def test_error_sign_convention_predicted_minus_actual():
    assert prediction_errors([100], [110])[0] == 10   # late prediction -> positive
    assert prediction_errors([100], [90])[0] == -10   # early prediction -> negative


def test_rmse_and_mae_hand_calculated():
    y_true, y_pred = [10, 20, 30], [12, 18, 36]  # errors 2, -2, 6
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt((4 + 4 + 36) / 3))
    assert mae(y_true, y_pred) == pytest.approx(10 / 3)


def test_perfect_prediction_scores_zero():
    values = [5, 50, 120]
    assert rmse(values, values) == 0 and mae(values, values) == 0 and nasa_score(values, values) == 0


def test_nasa_score_hand_calculated():
    # early by 13 -> exp(1) - 1 ; late by 10 -> exp(1) - 1
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)
    # both together add up
    assert nasa_score([50, 50], [37, 60]) == pytest.approx(2 * (math.e - 1))


def test_nasa_score_punishes_late_more_than_early():
    assert nasa_score([100], [120]) > nasa_score([100], [80])


def test_nasa_score_is_never_negative():
    rng = np.random.default_rng(0)
    assert nasa_score(rng.uniform(0, 100, 50), rng.uniform(0, 100, 50)) >= 0


def test_compute_metrics_returns_all_three():
    result = compute_metrics([10, 20], [11, 19])
    assert set(result) == {"rmse", "mae", "nasa_score"}


def test_shape_mismatch_empty_and_nan_are_rejected():
    with pytest.raises(ValueError, match="mismatch"):
        rmse([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="empty"):
        mae([], [])
    with pytest.raises(ValueError, match="NaN"):
        nasa_score([1.0, 2.0], [1.0, float("nan")])