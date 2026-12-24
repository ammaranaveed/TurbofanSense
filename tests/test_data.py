"""Tests for dataset loading, RUL generation, normalisation and windowing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import (
    ALL_COLUMNS, CYCLE_COLUMN, ID_COLUMN, SENSOR_COLUMNS, SETTING_COLUMNS,
    DatasetFileError, resolve_raw_dir,
)
from src.data.preprocessing import (
    RUL_COLUMN, RULPreprocessor, add_rul, build_prepared_data, make_last_windows,
    make_windows, split_engines,
)


def make_frame(lengths, regimes=1, seed=0) -> pd.DataFrame:
    """Small synthetic C-MAPSS-like table (used for unit tests only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit, length in enumerate(lengths, start=1):
        for cycle in range(1, length + 1):
            regime = int(rng.integers(0, regimes))
            settings = [10.0 * regime, 0.1 * regime, 60.0 + 10 * regime]
            sensors = rng.normal(loc=100 + 50 * regime, scale=1.0, size=21)
            sensors[0] = 518.67 + 100 * regime  # constant inside every regime
            sensors[4] = 14.62  # constant everywhere
            sensors[1] += 0.05 * cycle  # a sensor that drifts with age
            rows.append([unit, cycle, *settings, *sensors])
    return pd.DataFrame(rows, columns=ALL_COLUMNS)


# ----------------------------- RUL ---------------------------------------- #
def test_add_rul_counts_down_to_zero():
    result = add_rul(make_frame([10, 6]), rul_cap=None)
    for _, group in result.groupby(ID_COLUMN):
        assert group[RUL_COLUMN].iloc[-1] == 0
        assert group[RUL_COLUMN].iloc[0] == len(group) - 1


def test_add_rul_clips_and_does_not_modify_input():
    frame = make_frame([20])
    original = frame.copy()
    result = add_rul(frame, rul_cap=5)
    assert result[RUL_COLUMN].max() == 5
    pd.testing.assert_frame_equal(frame, original)


def test_add_rul_rejects_bad_cap():
    with pytest.raises(ValueError):
        add_rul(make_frame([5]), rul_cap=0)


# ----------------------------- split -------------------------------------- #
def test_split_engines_is_disjoint_and_complete():
    train_ids, val_ids = split_engines(range(1, 11), 0.2, seed=1)
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids) | set(val_ids) == set(range(1, 11))
    assert len(val_ids) == 2


def test_split_engines_is_reproducible():
    a = split_engines(range(1, 51), 0.2, seed=7)
    b = split_engines(range(1, 51), 0.2, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_split_engines_rejects_bad_input():
    with pytest.raises(ValueError):
        split_engines(range(1, 5), 1.5, seed=0)
    with pytest.raises(ValueError):
        split_engines([1], 0.2, seed=0)


# ----------------------------- normaliser --------------------------------- #
def test_single_condition_drops_constant_sensor_and_standardises():
    frame = make_frame([40, 40, 40])
    pre = RULPreprocessor(condition_aware=False).fit(frame)
    assert "sensor_5" in pre.dropped_columns
    assert "sensor_5" not in pre.feature_columns
    out = pre.transform(frame)
    assert np.allclose(out[pre.feature_columns].mean(), 0, atol=1e-4)
    assert np.allclose(out[pre.feature_columns].std(ddof=0), 1, atol=1e-3)


def test_condition_aware_normalises_inside_each_regime():
    frame = make_frame([80, 80, 80], regimes=3)
    pre = RULPreprocessor(condition_aware=True, n_clusters=3, seed=0).fit(frame)
    # sensor_1 is constant inside every regime, so it must be dropped
    assert "sensor_1" in pre.dropped_columns
    out = pre.transform(frame)
    regimes = pre.kmeans.predict(frame[SETTING_COLUMNS].to_numpy())
    for regime in range(3):
        block = out.loc[regimes == regime, pre.feature_columns]
        assert np.allclose(block.mean(), 0, atol=1e-3)


def test_preprocessor_is_fitted_on_train_only():
    train, other = make_frame([30, 30], seed=1), make_frame([30], seed=2) + 1000.0
    pre = RULPreprocessor(condition_aware=False).fit(train)
    means_before = pre.means_.copy()
    pre.transform(other)  # transforming new data must not change the fit
    assert np.array_equal(means_before, pre.means_)


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        RULPreprocessor(condition_aware=False).transform(make_frame([5]))


def test_fit_on_empty_table_raises():
    with pytest.raises(ValueError):
        RULPreprocessor(condition_aware=False).fit(make_frame([5]).iloc[0:0])


def test_preprocessor_save_and_load(tmp_path):
    frame = make_frame([30, 30])
    pre = RULPreprocessor(condition_aware=False).fit(frame)
    pre.save(tmp_path / "p.joblib")
    loaded = RULPreprocessor.load(tmp_path / "p.joblib")
    pd.testing.assert_frame_equal(pre.transform(frame), loaded.transform(frame))


# ----------------------------- windows ------------------------------------ #
def prepared_frame(lengths, window):
    frame = add_rul(make_frame(lengths), rul_cap=None)
    pre = RULPreprocessor(condition_aware=False).fit(frame)
    return pre.transform(frame), pre.feature_columns


def test_make_windows_shapes_and_targets():
    frame, features = prepared_frame([10, 8], window=4)
    X, y, ids = make_windows(frame, features, window_size=4, stride=1)
    assert X.shape == ((10 - 3) + (8 - 3), 4, len(features))
    assert y.shape == (X.shape[0],) and ids.shape == y.shape
    assert X.dtype == np.float32 and y.dtype == np.float32
    # first window of engine 1 ends at cycle 4 -> RUL = 10 - 4 = 6
    assert y[0] == 6
    # the last window of every engine has RUL 0
    assert y[ids == 1][-1] == 0 and y[ids == 2][-1] == 0


def test_windows_never_cross_engines():
    frame, features = prepared_frame([10, 8], window=4)
    X, _, ids = make_windows(frame, features, window_size=4)
    engine1 = frame[frame[ID_COLUMN] == 1][features].to_numpy()
    first_of_engine2 = frame[frame[ID_COLUMN] == 2][features].to_numpy()[0]
    for window, unit in zip(X, ids):
        if unit == 1:
            assert any(np.array_equal(window, engine1[i:i + 4]) for i in range(len(engine1) - 3))
    # no window of engine 1 may contain a row of engine 2
    assert not any(np.array_equal(row, first_of_engine2) for w in X[ids == 1] for row in w)


def test_make_windows_stride():
    frame, features = prepared_frame([13], window=4)
    X, _, _ = make_windows(frame, features, window_size=4, stride=3)
    assert X.shape[0] == len(range(3, 13, 3))


def test_make_windows_invalid_arguments():
    frame, features = prepared_frame([10], window=4)
    with pytest.raises(ValueError):
        make_windows(frame, features, window_size=0)
    with pytest.raises(ValueError):
        make_windows(frame, features, window_size=4, stride=0)
    with pytest.raises(ValueError):
        make_windows(frame, features, window_size=50)  # longer than any engine


def test_make_windows_empty_table_raises():
    frame, features = prepared_frame([10], window=4)
    with pytest.raises(ValueError):
        make_windows(frame.iloc[0:0], features, window_size=4)


def test_last_windows_pad_short_engines():
    frame, features = prepared_frame([10, 3], window=5)
    X, ids, padded = make_last_windows(frame, features, window_size=5)
    assert X.shape == (2, 5, len(features)) and list(ids) == [1, 2]
    assert padded == 1
    short = frame[frame[ID_COLUMN] == 2][features].to_numpy()
    assert np.array_equal(X[1][0], short[0])  # padding repeats the first row
    assert np.array_equal(X[1][-3:], short)  # real data sits at the end
    assert np.array_equal(X[0], frame[frame[ID_COLUMN] == 1][features].to_numpy()[-5:])


# ----------------------------- real data (optional) ----------------------- #
def _real_data_available() -> bool:
    try:
        resolve_raw_dir("data/raw")
        return True
    except DatasetFileError:
        return False


@pytest.mark.skipif(not _real_data_available(), reason="NASA dataset not downloaded")
@pytest.mark.parametrize("subset,n_test", [("FD001", 100), ("FD002", 259), ("FD003", 100), ("FD004", 248)])
def test_real_dataset_pipeline_shapes(subset, n_test):
    prepared = build_prepared_data(subset, window_size=30, raw_dir="data/raw")
    n_features = len(prepared.metadata["feature_columns"])
    assert prepared.X_test.shape == (n_test, 30, n_features)
    assert prepared.y_test.shape == (n_test,)
    assert prepared.X_train.shape[1:] == (30, n_features)
    assert prepared.y_train.max() <= 125
    assert np.isfinite(prepared.X_train).all() and np.isfinite(prepared.X_test).all()
    assert set(prepared.metadata["train_engine_ids"]).isdisjoint(prepared.metadata["val_engine_ids"])