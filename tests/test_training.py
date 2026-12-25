"""Tests for early stopping, the training engine and the evaluator."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset import RULWindowDataset, make_dataloader
from src.models import build_model
from src.training.early_stopping import EarlyStopping
from src.training.evaluator import evaluate_arrays, per_engine_table, predict_array
from src.training.trainer import fit


def learnable_loaders(n=256, window=10, features=4, seed=0):
    """A regression task a small model can solve: target = scaled mean of the window."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, window, features)).astype("float32")
    y = (X.mean(axis=(1, 2)) * 40 + 60).astype("float32")
    split = int(n * 0.75)
    train = make_dataloader(RULWindowDataset(X[:split], y[:split]), 32, shuffle=True, seed=1)
    val = make_dataloader(RULWindowDataset(X[split:], y[split:]), 64)
    return train, val, X, y


# ------------------------------ early stopping ---------------------------- #
def test_early_stopping_stops_after_patience():
    stopper = EarlyStopping(patience=3)
    assert stopper.step(10.0, 1) is True
    assert stopper.step(9.0, 2) is True
    assert [stopper.step(9.5, e) for e in (3, 4, 5)] == [False, False, False]
    assert stopper.should_stop and stopper.best_epoch == 2 and stopper.best_loss == 9.0


def test_early_stopping_counter_resets_on_improvement():
    stopper = EarlyStopping(patience=2)
    stopper.step(5.0, 1)
    stopper.step(6.0, 2)
    stopper.step(4.0, 3)  # improvement resets the counter
    stopper.step(4.5, 4)
    assert not stopper.should_stop


def test_early_stopping_treats_nan_as_no_improvement():
    stopper = EarlyStopping(patience=1)
    stopper.step(1.0, 1)
    assert stopper.step(float("nan"), 2) is False and stopper.should_stop


def test_early_stopping_rejects_bad_arguments():
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)
    with pytest.raises(ValueError):
        EarlyStopping(min_delta=-1)


# ------------------------------ training engine --------------------------- #
@pytest.mark.parametrize("architecture", ["mlp", "cnn", "lstm"])
def test_fit_learns_and_records_history(architecture, tmp_path):
    torch.manual_seed(0)
    train, val, _, _ = learnable_loaders()
    model = build_model(architecture, 10, 4, hidden_size=16, num_layers=1, dropout=0.0)
    calls = []
    result = fit(model, train, val, epochs=15, learning_rate=0.01, patience=15,
                 checkpoint_path=tmp_path / "best.pt", checkpoint_extra={"architecture": architecture},
                 epoch_callback=lambda epoch, metrics: calls.append(epoch))
    assert result.epochs_run == 15 and calls == list(range(1, 16))
    assert len(result.history["train_loss"]) == len(result.history["val_loss"]) == 15
    assert result.history["train_loss"][-1] < result.history["train_loss"][0]
    assert result.best_val_rmse == pytest.approx(result.best_val_loss ** 0.5)
    checkpoint = torch.load(tmp_path / "best.pt")
    assert checkpoint["architecture"] == architecture and "state_dict" in checkpoint


def test_fit_restores_best_weights_and_stops_early():
    torch.manual_seed(0)
    train, val, _, _ = learnable_loaders()
    model = build_model("mlp", 10, 4, hidden_size=16, num_layers=1, dropout=0.0)
    result = fit(model, train, val, epochs=200, learning_rate=0.05, patience=3)
    assert result.stopped_early and result.epochs_run < 200
    loss = torch.nn.MSELoss()
    from src.training.evaluator import evaluation_pass
    final_val_loss = evaluation_pass(model, val, loss, torch.device("cpu"))
    assert final_val_loss == pytest.approx(result.best_val_loss, rel=1e-4)  # best epoch restored


def test_fit_detects_divergence():
    train, val, _, _ = learnable_loaders()
    model = build_model("mlp", 10, 4, hidden_size=8, num_layers=1, dropout=0.0)
    with pytest.raises(RuntimeError, match="diverged"):
        fit(model, train, val, epochs=50, learning_rate=1e9, patience=50, grad_clip=None)


def test_fit_rejects_bad_arguments():
    train, val, _, _ = learnable_loaders()
    model = build_model("mlp", 10, 4, hidden_size=8)
    for kwargs in ({"epochs": 0, "learning_rate": 0.1}, {"epochs": 1, "learning_rate": 0},
                   {"epochs": 1, "learning_rate": 0.1, "weight_decay": -1}):
        with pytest.raises(ValueError):
            fit(model, train, val, **kwargs)


def test_training_changes_weights_but_eval_does_not():
    train, val, X, _ = learnable_loaders()
    model = build_model("mlp", 10, 4, hidden_size=8, num_layers=1)
    before = [p.clone() for p in model.parameters()]
    predict_array(model, X)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))  # predicting never learns
    fit(model, train, val, epochs=2, learning_rate=0.05)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


# ------------------------------ evaluator --------------------------------- #
def test_predict_array_shape_and_eval_mode():
    model = build_model("lstm", 10, 4, hidden_size=8, dropout=0.5)
    X = np.random.default_rng(0).normal(size=(37, 10, 4)).astype("float32")
    first, second = predict_array(model, X, batch_size=16), predict_array(model, X, batch_size=16)
    assert first.shape == (37,) and np.array_equal(first, second)
    assert not model.training


def test_evaluate_arrays_clips_negative_predictions():
    model = build_model("mlp", 10, 4, hidden_size=8)
    with torch.no_grad():
        model.output.bias.fill_(-1000.0)  # force negative predictions
    X = np.zeros((5, 10, 4), dtype="float32")
    result = evaluate_arrays(model, X, np.array([10, 20, 30, 40, 50.0]))
    assert (result.y_pred == 0).all()
    assert result.metrics["mae"] == pytest.approx(30.0)


def test_per_engine_table_columns_and_error_sign():
    table = per_engine_table([1, 2], [100, 50], [110.0, 40.0])
    assert list(table.columns) == ["unit_id", "actual_rul", "predicted_rul", "error", "abs_error"]
    assert list(table["error"]) == [10.0, -10.0] and list(table["abs_error"]) == [10.0, 10.0]