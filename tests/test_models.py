"""Tests for the MLP, 1D-CNN and LSTM models."""
from __future__ import annotations

import pytest
import torch

from src.models import MODEL_REGISTRY, build_model, count_parameters

ARCHITECTURES = sorted(MODEL_REGISTRY)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("window_size,n_features", [(30, 15), (30, 17), (10, 14), (50, 16), (1, 5)])
def test_forward_output_shape(architecture, window_size, n_features):
    model = build_model(architecture, window_size, n_features, hidden_size=16, num_layers=2)
    output = model(torch.randn(8, window_size, n_features))
    assert output.shape == (8,)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_single_sample_batch_works(architecture):
    model = build_model(architecture, 30, 15, hidden_size=16)
    assert model(torch.randn(1, 30, 15)).shape == (1,)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("num_layers", [1, 2, 3])
def test_configurable_depth(architecture, num_layers):
    model = build_model(architecture, 30, 15, hidden_size=8, num_layers=num_layers)
    assert model(torch.randn(4, 30, 15)).shape == (4,)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_wrong_input_shape_raises(architecture):
    model = build_model(architecture, 30, 15, hidden_size=16)
    with pytest.raises(ValueError):
        model(torch.randn(4, 20, 15))  # wrong window length
    with pytest.raises(ValueError):
        model(torch.randn(4, 30, 10))  # wrong number of features
    with pytest.raises(ValueError):
        model(torch.randn(30, 15))  # missing batch dimension


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_eval_mode_is_deterministic(architecture):
    model = build_model(architecture, 30, 15, hidden_size=16, dropout=0.5)
    model.eval()
    x = torch.randn(6, 30, 15)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_gradients_reach_every_parameter(architecture):
    model = build_model(architecture, 30, 15, hidden_size=16)
    model.train()
    loss = model(torch.randn(8, 30, 15)).pow(2).mean()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_model_can_overfit_a_tiny_batch(architecture):
    """If backprop and the optimiser work, loss on a tiny fixed batch must fall."""
    torch.manual_seed(0)
    x, y = torch.randn(16, 30, 15), torch.rand(16) * 100
    model = build_model(architecture, 30, 15, hidden_size=32, num_layers=1, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.MSELoss()
    first = loss_fn(model(x), y).item()
    for _ in range(150):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < first * 0.5


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_config_and_parameter_count(architecture):
    model = build_model(architecture, 30, 15, hidden_size=16, num_layers=2, dropout=0.1)
    config = model.config()
    assert config["window_size"] == 30 and config["n_features"] == 15
    assert config["hidden_size"] == 16 and config["num_layers"] == 2
    assert count_parameters(model) > 0


def test_unknown_architecture_raises():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("transformer", 30, 15)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("kwargs", [{"hidden_size": 0}, {"num_layers": 0}, {"dropout": 1.0}, {"dropout": -0.1}])
def test_invalid_hyperparameters_raise(architecture, kwargs):
    with pytest.raises(ValueError):
        build_model(architecture, 30, 15, **kwargs)