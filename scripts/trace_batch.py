"""Trace one real batch through each model and print every tensor shape.

This answers the viva question "trace one batch through your model".

Run from the project root (after prepare_data.py):
    python scripts/trace_batch.py
    python scripts/trace_batch.py --subset FD004 --arch lstm
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from src.data.dataset import build_dataloaders
from src.data.preprocessing import load_prepared
from src.models import MODEL_REGISTRY, build_model, count_parameters
from src.utils.config import load_config
from src.utils.reproducibility import set_seed

logger = logging.getLogger("trace_batch")


def describe(value) -> str:
    """Describe tensor shapes, also inside tuples (the LSTM returns a tuple)."""
    if isinstance(value, torch.Tensor):
        return str(tuple(value.shape))
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(describe(v) for v in value) + ")"
    return type(value).__name__


def trace(model: nn.Module, batch: torch.Tensor) -> None:
    """Run one forward pass and print the output shape of every leaf layer.

Forward hooks capture intermediate layer outputs during prediction.
Evaluation mode and disabled gradients ensure that tracing does
not perform a training step or update model parameters.
"""
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            print(f"  {name:<22}{type(module).__name__:<12} -> {describe(output)}")
        return hook

    for name, module in model.named_modules():
        if name and not list(module.children()):  # leaf layers only
            handles.append(module.register_forward_hook(make_hook(name)))
    model.eval()
    with torch.no_grad():
        output = model(batch)
    for handle in handles:
        handle.remove()
    print(f"  {'final output':<34} -> {describe(output)}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--arch", default="all", help="mlp, cnn, lstm or all")
    args = parser.parse_args()

    config = load_config()
    subset = (args.subset or config["data"]["subset"]).upper()
    seed = int(config["project"]["seed"])
    set_seed(seed)
    try:
        prepared = load_prepared(ROOT / config["data"]["processed_dir"] / subset)
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1

    train_loader, _, _ = build_dataloaders(prepared, int(config["training"]["batch_size"]), seed)
    features, targets = next(iter(train_loader))
    print(f"\nSubset {subset}: one training batch")
    print(f"  features {tuple(features.shape)} {features.dtype}  = (batch, window, sensors)")
    print(f"  targets  {tuple(targets.shape)} {targets.dtype}  = (batch,)")

    model_cfg = config["model"]
    names = sorted(MODEL_REGISTRY) if args.arch == "all" else [args.arch.lower()]
    for name in names:
        model = build_model(
            name, features.shape[1], features.shape[2],
            hidden_size=int(model_cfg["hidden_size"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
        )
        print(f"\n--- {name.upper()} ({count_parameters(model):,} trainable parameters) ---")
        print(f"  {'input':<34} -> {tuple(features.shape)}")
        trace(model, features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
