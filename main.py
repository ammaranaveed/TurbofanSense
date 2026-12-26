"""TurbofanSense command line entry point: one place to start every step.

Usage (from the project root, with the virtual environment active):
    python main.py check                      # verify the environment
    python main.py inspect                    # inspect the NASA files and write the report
    python main.py prepare --subset all       # build the windowed arrays
    python main.py trace                      # shapes of one batch through every model
    python main.py train --arch lstm          # train one model (logged to MLflow)
    python main.py benchmark                  # MLP, CNN, LSTM on FD001-FD004
    python main.py tune --trials 12           # Optuna hyperparameter search
    python main.py register --subset all      # choose the best models and register them
    python main.py predict --engine 34        # predict with the registered model
    python main.py ui                         # MLflow UI at http://127.0.0.1:5000
    python main.py test                       # run the test suite

Everything after the command name is passed on to the underlying script, e.g.
    python main.py train --subset FD004 --arch cnn --epochs 5
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCRIPTS = {
    "check": "check_env.py",
    "inspect": "inspect_data.py",
    "prepare": "prepare_data.py",
    "trace": "trace_batch.py",
    "train": "train.py",
    "benchmark": "benchmark.py",
    "tune": "tune.py",
    "register": "register_model.py",
    "predict": "predict.py",
}
EXTRA_COMMANDS = {"ui": "start the MLflow UI on port 5000", "test": "run the pytest test suite"}


def build_command(name: str, extra_args: list[str]) -> list[str]:
    """Return the command line (as a list) that runs ``name``."""
    if name in SCRIPTS:
        return [sys.executable, str(ROOT / "scripts" / SCRIPTS[name]), *extra_args]
    if name == "test":
        return [sys.executable, "-m", "pytest", *(extra_args or ["-q"])]
    if name == "ui":
        from src.tracking.mlflow_logger import resolve_tracking_uri
        from src.utils.config import load_config

        uri = resolve_tracking_uri(load_config()["mlflow"]["tracking_uri"])
        return [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri, "--port", "5000", *extra_args]
    raise ValueError(f"Unknown command '{name}'.")


def main(argv: list[str] | None = None) -> int:
    choices = sorted([*SCRIPTS, *EXTRA_COMMANDS])
    parser = argparse.ArgumentParser(
        prog="python main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=choices, help="what to run")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="options passed to the command")
    parsed = parser.parse_args(argv)
    if parsed.command == "ui":
        print("MLflow UI: http://127.0.0.1:5000  (press Ctrl+C to stop)")
    return subprocess.call(build_command(parsed.command, parsed.args), cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())