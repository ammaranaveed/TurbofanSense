"""Tune hyperparameters with Optuna (validation RMSE) and log everything to MLflow.

Run from the project root:
    python scripts/tune.py --trials 2            # pilot: 2 trials
    python scripts/tune.py --trials 12           # continue the same study up to 12 trials
    python scripts/tune.py --subset FD004 --trials 8
    python scripts/tune.py --arch cnn --trials 10

--trials is the TOTAL number of finished trials wanted. The study is stored in
optuna_study.db, so running the command again resumes where it stopped.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import optuna

from src.data.loader import SUBSETS, DatasetFileError
from src.models import MODEL_REGISTRY
from src.optimization.optuna_tuner import tune
from src.tracking.mlflow_logger import TrackingConfig
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", help="FD001..FD004 (default: from config)")
    parser.add_argument("--arch", help="mlp, cnn or lstm (default: from config)")
    parser.add_argument("--trials", type=int, help="total finished trials wanted (default: from config)")
    parser.add_argument("--epochs", type=int, help="override max epochs per trial")
    parser.add_argument("--study-name")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-final", action="store_true", help="skip the final retraining of the best trial")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # our own logging is enough
    args = parse_args()
    config = load_config()
    subset = (args.subset or config["data"]["subset"]).upper()
    architecture = (args.arch or config["model"]["architecture"]).lower()
    n_trials = args.trials if args.trials is not None else int(config["optuna"]["n_trials"])
    if subset not in SUBSETS or architecture not in MODEL_REGISTRY:
        logging.getLogger("tune").error("Choose a subset from %s and a model from %s.", SUBSETS, sorted(MODEL_REGISTRY))
        return 1

    tracking = None if args.no_mlflow else TrackingConfig.from_config(config)
    try:
        outcome = tune(config, subset, architecture, n_trials, epochs=args.epochs, tracking=tracking,
                       study_name=args.study_name, run_final=not args.no_final)
    except (DatasetFileError, ValueError, RuntimeError) as error:
        logging.getLogger("tune").error("%s", error)
        return 1

    print("\n" + "=" * 64)
    print(f"Optuna: {architecture.upper()} on {subset}  ({outcome.n_trials_total} finished trials)")
    print("=" * 64)
    print("best validation RMSE : %.2f" % outcome.best_value)
    print("best parameters      :")
    for name, value in outcome.best_params.items():
        print(f"    {name:<14} = {value}")
    if outcome.final is not None:
        print("\n" + outcome.files["summary_md"].read_text(encoding="utf-8"))
    for name, path in outcome.files.items():
        print(f"{name:<16}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
