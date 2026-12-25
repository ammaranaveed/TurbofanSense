"""Train one model on one C-MAPSS subset and log the run to MLflow.

Run from the project root:
    python scripts/train.py                              # settings from config.yaml
    python scripts/train.py --subset FD001 --arch cnn
    python scripts/train.py --arch lstm --epochs 5 --no-mlflow
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import DatasetFileError
from src.tracking.mlflow_logger import TrackingConfig
from src.training.pipeline import RunSettings, run_experiment
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", help="FD001..FD004")
    parser.add_argument("--arch", help="mlp, cnn or lstm")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, help="learning rate")
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()
    config = load_config()
    settings = RunSettings.from_config(
        config,
        subset=args.subset.upper() if args.subset else None,
        architecture=args.arch.lower() if args.arch else None,
        epochs=args.epochs, window_size=args.window_size, batch_size=args.batch_size,
        learning_rate=args.lr, hidden_size=args.hidden_size, num_layers=args.num_layers,
        dropout=args.dropout, weight_decay=args.weight_decay,
    )
    tracking = None if args.no_mlflow else TrackingConfig.from_config(config)
    try:
        result = run_experiment(settings, raw_dir=config["data"]["raw_dir"], tracking=tracking)
    except (DatasetFileError, ValueError, RuntimeError) as error:
        logging.getLogger("train").error("%s", error)
        return 1

    train = result.train_result
    print("\n" + "=" * 60)
    print(f"{settings.architecture.upper()} on {settings.subset}")
    print("=" * 60)
    print(f"epochs run / best epoch : {train.epochs_run} / {train.best_epoch}"
          f"{'  (early stopped)' if train.stopped_early else ''}")
    print(f"training time           : {train.train_seconds:.1f} s")
    print(f"validation RMSE / MAE   : {result.val_metrics['val_rmse']:.2f} / {result.val_metrics['val_mae']:.2f}")
    tm = result.test_metrics
    print(f"TEST (official) RMSE    : {tm['test_rmse']:.2f}")
    print(f"TEST (official) MAE     : {tm['test_mae']:.2f}")
    print(f"TEST NASA score         : {tm['test_nasa_score']:.1f}")
    print(f"TEST RMSE vs capped lbl : {tm['test_capped_rmse']:.2f}")
    print(f"artifacts folder        : {result.run_dir}")
    if result.run_id:
        print(f"MLflow run id           : {result.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())