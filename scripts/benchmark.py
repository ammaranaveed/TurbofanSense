"""Benchmark MLP, CNN and LSTM on FD001-FD004.

Run from the project root:
    python scripts/benchmark.py                          # everything (about 25-40 minutes)
    python scripts/benchmark.py --subsets FD001          # one subset only
    python scripts/benchmark.py --subsets FD001 FD003 --archs mlp lstm
    python scripts/benchmark.py --summary-only           # rebuild report and charts
    python scripts/benchmark.py --subsets FD001 --epochs 3 --no-mlflow   # quick check

Results are appended to reports/results/benchmark_results.csv after every model,
so you can run the subsets in several sessions and build the report at the end.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import SUBSETS, DatasetFileError
from src.models import MODEL_REGISTRY
from src.tracking.mlflow_logger import TrackingConfig
from src.training.benchmark import DEFAULT_RESULTS_CSV, run_benchmark, summarise
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS), help="default: all four")
    parser.add_argument("--archs", nargs="+", default=["mlp", "cnn", "lstm"])
    parser.add_argument("--epochs", type=int, help="override max epochs (quick checks)")
    parser.add_argument(
    "--no-mlflow",
    action="store_true",
    help="Disable MLflow tracking while still running benchmarks and saving local results.")
    parser.add_argument("--summary-only", action="store_true", help="only rebuild the report and charts")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    args = parse_args()
    subsets = [s.upper() for s in args.subsets]
    archs = [a.lower() for a in args.archs]
    if any(s not in SUBSETS for s in subsets) or any(a not in MODEL_REGISTRY for a in archs):
        logging.getLogger("benchmark").error("Choose subsets from %s and models from %s.", SUBSETS, sorted(MODEL_REGISTRY))
        return 1

    config = load_config()
    tracking = None if args.no_mlflow else TrackingConfig.from_config(config)
    try:
        if not args.summary_only:
            run_benchmark(config, subsets, archs, epochs=args.epochs, tracking=tracking)
        files = summarise(DEFAULT_RESULTS_CSV, tracking=tracking)
    except (DatasetFileError, ValueError, RuntimeError) as error:
        logging.getLogger("benchmark").error("%s", error)
        return 1

    print("\n" + files["summary"].read_text(encoding="utf-8"))
    print(f"Report : {files['summary']}")
    print(f"Charts : {files['rmse_chart']}\n         {files['nasa_chart']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
