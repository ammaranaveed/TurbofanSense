"""Choose the best model of a subset by validation RMSE and register it in MLflow.

Run from the project root:
    python scripts/register_model.py                  # subset from config.yaml (FD001)
    python scripts/register_model.py --subset all     # all four subsets
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import SUBSETS
from src.tracking.mlflow_logger import TrackingConfig
from src.tracking.registry import alias_for, register_best, selection_report
from src.utils.config import load_config


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", help="FD001..FD004 or 'all' (default: from config)")
    args = parser.parse_args()

    config = load_config()
    primary = config["data"]["subset"].upper()
    chosen = (args.subset or primary).upper()
    subsets = list(SUBSETS) if chosen == "ALL" else [chosen]
    if any(s not in SUBSETS for s in subsets):
        logging.getLogger("register").error("Choose from %s or 'all'.", SUBSETS)
        return 1

    tracking = TrackingConfig.from_config(config)
    for subset in subsets:
        try:
            extra = ("champion",) if subset == primary else ()
            best, version, candidates = register_best(subset, tracking, extra_aliases=extra)
        except ValueError as error:
            logging.getLogger("register").error("%s", error)
            return 1
        print("\n" + selection_report(candidates, best, version))
        print(f"Load it with:  models:/{tracking.registered_model_name}@{alias_for(subset)}"
              + ("   (or @champion)" if extra else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())