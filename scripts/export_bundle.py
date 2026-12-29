"""Export the registered champion models and demo data for the web API.

Run from the project root (after benchmark, tuning and register_model):
    python scripts/export_bundle.py
It writes api/bundle/ (about a few MB). Commit that folder so the API can be deployed.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import SUBSETS, DatasetFileError
from src.inference.export import build_bundle
from src.tracking.mlflow_logger import TrackingConfig
from src.utils.config import load_config


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "api" / "bundle")
    parser.add_argument("--demo-engines", type=int, default=16, help="demo engines per subset")
    args = parser.parse_args()

    config = load_config()
    tracking = TrackingConfig.from_config(config)
    try:
        entries = build_bundle(tracking, config["data"]["raw_dir"], ROOT / "reports" / "results",
                               args.out, SUBSETS, args.demo_engines)
    except (LookupError, DatasetFileError, ValueError) as error:
        logging.getLogger("export").error("%s", error)
        return 1
    print(f"\nBundle written to {args.out}")
    for subset, entry in entries.items():
        print(f"  {subset}: {entry['architecture'].upper()} ({entry['label']}), window {entry['window_size']}, "
              f"{entry['n_parameters']:,} parameters, registry v{entry['registry']['version']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
