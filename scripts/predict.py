"""Predict Remaining Useful Life with the registered MLflow model (fresh process).

Run from the project root:
    python scripts/predict.py --subset FD001 --engine 34      # one official test engine
    python scripts/predict.py --subset FD001 --all-test       # all test engines + metrics
    python scripts/predict.py --subset FD001 --input my_engine.txt
    add --json for machine-readable output

--input expects the C-MAPSS layout without header: 26 columns (unit, cycle, 3 settings,
21 sensors) or 24 columns (3 settings, 21 sensors), separated by spaces or commas.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")  # keep the output clean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.loader import (
    ALL_COLUMNS, ID_COLUMN, SENSOR_COLUMNS, SETTING_COLUMNS, SUBSETS, DatasetFileError, load_rul, load_test,
)
from src.inference.predictor import RULPredictor
from src.tracking.mlflow_logger import TrackingConfig, resolve_tracking_uri
from src.utils.config import load_config
from src.utils.metrics import compute_metrics


def read_engine_file(path: Path) -> pd.DataFrame:
    """Read a header-less C-MAPSS style file with 24 or 26 columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    frame = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python")
    if frame.shape[1] == len(ALL_COLUMNS):
        frame.columns = ALL_COLUMNS
    elif frame.shape[1] == len(SETTING_COLUMNS) + len(SENSOR_COLUMNS):
        frame.columns = SETTING_COLUMNS + SENSOR_COLUMNS
    else:
        raise ValueError(f"{path.name} has {frame.shape[1]} columns; expected 26 or 24.")
    return frame


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", help="FD001..FD004 (default: from config)")
    parser.add_argument("--alias", help="registry alias (default: champion_<subset>)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--engine", type=int, help="official test engine id")
    source.add_argument("--all-test", action="store_true", help="all official test engines")
    source.add_argument("--input", type=Path, help="file with an engine's sensor history")
    parser.add_argument("--tracking-uri", help="override the MLflow tracking URI")
    parser.add_argument("--model-name", help="override the registered model name")
    parser.add_argument("--raw-dir", help="override the raw data folder")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = load_config()
    subset = (args.subset or config["data"]["subset"]).upper()
    if subset not in SUBSETS:
        print(f"Unknown subset {subset}; choose from {SUBSETS}.", file=sys.stderr)
        return 1
    tracking = TrackingConfig.from_config(config)
    if args.tracking_uri or args.model_name:
        tracking = TrackingConfig(
            resolve_tracking_uri(args.tracking_uri) if args.tracking_uri else tracking.tracking_uri,
            tracking.experiment_name, args.model_name or tracking.registered_model_name)
    raw_dir = args.raw_dir or config["data"]["raw_dir"]

    try:
        predictor = RULPredictor.from_registry(subset, tracking, alias=args.alias)
        info = predictor.info
        output: dict = {"model": {"name": info.name, "version": info.version, "alias": info.alias,
                                  "architecture": info.architecture, "subset": info.subset,
                                  "window_size": info.window_size}}
        if args.input:
            result = predictor.predict_engines(read_engine_file(args.input))
            output["predictions"] = result.round(2).to_dict("records")
        else:
            test = load_test(subset, raw_dir)
            actual = load_rul(subset, raw_dir)
            if args.engine is not None:
                if args.engine not in actual.index:
                    print(f"Engine {args.engine} not found; valid ids are 1..{len(actual)}.", file=sys.stderr)
                    return 1
                test = test[test[ID_COLUMN] == args.engine]
            result = predictor.predict_engines(test)
            result["actual_rul"] = actual.reindex(result[ID_COLUMN]).to_numpy()
            result["error"] = result["predicted_rul"] - result["actual_rul"]
            if args.all_test:
                output["metrics"] = {k: round(v, 4) for k, v in
                                     compute_metrics(result["actual_rul"], result["predicted_rul"]).items()}
                output["n_engines"] = len(result)
            output["predictions"] = result.round(2).to_dict("records")
    except (LookupError, ValueError, FileNotFoundError, DatasetFileError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(output, indent=2))
        return 0
    m = output["model"]
    print(f"\nModel : {m['name']} v{m['version']} (@{m['alias']}) - {m['architecture'].upper()} on "
          f"{m['subset']}, window {m['window_size']}")
    if "metrics" in output:
        print(f"Metrics over {output['n_engines']} official test engines: "
              f"RMSE {output['metrics']['rmse']:.2f} | MAE {output['metrics']['mae']:.2f} | "
              f"NASA score {output['metrics']['nasa_score']:.1f}")
    table = pd.DataFrame(output["predictions"])
    print("\n" + (table.head(10) if args.all_test else table).to_string(index=False))
    if args.all_test and len(table) > 10:
        print(f"... ({len(table) - 10} more engines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())