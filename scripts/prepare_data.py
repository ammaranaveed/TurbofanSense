"""Prepare windowed training, validation and test arrays for C-MAPSS subsets.

Run from the project root:
    python scripts/prepare_data.py                  # subset from config.yaml
    python scripts/prepare_data.py --subset all     # all four subsets
    python scripts/prepare_data.py --subset FD004 --window-size 40
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.loader import SUBSETS, DatasetFileError
from src.data.preprocessing import build_prepared_data, save_prepared
from src.utils.config import load_config

logger = logging.getLogger("prepare_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default=None, help="FD001..FD004 or 'all' (default: from config)")
    parser.add_argument("--window-size", type=int, default=None, help="override config window_size")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    config = load_config()
    data_cfg = config["data"]
    seed = int(config["project"]["seed"])
    window_size = args.window_size or int(data_cfg["window_size"])
    chosen = args.subset or data_cfg["subset"]
    subsets = list(SUBSETS) if chosen.lower() == "all" else [chosen.upper()]

    for subset in subsets:
        try:
            prepared = build_prepared_data(
                subset=subset,
                window_size=window_size,
                stride=int(data_cfg["stride"]),
                rul_cap=int(data_cfg["rul_cap"]),
                val_fraction=float(data_cfg["val_fraction"]),
                n_clusters=int(data_cfg["n_clusters"]),
                std_threshold=float(data_cfg["constant_std_threshold"]),
                seed=seed,
                raw_dir=data_cfg["raw_dir"],
            )
        except (DatasetFileError, ValueError) as error:
            logger.error("%s: %s", subset, error)
            return 1

        out_dir = save_prepared(prepared, ROOT / data_cfg["processed_dir"] / subset)
        meta = prepared.metadata
        print()
        print(f"===== {subset} =====")
        print(f"operating regimes      : {meta['n_regimes']}")
        print(f"retained sensors ({len(meta['feature_columns']):>2}) : {', '.join(meta['feature_columns'])}")
        print(f"dropped sensors  ({len(meta['dropped_columns']):>2}) : {', '.join(meta['dropped_columns']) or 'none'}")
        print(f"train / val engines    : {len(meta['train_engine_ids'])} / {len(meta['val_engine_ids'])}")
        for name, shape in meta["shapes"].items():
            print(f"{name:<22} : {tuple(shape)}")
        print(f"test engines padded    : {meta['n_test_engines_padded']}")
        print(f"y_train range          : {prepared.y_train.min():.0f} .. {prepared.y_train.max():.0f}")
        print(f"y_test (official) range: {prepared.y_test.min():.0f} .. {prepared.y_test.max():.0f}")
        print(f"saved to               : {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())