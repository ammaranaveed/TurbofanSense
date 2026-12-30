"""Loading and validation helpers for the NASA C-MAPSS dataset."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.utils.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
FILE_KINDS = ("train", "test", "RUL")
ID_COLUMN = "unit_id"
CYCLE_COLUMN = "cycle"
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLUMNS = [ID_COLUMN, CYCLE_COLUMN, *SETTING_COLUMNS, *SENSOR_COLUMNS]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"


class DatasetFileError(FileNotFoundError):
    """Raised when dataset files are missing or have an unexpected format."""


def required_files() -> list[str]:
    """Return the names of the twelve files the project needs."""
    return [f"{kind}_{subset}.txt" for subset in SUBSETS for kind in FILE_KINDS]


def resolve_raw_dir(raw_dir: Path | str | None = None) -> Path:
    """Locate the directory containing all twelve required dataset files.

    Searches the specified raw data directory and its matching
    subdirectories to handle different ZIP extraction structures.

    Raises:
        DatasetFileError: If the raw directory does not exist or
            all twelve required files cannot be found.
    """
    base = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    if not base.is_dir():
        raise DatasetFileError(f"Raw data folder does not exist: {base}")

    candidates = [base] + sorted({p.parent for p in base.rglob("train_FD001.txt")})
    for folder in candidates:
        if all((folder / name).is_file() for name in required_files()):
            return folder

    missing = [name for name in required_files() if not (base / name).is_file()]
    raise DatasetFileError(
        f"Could not find all 12 dataset files under {base}.\n"
        f"Missing in that folder: {missing}\n"
        "Download CMAPSSData.zip from NASA and extract it into data/raw/."
    )


def subset_file(kind: str, subset: str, raw_dir: Path | str | None = None) -> Path:
    """Return the path of one dataset file, e.g. ('train', 'FD001')."""
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset '{subset}'. Choose from {SUBSETS}.")
    if kind not in FILE_KINDS:
        raise ValueError(f"Unknown file kind '{kind}'. Choose from {FILE_KINDS}.")
    return resolve_raw_dir(raw_dir) / f"{kind}_{subset}.txt"


def _read_engine_table(path: Path) -> pd.DataFrame:
    """Read and validate a NASA C-MAPSS train/test data file.

    Loads the whitespace-separated data, checks that it contains
    all 26 expected columns, assigns column names, and converts
    unit_id and cycle to integer types.
    """
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(ALL_COLUMNS):
        raise DatasetFileError(
            f"{path.name} has {frame.shape[1]} columns, expected {len(ALL_COLUMNS)}."
        )
    frame.columns = ALL_COLUMNS
    return frame.astype({ID_COLUMN: "int64", CYCLE_COLUMN: "int64"})


def load_train(subset: str, raw_dir: Path | str | None = None) -> pd.DataFrame:
    """Load the full run-to-failure training trajectories of a subset."""
    path = subset_file("train", subset, raw_dir)
    logger.info("Loading %s", path.name)
    return _read_engine_table(path)


def load_test(subset: str, raw_dir: Path | str | None = None) -> pd.DataFrame:
    """Load the (truncated) test trajectories of a subset."""
    path = subset_file("test", subset, raw_dir)
    logger.info("Loading %s", path.name)
    return _read_engine_table(path)


def load_rul(subset: str, raw_dir: Path | str | None = None) -> pd.Series:
    """Load the true Remaining Useful Life (RUL) values for test engines.

    Each value represents the remaining useful life corresponding
    to a test engine's last observed cycle.

    Returns:
        A pandas Series containing integer RUL values, indexed by
        unit_id starting from 1.
    """
    path = subset_file("RUL", subset, raw_dir)
    logger.info("Loading %s", path.name)
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != 1:
        raise DatasetFileError(f"{path.name} has {frame.shape[1]} columns, expected 1.")
    series = frame.iloc[:, 0].astype("int64")
    series.index = pd.RangeIndex(1, len(series) + 1, name=ID_COLUMN)
    series.name = "rul"
    return series
