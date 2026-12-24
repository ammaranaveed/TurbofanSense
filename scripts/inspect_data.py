"""Inspect the C-MAPSS dataset and write a report.

Run from the project root:
    python scripts/inspect_data.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import (
    CYCLE_COLUMN,
    ID_COLUMN,
    SENSOR_COLUMNS,
    SUBSETS,
    DatasetFileError,
    load_rul,
    load_test,
    load_train,
    resolve_raw_dir,
    subset_file,
)
from src.utils.config import load_config

logger = logging.getLogger("inspect_data")


def check_structure(frame: pd.DataFrame) -> tuple[bool, bool]:
    """Check engine ids run 1..N and each engine's cycles run 1..max."""
    ids = np.sort(frame[ID_COLUMN].unique())
    ids_ok = bool(np.array_equal(ids, np.arange(1, len(ids) + 1)))
    stats = frame.groupby(ID_COLUMN)[CYCLE_COLUMN].agg(["min", "max", "count"])
    cycles_ok = bool(((stats["min"] == 1) & (stats["count"] == stats["max"])).all())
    return ids_ok, cycles_ok


def analyse_subset(subset: str, raw_dir: Path, std_threshold: float, window_size: int):
    """Load one subset and compute every inspection statistic from real data."""
    train = load_train(subset, raw_dir)
    test = load_test(subset, raw_dir)
    rul = load_rul(subset, raw_dir)

    train_len = train.groupby(ID_COLUMN)[CYCLE_COLUMN].max()
    test_len = test.groupby(ID_COLUMN)[CYCLE_COLUMN].max()
    train_ids_ok, train_cycles_ok = check_structure(train)
    test_ids_ok, test_cycles_ok = check_structure(test)

    sensor_std = train[SENSOR_COLUMNS].std()
    constant = sensor_std[sensor_std < std_threshold].index.tolist()

    row = {
        "subset": subset,
        "columns": train.shape[1],
        "all_columns_numeric": bool(
            all(pd.api.types.is_numeric_dtype(t) for t in train.dtypes)
        ),
        "train_file_kb": round(subset_file("train", subset, raw_dir).stat().st_size / 1024, 1),
        "train_rows": len(train),
        "train_engines": int(train[ID_COLUMN].nunique()),
        "test_rows": len(test),
        "test_engines": int(test[ID_COLUMN].nunique()),
        "rul_labels": len(rul),
        "rul_matches_test_engines": len(rul) == int(test[ID_COLUMN].nunique()),
        "missing_values": int(train.isna().sum().sum() + test.isna().sum().sum()),
        "duplicate_rows": int(train.duplicated().sum() + test.duplicated().sum()),
        "train_ids_ok": train_ids_ok,
        "train_cycles_ok": train_cycles_ok,
        "test_ids_ok": test_ids_ok,
        "test_cycles_ok": test_cycles_ok,
        "train_cycles_min": int(train_len.min()),
        "train_cycles_mean": round(float(train_len.mean()), 1),
        "train_cycles_max": int(train_len.max()),
        "test_cycles_min": int(test_len.min()),
        "test_cycles_mean": round(float(test_len.mean()), 1),
        "test_cycles_max": int(test_len.max()),
        f"test_engines_shorter_than_{window_size}": int((test_len < window_size).sum()),
        "test_rul_min": int(rul.min()),
        "test_rul_max": int(rul.max()),
        "n_constant_sensors": len(constant),
        "constant_sensors": ", ".join(constant) if constant else "none",
    }
    return row, train_len, test_len


def plot_length_histograms(lengths: dict, title: str, path: Path, window: int | None = None):
    """Draw one histogram per subset of cycles-per-engine."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, subset in zip(axes.ravel(), SUBSETS):
        ax.hist(lengths[subset], bins=25, color="#2f6db5", edgecolor="white")
        if window is not None:
            ax.axvline(window, color="red", linestyle="--", label=f"window = {window}")
            ax.legend()
        ax.set_title(subset)
        ax.set_xlabel("cycles per engine")
        ax.set_ylabel("number of engines")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sensor_trajectories(train: pd.DataFrame, std_threshold: float, path: Path):
    """Plot varying sensors against cycle for a few engines (FD001)."""
    std = train[SENSOR_COLUMNS].std()
    varying = std[std >= std_threshold].index.tolist()[:12]
    if not varying:
        logger.warning("No varying sensors found, skipping trajectory plot.")
        return
    units = train[ID_COLUMN].unique()[:5]
    cols = 4
    rows = int(np.ceil(len(varying) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3 * rows), squeeze=False)
    for ax, sensor in zip(axes.ravel(), varying):
        for unit in units:
            sub = train[train[ID_COLUMN] == unit]
            ax.plot(sub[CYCLE_COLUMN], sub[sensor], linewidth=0.8, label=f"engine {unit}")
        ax.set_title(sensor)
        ax.set_xlabel("cycle")
    for ax in axes.ravel()[len(varying):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("FD001: sensor readings over the life of 5 engines")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(summary: pd.DataFrame, path: Path, window_size: int, threshold: float):
    """Save the inspection table as a Markdown report."""
    table = summary.set_index("subset").T.to_string()
    lines = [
        "# Dataset Inspection Report",
        "",
        "Generated by `scripts/inspect_data.py` from the real files in `data/raw`.",
        "",
        f"- Window size used for the short-test-engine check: {window_size}",
        f"- Constant-sensor threshold (std below): {threshold}",
        "",
        "```",
        table,
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    config = load_config()
    data_cfg = config["data"]
    window_size = int(data_cfg["window_size"])
    threshold = float(data_cfg["constant_std_threshold"])

    try:
        raw_dir = resolve_raw_dir(data_cfg["raw_dir"])
    except DatasetFileError as error:
        logger.error("%s", error)
        return 1
    logger.info("All 12 dataset files found in: %s", raw_dir)

    figures_dir = ROOT / "reports" / "figures"
    results_dir = ROOT / "reports" / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows, train_lengths, test_lengths = [], {}, {}
    for subset in SUBSETS:
        row, train_len, test_len = analyse_subset(subset, raw_dir, threshold, window_size)
        rows.append(row)
        train_lengths[subset] = train_len
        test_lengths[subset] = test_len

    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "dataset_summary.csv", index=False)
    write_report(summary, results_dir / "dataset_inspection.md", window_size, threshold)

    plot_length_histograms(
        train_lengths, "Training engine lifetimes (cycles until failure)",
        figures_dir / "train_lifetimes.png",
    )
    plot_length_histograms(
        test_lengths, "Test engine lengths (cycles observed before cut-off)",
        figures_dir / "test_lengths.png", window=window_size,
    )
    plot_sensor_trajectories(
        load_train("FD001", raw_dir), threshold, figures_dir / "fd001_sensor_trajectories.png"
    )

    print()
    print(summary.set_index("subset").T.to_string())
    print()
    logger.info("Report saved to %s", results_dir / "dataset_inspection.md")
    logger.info("Figures saved to %s", figures_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())