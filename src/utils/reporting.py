"""Benchmark result storage, comparison tables and charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# (number of operating conditions, number of fault modes) from the dataset description
SUBSET_INFO = {"FD001": (1, 1), "FD002": (6, 1), "FD003": (1, 2), "FD004": (6, 2)}
ARCHITECTURE_ORDER = ["mlp", "cnn", "lstm"]
COLORS = {"mlp": "#8d8d8d", "cnn": "#2f6db5", "lstm": "#d9622b"}


def load_results(path: Path | str) -> pd.DataFrame:
    """Read the benchmark results table (empty table if the file is missing)."""
    path = Path(path)
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def append_result(path: Path | str, row: dict) -> pd.DataFrame:
    """Add one result row; a newer run of the same subset+model replaces the old one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = load_results(path)
    if not table.empty:
        same = (table["subset"] == row["subset"]) & (table["architecture"] == row["architecture"])
        table = table[~same]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table = table.sort_values(["subset", "architecture"]).reset_index(drop=True)
    table.to_csv(path, index=False)
    return table


def best_by_validation(results: pd.DataFrame) -> pd.DataFrame:
    """For every subset pick the model with the lowest VALIDATION RMSE."""
    if results.empty:
        raise ValueError("No benchmark results available.")
    index = results.groupby("subset")["val_rmse"].idxmin()
    return results.loc[index].sort_values("subset").reset_index(drop=True)


def _pivot(results: pd.DataFrame, column: str) -> pd.DataFrame:
    table = results.pivot(index="subset", columns="architecture", values=column)
    columns = [a for a in ARCHITECTURE_ORDER if a in table.columns]
    return table[columns]


def _markdown_table(table: pd.DataFrame, digits: int = 2) -> str:
    """Render a DataFrame as a Markdown table (no extra packages needed)."""
    header = [table.index.name or ""] + [str(c) for c in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for index, row in table.iterrows():
        cells = [str(index)] + [
            "" if pd.isna(v) else (f"{v:,.{digits}f}" if isinstance(v, (int, float, np.number)) else str(v))
            for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def group_means(results: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean test RMSE per model, grouped by operating conditions or fault modes.

Each available subset contributes equally to the group mean.
This is not an engine-count-weighted average across subsets.
"""
    frame = results.copy()
    frame["operating_conditions"] = frame["subset"].map(lambda s: SUBSET_INFO[s][0])
    frame["fault_modes"] = frame["subset"].map(lambda s: SUBSET_INFO[s][1])
    table = frame.pivot_table(index=by, columns="architecture", values="test_rmse", aggfunc="mean")
    return table[[a for a in ARCHITECTURE_ORDER if a in table.columns]]


def build_summary_markdown(results: pd.DataFrame) -> str:
    """Write the comparison report from the measured results only."""
    best = best_by_validation(results)
    best_table = best.set_index("subset")[["architecture", "val_rmse", "test_rmse", "test_mae", "test_nasa_score"]]
    best_table.index.name = "subset"
    lines = [
        "# TurbofanSense benchmark summary", "",
        "All numbers are measured results from `scripts/benchmark.py`. Every model uses the same "
        "preprocessing, window size and default hyperparameters from `configs/config.yaml` "
        "(no tuning yet). Validation uses held-out training engines; the test columns use the "
        "official NASA test labels and are for final reporting only.", "",
        "## Test RMSE (cycles, lower is better)", "", _markdown_table(_pivot(results, "test_rmse")), "",
        "## Test MAE (cycles)", "", _markdown_table(_pivot(results, "test_mae")), "",
        "## Test NASA score (lower is better; sum over test engines, so it grows with engine count)", "",
        _markdown_table(_pivot(results, "test_nasa_score"), digits=1), "",
        "## Validation RMSE (used to choose the best model)", "", _markdown_table(_pivot(results, "val_rmse")), "",
        "## Best model per subset (chosen by validation RMSE)", "", _markdown_table(best_table), "",
    ]
    for by, title in (("operating_conditions", "Operating conditions"), ("fault_modes", "Fault modes")):
        table = group_means(results, by)
        if len(table) > 1:
            lines += [f"## Mean test RMSE by number of {title.lower()}", "", _markdown_table(table), ""]
    lines += ["## Training cost", "",
              _markdown_table(results.pivot(index="subset", columns="architecture", values="train_seconds")
                              [[a for a in ARCHITECTURE_ORDER if a in set(results['architecture'])]], digits=1),
              "(seconds on CPU)", ""]
    return "\n".join(lines)


def plot_benchmark(results: pd.DataFrame, column: str, path: Path | str, title: str,
                   ylabel: str, log_scale: bool = False) -> Path:
    """Grouped bar chart: subsets on the x axis, one bar per model."""
    table = _pivot(results, column)
    subsets = list(table.index)
    width = 0.8 / len(table.columns)
    fig, axis = plt.subplots(figsize=(9, 5))
    for i, architecture in enumerate(table.columns):
        positions = np.arange(len(subsets)) + (i - (len(table.columns) - 1) / 2) * width
        bars = axis.bar(positions, table[architecture].values, width, label=architecture.upper(),
                        color=COLORS.get(architecture))
        for bar, value in zip(bars, table[architecture].values):
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:,.0f}" if log_scale
                      else f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    axis.set_xticks(np.arange(len(subsets)))
    axis.set_xticklabels(subsets)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    if log_scale:
        axis.set_yscale("log")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def write_summary_files(results: pd.DataFrame, results_dir: Path | str, figures_dir: Path | str) -> dict[str, Path]:
    """Create the markdown report and the comparison charts."""
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = results_dir / "benchmark_summary.md"
    summary.write_text(build_summary_markdown(results), encoding="utf-8")
    return {
        "summary": summary,
        "rmse_chart": plot_benchmark(results, "test_rmse", figures_dir / "benchmark_test_rmse.png",
                                     "Test RMSE by subset and model", "RMSE (cycles)"),
        "nasa_chart": plot_benchmark(results, "test_nasa_score", figures_dir / "benchmark_nasa_score.png",
                                     "NASA score by subset and model (log scale)", "NASA score", log_scale=True),
    }
