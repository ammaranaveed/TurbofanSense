"""Export trained models to a small, PyTorch-free bundle for the web API.

The bundle contains, per subset: the model weights (npz), the preprocessing
parameters (npz) and a few demo engines taken from NASA's official TEST files,
plus a manifest and the result tables shown in the dashboard.
"""
from __future__ import annotations

import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import CYCLE_COLUMN, ID_COLUMN, SENSOR_COLUMNS, SETTING_COLUMNS, SUBSETS, load_rul, load_test
from src.inference.predictor import RULPredictor
from src.models import count_parameters

logger = logging.getLogger(__name__)
INPUT_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS
ARCHITECTURE_NAMES = {"MLPRegressor": "mlp", "CNN1DRegressor": "cnn", "LSTMRegressor": "lstm"}


def export_model(subset: str, predictor: RULPredictor, out_dir: Path | str, metrics: dict | None = None,
                 registry: dict | None = None, label: str = "default") -> dict:
    """Save weights and preprocessing of one model; return its manifest entry."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, pre = predictor.model, predictor.preprocessor
    config = model.config()
    state = {k: v.detach().cpu().numpy().astype("float32") for k, v in model.state_dict().items()}
    np.savez_compressed(out / f"weights_{subset}.npz", **state)

    centers = pre.kmeans.cluster_centers_.astype("float64") if pre.condition_aware else np.zeros((0, 3))
    np.savez_compressed(
        out / f"preprocess_{subset}.npz",
        means=np.asarray(pre.means_, dtype="float64"), stds=np.asarray(pre.stds_, dtype="float64"),
        centers=centers, feature_idx=np.array([SENSOR_COLUMNS.index(c) for c in pre.feature_columns]),
    )
    return {
        "subset": subset, "architecture": ARCHITECTURE_NAMES[config["architecture"]], "label": label,
        "window_size": config["window_size"], "n_features": config["n_features"],
        "feature_columns": list(pre.feature_columns), "dropped_columns": list(pre.dropped_columns),
        "hidden_size": config["hidden_size"], "num_layers": config["num_layers"], "dropout": config["dropout"],
        "n_parameters": count_parameters(model), "condition_aware": bool(pre.condition_aware),
        "n_regimes": int(pre.n_regimes), "metrics": metrics or {}, "registry": registry or {},
    }


def select_demo_engines(actual: pd.Series, n: int) -> list[int]:
    """Pick ``n`` test engines spread evenly over the range of true RUL values."""
    ordered = actual.sort_values(kind="stable")
    positions = np.linspace(0, len(ordered) - 1, num=min(n, len(ordered))).round().astype(int)
    return sorted({int(ordered.index[i]) for i in positions})


def export_demo_engines(subset: str, test: pd.DataFrame, actual: pd.Series, out_dir: Path | str, n: int = 16) -> int:
    """Write the sensor histories of ``n`` official test engines (lossless, 4 decimals)."""
    engines = []
    for unit in select_demo_engines(actual, n):
        rows = test[test[ID_COLUMN] == unit].sort_values(CYCLE_COLUMN)
        engines.append({"unit_id": unit, "actual_rul": int(actual[unit]), "cycles": rows[CYCLE_COLUMN].tolist(),
                        "rows": rows[INPUT_COLUMNS].round(4).values.tolist()})
    payload = {"subset": subset, "columns": INPUT_COLUMNS, "engines": engines}
    with gzip.open(Path(out_dir) / f"engines_{subset}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    return len(engines)


def _clean(value):
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    return value


def export_results(results_dir: Path | str, out_dir: Path | str) -> dict:
    """Collect benchmark, tuning and dataset tables for the dashboard."""
    results_dir = Path(results_dir)
    results: dict = {}
    bench = results_dir / "benchmark_results.csv"
    if bench.is_file():
        columns = ["subset", "architecture", "n_parameters", "best_epoch", "epochs_run", "train_seconds",
                   "val_rmse", "val_mae", "test_rmse", "test_mae", "test_nasa_score", "test_capped_rmse"]
        table = pd.read_csv(bench)
        results["benchmark"] = [{k: _clean(r[k]) for k in columns if k in table.columns}
                                for _, r in table.iterrows()]
    results["tuning"] = []
    for path in sorted(results_dir.glob("tuning_summary_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        trials_path = results_dir / f"optuna_trials_{summary['subset']}_{summary['architecture']}.csv"
        trials = []
        if trials_path.is_file():
            frame = pd.read_csv(trials_path)
            params = [c for c in frame.columns if c.startswith("params_")]
            for _, row in frame.iterrows():
                trials.append({"number": int(row["number"]), "value": _clean(row["value"]), "state": row["state"],
                               "params": {c.replace("params_", ""): _clean(row[c]) for c in params}})
        results["tuning"].append({
            "subset": summary["subset"], "architecture": summary["architecture"], "n_trials": summary["n_trials"],
            "best_params": summary["best_params"], "best_validation_rmse": summary["best_validation_rmse"],
            "baseline": summary.get("baseline"),
            "tuned": {k: v for k, v in (summary.get("tuned") or {}).items() if k in ("val_rmse", "test_rmse", "test_mae", "test_nasa_score")},
            "verdict": summary.get("verdict"), "trials": trials})
    dataset = results_dir / "dataset_summary.csv"
    if dataset.is_file():
        table = pd.read_csv(dataset)
        keep = ["subset", "train_engines", "test_engines", "train_rows", "test_rows", "train_cycles_min",
                "train_cycles_mean", "train_cycles_max", "test_engines_shorter_than_30"]
        results["dataset"] = [{k: _clean(r[k]) for k in keep if k in table.columns} for _, r in table.iterrows()]
    return results


def write_manifest(out_dir: Path | str, entries: dict[str, dict], model_name: str) -> Path:
    path = Path(out_dir) / "manifest.json"
    manifest = {"version": "1.0", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model_name": model_name, "subsets": entries}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def build_bundle(tracking, raw_dir: Path | str, results_dir: Path | str, out_dir: Path | str,
                 subsets: tuple[str, ...] = SUBSETS, n_demo: int = 16) -> dict:
    """Export the registered champion model of every subset plus demo data."""
    from mlflow import MlflowClient

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = {}
    client = MlflowClient(tracking_uri=tracking.tracking_uri)
    for subset in subsets:
        predictor = RULPredictor.from_registry(subset, tracking)
        version = client.get_model_version(tracking.registered_model_name, predictor.info.version)
        tags = version.tags
        metrics = {k: float(tags[k]) for k in ("val_rmse", "test_rmse", "test_nasa_score") if k in tags}
        registry = {"name": tracking.registered_model_name, "version": predictor.info.version,
                    "alias": predictor.info.alias, "run_id": predictor.info.run_id}
        entries[subset] = export_model(subset, predictor, out, metrics, registry, tags.get("settings", "default"))
        count = export_demo_engines(subset, load_test(subset, raw_dir), load_rul(subset, raw_dir), out, n_demo)
        logger.info("%s: exported %s model and %d demo engines.", subset, entries[subset]["architecture"], count)
    write_manifest(out, entries, tracking.registered_model_name)
    results = export_results(results_dir, out)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return entries
