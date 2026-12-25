"""Pick the best model by VALIDATION RMSE and register it in the MLflow Model Registry."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from src.tracking.mlflow_logger import TrackingConfig, setup_mlflow
from src.utils.config import PROJECT_ROOT
from src.utils.reporting import load_results

logger = logging.getLogger(__name__)
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


@dataclass(frozen=True)
class Candidate:
    """One trained model that could become the registered model."""

    subset: str
    architecture: str
    label: str  # "default" (benchmark settings) or "tuned" (Optuna)
    run_id: str
    val_rmse: float
    test_rmse: float
    test_mae: float
    test_nasa_score: float
    window_size: int


def alias_for(subset: str) -> str:
    """Registry alias of the champion model of a subset, e.g. 'champion_fd001'."""
    return f"champion_{subset.lower()}"


def collect_candidates(subset: str, results_dir: Path | str = DEFAULT_RESULTS_DIR) -> list[Candidate]:
    """Gather benchmark models and tuned models of one subset (from saved reports)."""
    results_dir = Path(results_dir)
    candidates: list[Candidate] = []

    table = load_results(results_dir / "benchmark_results.csv")
    if not table.empty:
        for _, row in table[table["subset"] == subset].iterrows():
            run_id = row.get("mlflow_run_id")
            if not isinstance(run_id, str) or not run_id:
                continue  # that benchmark run was not logged to MLflow
            candidates.append(Candidate(
                subset, row["architecture"], "default", run_id, float(row["val_rmse"]),
                float(row["test_rmse"]), float(row["test_mae"]), float(row["test_nasa_score"]),
                int(row["window_size"]),
            ))

    for path in sorted(results_dir.glob(f"tuning_summary_{subset}_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        tuned = summary.get("tuned")
        if tuned and tuned.get("mlflow_run_id"):
            candidates.append(Candidate(
                subset, summary["architecture"], "tuned", tuned["mlflow_run_id"], float(tuned["val_rmse"]),
                float(tuned["test_rmse"]), float(tuned["test_mae"]), float(tuned["test_nasa_score"]),
                int(tuned["settings"]["window_size"]),
            ))
    if not candidates:
        raise ValueError(
            f"No MLflow-logged models found for {subset} in {results_dir}. "
            "Run scripts/benchmark.py (with MLflow) first."
        )
    return candidates


def choose_best(candidates: list[Candidate]) -> Candidate:
    """The model with the lowest validation RMSE. The test set plays no role here."""
    if not candidates:
        raise ValueError("No candidates to choose from.")
    return min(candidates, key=lambda c: c.val_rmse)


def register_candidate(candidate: Candidate, tracking: TrackingConfig, aliases: list[str]) -> ModelVersion:
    """Register ``candidate`` (or reuse its version if it was registered before)."""
    setup_mlflow(tracking)
    logging.getLogger("mlflow.tracking._model_registry.fluent").setLevel(logging.ERROR)  # harmless notice
    client = MlflowClient()
    name = tracking.registered_model_name
    existing = [v for v in client.search_model_versions(f"name='{name}'") if v.run_id == candidate.run_id]
    if existing:
        version = existing[0]
        logger.info("Run %s is already registered as version %s.", candidate.run_id, version.version)
    else:
        version = mlflow.register_model(f"runs:/{candidate.run_id}/model", name)
        logger.info("Registered %s as version %s.", name, version.version)

    client.update_model_version(
        name, version.version,
        description=(f"{candidate.architecture.upper()} ({candidate.label} settings) for {candidate.subset}, "
                     f"window {candidate.window_size}. Chosen by lowest validation RMSE "
                     f"({candidate.val_rmse:.2f}). Test RMSE {candidate.test_rmse:.2f} is reported only."),
    )
    tags = {"subset": candidate.subset, "architecture": candidate.architecture, "settings": candidate.label,
            "window_size": str(candidate.window_size), "val_rmse": f"{candidate.val_rmse:.4f}",
            "test_rmse": f"{candidate.test_rmse:.4f}", "test_nasa_score": f"{candidate.test_nasa_score:.1f}"}
    for key, value in tags.items():
        client.set_model_version_tag(name, version.version, key, value)
    for alias in aliases:
        client.set_registered_model_alias(name, alias, version.version)
    return client.get_model_version(name, version.version)


def selection_report(candidates: list[Candidate], best: Candidate, version: ModelVersion) -> str:
    """Markdown table of all candidates, so the choice can be explained."""
    rows = sorted(candidates, key=lambda c: c.val_rmse)
    lines = [f"# Model selection for {best.subset}", "",
             "The registered model is the candidate with the lowest **validation RMSE**. Test metrics are "
             "shown for reporting only. Note: candidates with different window sizes are validated on "
             "slightly different sets of windows.", "",
             "| | model | settings | window | validation RMSE | test RMSE | test MAE | test NASA score |",
             "|---|---|---|---|---|---|---|---|"]
    for c in rows:
        mark = "**chosen**" if c == best else ""
        lines.append(f"| {mark} | {c.architecture} | {c.label} | {c.window_size} | {c.val_rmse:.2f} | "
                     f"{c.test_rmse:.2f} | {c.test_mae:.2f} | {c.test_nasa_score:,.1f} |")
    lines += ["", f"Registered as `{version.name}` version {version.version}, alias "
                  f"`{alias_for(best.subset)}`.", ""]
    return "\n".join(lines)


def register_best(
    subset: str,
    tracking: TrackingConfig,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    extra_aliases: tuple[str, ...] = (),
) -> tuple[Candidate, ModelVersion, list[Candidate]]:
    """Select the best candidate of a subset and register it with its aliases."""
    candidates = collect_candidates(subset, results_dir)
    best = choose_best(candidates)
    version = register_candidate(best, tracking, [alias_for(subset), *extra_aliases])
    report = Path(results_dir) / f"model_selection_{subset}.md"
    report.write_text(selection_report(candidates, best, version), encoding="utf-8")
    return best, version, candidates