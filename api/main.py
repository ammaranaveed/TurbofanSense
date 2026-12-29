"""TurbofanSense web API (FastAPI).

Run locally from the ``api`` folder:   uvicorn main:app --reload
Interactive documentation:             http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # lets "import engine" work from anywhere

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from engine import INPUT_COLUMNS, MAX_ROWS, SUBSETS, Bundle, BundleError, health_status, validate_rows

DEFAULT_BUNDLE = Path(__file__).resolve().parent / "bundle"


class PredictRequest(BaseModel):
    """Sensor history of ONE engine, one object per cycle."""

    subset: str = Field(description="FD001, FD002, FD003 or FD004: which trained model to use")
    readings: list[dict[str, float]] = Field(
        min_length=1, max_length=MAX_ROWS,
        description="One object per cycle with setting_1..3 and sensor_1..21 (and an optional 'cycle').")
    include_trajectory: bool = Field(default=True, description="Also return the predicted RUL at every cycle")


def create_app(bundle_dir: Path | str | None = None) -> FastAPI:
    directory = Path(bundle_dir or os.getenv("TURBOFANSENSE_BUNDLE", DEFAULT_BUNDLE))
    try:
        bundle: Bundle | None = Bundle.load(directory)
        load_error = None
    except (BundleError, OSError, KeyError, ValueError) as error:
        bundle, load_error = None, str(error)

    app = FastAPI(
        title="TurbofanSense API", version="1.0.0",
        description="Remaining Useful Life prediction for simulated turbofan engines (NASA C-MAPSS). "
                    "Models are trained with PyTorch, tracked with MLflow and served here with NumPy.")
    origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "OPTIONS"],
                       allow_headers=["*"])

    def need_bundle() -> Bundle:
        if bundle is None:
            raise HTTPException(503, f"Model bundle is not available: {load_error}")
        return bundle

    def need_subset(subset: str) -> str:
        subset = subset.upper()
        if subset not in SUBSETS or subset not in need_bundle().predictors:
            raise HTTPException(404, f"Unknown subset '{subset}'. Choose from {list(SUBSETS)}.")
        return subset

    @app.get("/", tags=["info"])
    def root():
        return {"name": "TurbofanSense API", "docs": "/docs", "health": "/api/health"}

    @app.get("/api/health", tags=["info"])
    def health():
        if bundle is None:
            return {"status": "degraded", "detail": load_error}
        return {"status": "ok", "subsets": sorted(bundle.predictors), "generated_at": bundle.manifest.get("generated_at")}

    @app.get("/api/overview", tags=["info"])
    def overview():
        """Everything the dashboard needs once: models, dataset facts, benchmark, tuning."""
        b = need_bundle()
        return {"manifest": b.manifest, "results": b.results, "input_columns": INPUT_COLUMNS,
                "status_bands": [{"min": 80, "key": "healthy"}, {"min": 40, "key": "watch"},
                                 {"min": 15, "key": "warning"}, {"min": 0, "key": "critical"}]}

    @app.get("/api/fleet/{subset}", tags=["engines"])
    def fleet(subset: str):
        """Demo engines of a subset with their predicted RUL (taken from NASA's official test files)."""
        subset = need_subset(subset)
        b = need_bundle()
        data = b.demo_engines(subset)
        engines = [b.engine_summary(subset, e) for e in data["engines"]]
        return {"subset": subset, "engines": engines, "model": b.manifest["subsets"][subset]}

    @app.get("/api/engines/{subset}/{unit_id}", tags=["engines"])
    def engine_detail(subset: str, unit_id: int):
        """Full sensor history and the predicted RUL trajectory of one demo engine."""
        subset = need_subset(subset)
        b = need_bundle()
        for engine in b.demo_engines(subset)["engines"]:
            if engine["unit_id"] == unit_id:
                return {"subset": subset, "model": b.manifest["subsets"][subset], **b.engine_detail(subset, engine)}
        raise HTTPException(404, f"Engine {unit_id} is not one of the demo engines of {subset}.")

    @app.post("/api/predict", tags=["predict"])
    def predict(request: PredictRequest):
        """Predict the RUL of your own engine from its sensor history."""
        subset = need_subset(request.subset)
        b = need_bundle()
        rows, missing = [], set()
        for number, reading in enumerate(request.readings, start=1):
            lost = [c for c in INPUT_COLUMNS if c not in reading]
            if lost:
                missing.update(lost)
                continue
            rows.append([reading[c] for c in INPUT_COLUMNS])
        if missing:
            raise HTTPException(422, f"Some readings are missing columns: {sorted(missing)[:6]}")
        try:
            array = validate_rows(rows)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        predictor = b.predictor(subset)
        trajectory = predictor.trajectory(array)
        predicted = float(trajectory[-1])
        response = {
            "subset": subset, "model": b.manifest["subsets"][subset], "predicted_rul": round(predicted, 2),
            "cycles_observed": len(array), "padded": len(array) < predictor.window_size,
            "window_size": predictor.window_size, "status": health_status(predicted),
        }
        if request.include_trajectory:
            response["trajectory"] = [round(float(v), 2) for v in trajectory]
        return response

    return app


app = create_app()
