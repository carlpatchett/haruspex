"""Lightweight read-only FastAPI serving layer for Haruspex catalog & inference."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from haruspex_predictor.engine import run_prediction_pipeline
from haruspex_shared.catalog import get_catalog_summary
from haruspex_shared.features import SPORT_CONFIGS


def _resolve_sport_model(models_dir: str, sport: str, model_type: str) -> list[str]:
    root = Path(models_dir)
    preferred = root / f"{sport}_{model_type}.joblib"
    if preferred.exists():
        return [str(preferred)]
    fallback = sorted(root.glob(f"{sport}_*.joblib"))
    return [str(fallback[0])] if fallback else []


def create_app(
    duckdb_path: str | None = None,
    models_dir: str | None = None,
) -> FastAPI:
    """Create a stateless read-only FastAPI application backed by DuckDB & .joblib bundles."""
    db_path = duckdb_path or os.getenv("DUCKDB_PATH", "data/duckdb/haruspex.duckdb")
    m_dir = models_dir or os.getenv("MODELS_DIR", "data/models")

    api = FastAPI(
        title="Haruspex Platform API",
        version="1.1.0",
        description="Read-only multi-sport feature catalog, model registry, and calibrated probability serving API.",
    )

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "duckdb_path": db_path,
            "duckdb_exists": db_path.startswith("md:") or Path(db_path).exists(),
            "supported_sports": sorted(SPORT_CONFIGS.keys()),
        }

    @api.get("/catalog/status")
    def catalog_status(recent_limit: int = Query(default=12, ge=1, le=100)) -> dict[str, Any]:
        return get_catalog_summary(db_path, recent_limit=recent_limit)

    @api.get("/catalog/models")
    def catalog_models(sport: str | None = Query(default=None)) -> dict[str, Any]:
        summary = get_catalog_summary(db_path)
        models = summary["models"]
        if sport:
            sp_key = sport.strip().lower()
            models = [m for m in models if m["sport"] == sp_key]
        return {"sport": sport, "models": models}

    @api.get("/predictions/{sport}")
    def predict_sport(
        sport: str,
        model_type: str = Query(default="stacked"),
        status_filter: str = Query(default="scheduled", pattern="^(all|scheduled|completed)$"),
        min_edge: float = Query(default=0.0),
    ) -> dict[str, Any]:
        sp_key = sport.strip().lower()
        if sp_key not in SPORT_CONFIGS:
            raise HTTPException(status_code=404, detail=f"Unsupported sport '{sport}'")
        if not db_path.startswith("md:") and not Path(db_path).exists():
            raise HTTPException(status_code=503, detail=f"DuckDB feature store not found at '{db_path}'")
        model_paths = _resolve_sport_model(m_dir, sp_key, model_type)
        if not model_paths:
            raise HTTPException(status_code=404, detail=f"No trained model bundle found for sport '{sp_key}' in '{m_dir}'")
        return run_prediction_pipeline(
            model_paths=model_paths,
            duckdb_path=db_path,
            output_path=None,
            status_filter=status_filter,
            min_edge_pct=min_edge,
            record_lineage=False,  # Strictly read-only for concurrent HTTP serving
        )

    return api


app = create_app()


def main() -> None:
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("haruspex_api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
