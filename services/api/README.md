# Haruspex Platform API (`services/api`)

Lightweight, stateless, read-only FastAPI serving layer backed by DuckDB (`read_only=True`) and `.joblib` `ModelBundle` artifacts. Designed for concurrent HTTP reads and `:ro` Docker volume mounts without DuckDB write-lock contention.

## Endpoints

- `GET /health` — liveness, DuckDB presence, and supported sports.
- `GET /catalog/status` — feature table row counts, lookback snapshot watermarks, registered models, and recent `pipeline_runs` lineage.
- `GET /catalog/models?sport=football` — registered model bundles and CV/calibration metrics.
- `GET /predictions/{sport}?status_filter=scheduled&model_type=stacked` — calibrated, 100%-normalized predictions with market-edge ranking (`record_lineage=False` for lock-free read-only execution).

## Running Locally or via Docker Compose

```bash
# Local (after running make demo-football)
make serve

# Docker Compose (--profile api mounts ./data/duckdb and ./data/models read-only)
docker compose --profile api up api
```
