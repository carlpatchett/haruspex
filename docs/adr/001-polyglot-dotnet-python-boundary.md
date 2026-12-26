# ADR 001: Polyglot `.NET 10` Ingestion + `Python 3.12` ML Boundary

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Haruspex combines two fundamentally different workloads:
1. **High-throughput, typed external data ingestion** (CSV feeds, structured HTML/DOM parsers, pluggable site-specific providers that must remain isolated from public source control).
2. **Vectorized chronological feature engineering, gradient-boosted model training (`CatBoost`, `LightGBM`, `scikit-learn`), probability calibration, and HTTP inference.**

Implementing everything in Python sacrifices static compile-time contracts and clean plugin isolation at the ingestion boundary; implementing ML training in `.NET` (`ML.NET`) sacrifices the mature Python GBDT, DuckDB, and calibration ecosystem.

## Decision

Split the platform cleanly across a **schema-enforced JSON Draft-07 contract boundary** (`shared/schemas/event_schema.json`, also bundled inside `haruspex_shared.schemas` via `importlib.resources`):

- **`services/scraper` (`.NET 10 LTS`, `TreatWarningsAsErrors=true`):** Owns `ISportIngestor` / `IEventWriter` ports, reflection-based provider discovery (`IngestorRegistry`), and compile-time inclusion of gitignored local providers under `.scrapers/`.
- **`shared/python` + `services/{hydrator,trainer,predictor,api}` (`Python 3.12`):** Consume canonical `SportEvent` JSON, validate every payload against `event_schema.json` (routing malformed/invalid files to `data/quarantine/`), and execute feature hydration, training, backtesting, and read-only FastAPI serving.

## Consequences

- **Positive:** Either side can evolve independently as long as `event_schema.json` is respected; private local scrapers compile cleanly in `.scrapers/` without ever polluting public git history or Python dependencies.
- **Trade-off:** CI and Docker builds maintain two toolchains (`.NET 10` SDK + `Python 3.12`), mitigated by multi-stage Dockerfiles and parallel GitHub Actions jobs (`dotnet`, `python-and-e2e`, `docker-smoke`).
