# ADR 002: Embedded DuckDB Feature Store, Single-Writer Batch DAG & Read-Only Serving

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Analytical feature tables (`hydrated_horse_racing` with 100+ columns, `hydrated_football`, `hydrated_tennis`) are written in chronological batch runs and read in bulk by training/backtesting jobs, while inference and API endpoints need low-latency reads of upcoming fixtures and catalog metadata without standing up PostgreSQL, Kafka, or Spark clusters for local/CI workflows.

## Decision

1. **Embedded DuckDB (+ optional two-stage MotherDuck sync `md:...`)** as the unified feature store and platform catalog (`hydrated_<sport>`, `hydration_state_snapshots`, `processed_events`, `model_registry`, `pipeline_runs`).
2. **Incremental `O(upcoming)` hydration & inference:** Serialized lookback state snapshots + an exactly-once `processed_events` ledger allow `haruspex-hydrate --incremental` and `haruspex-predict` to score new fixtures without re-scanning full historical raw JSON archives.
3. **Strict single-writer batch ordering & read-only API serving:** Because DuckDB enforces a single-writer OS file lock across processes, `docker-compose.yml` chains write-capable batch stages sequentially (`scraper -> hydrator -> trainer -> predictor -> backtester`), while `services/api` (`haruspex-api`) mounts `./data/duckdb:ro` and opens DuckDB strictly with `read_only=True` (`record_lineage=False`) for lock-free concurrent HTTP reads.

## Consequences

- **Positive:** Zero external infrastructure required for offline demos and CI; sub-second analytical scans; full lineage and model registry in one portable `.duckdb` file.
- **Trade-off:** Not suited for high-concurrency multi-writer transactional workloads—if Haruspex ever requires simultaneous multi-writer ingestion, writes should route through a single serialized writer queue or MotherDuck/PostgreSQL.
