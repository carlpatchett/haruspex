# Haruspex Predictor

Multi-sport calibrated inference service that loads self-contained `.joblib` `ModelBundle`s, reads pre-hydrated features directly from DuckDB (`O(upcoming_events)`) or resumes incrementally from `hydration_state_snapshots` for brand-new raw fixtures, normalizes probabilities to `100.00%` per event, ranks market-odds value edges, and records `predict` lineage in DuckDB `pipeline_runs`.

```bash
haruspex-predict \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --model-path data/models/football_stacked.joblib \
  --output-path data/predictions/football_predictions.json \
  --status-filter scheduled
```
