# Haruspex Hydrator

Chronological anti-leakage feature hydration service that validates raw `SportEvent` JSON against `event_schema.json`, routes malformed or schema-invalid payloads to a dead-letter quarantine (`data/quarantine/`), and persists per-sport DuckDB / MotherDuck feature tables (`hydrated_horse_racing`, `hydrated_football`), lookback state snapshots (`hydration_state_snapshots`), and exactly-once ledgers (`processed_events`).

```bash
haruspex-hydrate \
  --sport all \
  --input-dir data/raw \
  --output-dir data/hydrated \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --quarantine-dir data/quarantine

# Incremental exactly-once resume from DuckDB snapshot & processed_events ledger
haruspex-hydrate \
  --sport football \
  --input-dir data/raw \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --incremental
```
