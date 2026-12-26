# Haruspex Hydrator

Chronological anti-leakage feature hydration service that transforms raw `SportEvent` JSON into per-sport DuckDB / MotherDuck feature tables (`hydrated_horse_racing`, `hydrated_football`).

```bash
python services/hydrator/hydrator_cli.py \
  --sport all \
  --input-dir data/raw \
  --output-dir data/hydrated \
  --duckdb-path data/duckdb/haruspex.duckdb
```
