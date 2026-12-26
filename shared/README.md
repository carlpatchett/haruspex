# Haruspex Shared Contracts & Library (`shared/`)

- [`schemas/`](schemas/): Canonical JSON Draft-07 contracts (`event_schema.json`, `hydrated_event_schema.json`, `prediction_schema.json`, `backtest_schema.json`).
- [`samples/`](samples/): Tracked `football_matches.csv` (`football-data.co.uk` format, 370 completed + 10 scheduled fixtures across a 38-matchweek double round-robin season, 380 total) and `tennis_matches.csv` (ATP-style `Hard`/`Clay`/`Grass`, 232 completed + 8 scheduled, 240 total) for offline demos and CI.
- [`python/`](python/): Installable `haruspex-shared` Python package containing parsing utilities, JSON Schema validators, sport feature registries, the chronological anti-leakage `HydrationEngine`, and the DuckDB platform catalog (`haruspex_shared.catalog` / `haruspex-status`).
