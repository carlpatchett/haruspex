# Haruspex Shared Contracts & Library (`shared/`)

- [`schemas/`](schemas/): Canonical JSON Draft-07 contracts (`event_schema.json`, `hydrated_event_schema.json`, `prediction_schema.json`).
- [`samples/`](samples/): Tracked `football_matches.csv` (`football-data.co.uk` format, 200 settled + 6 scheduled fixtures) for offline demos and CI.
- [`python/`](python/): Installable `haruspex-shared` Python package containing parsing utilities, schema validation, sport feature registries, and the chronological anti-leakage `HydrationEngine`.
