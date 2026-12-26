# Haruspex Architecture & Multi-Sport Extension Guide

## System Overview

Haruspex separates high-throughput event ingestion (`.NET 10 LTS`) from analytical feature hydration, cross-validated ML training, and calibrated probability inference (`Python 3.12` + `DuckDB`):

1. **Ingestion (`services/scraper`, `.NET 10 LTS`):**
   - Canonical `SportEvent` and `Participant` models aligned with `shared/schemas/event_schema.json`.
   - Ports & Adapters plugin boundary (`ISportIngestor` + `IEventWriter`) with reflection-based discovery (`IngestorRegistry`).
   - Built-in safe providers:
     - `football-csv`: parses standard `football-data.co.uk` CSVs (settled + scheduled upcoming rows, `match_3way`).
     - `tennis-csv`: parses ATP-style match CSVs across `Hard` / `Clay` / `Grass` (`match_2way`).
     - `sample-racing`: deterministic multi-week horse racing generator (`participant_win`, `--option include_upcoming=true`).
   - Gitignored `.scrapers/` folder automatically compiled when present locally.
2. **Chronological Anti-Leakage Hydration (`haruspex_shared.hydration` + `haruspex_hydrator`):**
   - Sorts events strictly by `(date, start_time, event_id)` and processes date-by-date.
   - **Structural Anti-Leakage Guard (`strip_outcome_for_hydration`):** wipes `winning_outcome` and every participant's `won`, `outcome_rank`, `outcome_status`, `score`, and `post_event_stats` *before* calling `plugin.extract_features(...)`.
   - Updates historical lookback state *after* feature extraction and *only* for `status == "completed"` events.
   - Validates raw payloads against `shared/schemas/event_schema.json` (routing malformed/invalid JSON to `data/quarantine/` and recording `rejected_events` in lineage) and validates hydrated envelopes against `hydrated_event_schema.json`.
   - Persists per-sport wide tables (`hydrated_horse_racing`, `hydrated_football`), serialized lookback snapshots (`hydration_state_snapshots`), an exactly-once ledger (`processed_events`) for idempotent `--incremental` runs, and execution telemetry (`pipeline_runs`) into local DuckDB with idempotent upserts and optional two-stage MotherDuck sync (`md:...`).
3. **Training & Walk-Forward Backtesting (`haruspex_trainer`):**
   - Supports both **`field_binary`** (`1` row per entrant, normalized across `event_id`) and **`multiclass`** (`1` row per match, native `K`-way probabilities).
   - Default **`ChronologicalEventSplit`** enforces `max(train_date) < min(val_date)` across expanding chronological windows (with `GroupKFold` available via `--cv-strategy group_kfold`).
   - Fits `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` and numeric medians strictly inside each CV fold, plus post-hoc OOF temperature calibration (`T`) and bookmaker-baseline scoring (`market_log_loss`, `market_brier_score`, `ECE`).
   - Supports `--odds-mode fundamental` (excludes `"market"` features for non-circular edge discovery) and `--odds-mode blended`.
   - Includes `haruspex-backtest` (`python -m haruspex_trainer.backtest_cli`) generating `backtest_schema.json` + Markdown calibration & flat/0.25x-Kelly staking scorecards.
4. **Fast DuckDB-Backed Inference (`haruspex_predictor`) & Read-Only Serving API (`haruspex_api`):**
   - Loads one or more self-contained `.joblib` `ModelBundle`s (`haruspex-predict` / `python -m haruspex_predictor.cli`).
   - Supports `O(upcoming_events)` inference directly from DuckDB (`--duckdb-path`) or incremental snapshot hydration (`--duckdb-path` + `--input-dir` with only new upcoming fixtures).
   - Normalizes probabilities to `100.00%` per event, removes bookmaker overround proportionally, computes `edge_pct` and `expected_value`, validates output against `shared/schemas/prediction_schema.json`, and logs batch runs to `pipeline_runs`.
   - `services/api` (`haruspex-api`) exposes `/health`, `/catalog/status`, `/catalog/models`, and `/predictions/{sport}` over read-only DuckDB connections (`read_only=True`, `record_lineage=False`), inspectable from the CLI via `haruspex-status` (`make status`).

## Adding a New Sport (Rugby, Tennis, Cricket, etc.)

Because `HydrationEngine`, `DuckDBStore`, `Trainer`, and `Predictor` are completely sport-agnostic, adding a new sport requires only three small pieces:

1. **Ingestion Provider (`services/scraper/Providers/<Sport>Ingestor.cs` or `.scrapers/`):**
   - Implement `ISportIngestor` with `Sport => "tennis"` (or `"rugby"`, `"cricket"`).
   - Set `OutcomeMode = "match_2way"` (`PossibleOutcomes = ["home", "away"]`) for Tennis / T20 Cricket, or `"match_3way"` (`["home", "draw", "away"]`) for Rugby Union / Test Cricket.
   - Put pre-match context (`surface`, `round`, `format`, `venue_altitude`) in `Metadata` / `PreEventAttributes`, and match telemetry (`aces`, `tries`, `run_rate`) strictly in `PostEventStats`.
2. **Sport Config (`shared/python/haruspex_shared/features.py`):**
   - Add an entry to `SPORT_CONFIGS` defining `table_name`, `task_type` (`"multiclass"` or `"field_binary"`), `outcome_classes`, `categorical_features`, and `feature_groups`.
3. **Hydration Plugin (`shared/python/haruspex_shared/hydration/<sport>.py`):**
   - Subclass `SportHydrationPlugin` implementing `create_state`, `extract_features`, `attach_targets`, and `update_state` (for example, surface-adjusted Elo for Tennis, or rolling tries/penalties + Elo for Rugby) and register it in `_create_default_plugin`.

The existing `haruspex-hydrate`, `haruspex-train`, `haruspex-backtest`, `haruspex-predict`, `haruspex-api`, and `prediction_schema.json` work automatically with zero changes.

## Architecture Decision Records

- [ADR 001: Polyglot `.NET 10` Ingestion + `Python 3.12` ML Boundary](adr/001-polyglot-dotnet-python-boundary.md)
- [ADR 002: Embedded DuckDB Feature Store, Single-Writer Batch DAG & Read-Only Serving](adr/002-duckdb-single-writer-readonly-serving.md)
- [ADR 003: Structural Anti-Leakage & Causal Walk-Forward Calibration](adr/003-structural-anti-leakage-and-causal-calibration.md)
