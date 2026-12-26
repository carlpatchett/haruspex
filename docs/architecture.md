# Haruspex Architecture & Multi-Sport Extension Guide

## System Overview

Haruspex separates high-throughput event ingestion (`.NET 10 LTS`) from analytical feature hydration, cross-validated ML training, and calibrated probability inference (`Python 3.12` + `DuckDB`):

1. **Ingestion (`services/scraper`, `.NET 10 LTS`):**
   - Canonical `SportEvent` and `Participant` models aligned with `shared/schemas/event_schema.json`.
   - Ports & Adapters plugin boundary (`ISportIngestor` + `IEventWriter`) with reflection-based discovery (`IngestorRegistry`).
   - Built-in safe providers:
     - `football-csv`: parses standard `football-data.co.uk` CSVs (settled + scheduled upcoming rows).
     - `sample-racing`: deterministic multi-week horse racing generator (`--option include_upcoming=true`).
   - Gitignored `.scrapers/` folder automatically compiled when present locally.
2. **Chronological Anti-Leakage Hydration (`haruspex_shared.hydration` + `services/hydrator`):**
   - Sorts events strictly by `(date, start_time, event_id)` and processes date-by-date.
   - **Structural Anti-Leakage Guard (`strip_outcome_for_hydration`):** wipes `winning_outcome` and every participant's `won`, `outcome_rank`, `outcome_status`, `score`, and `post_event_stats` *before* calling `plugin.extract_features(...)`.
   - Updates historical lookback state *after* feature extraction and *only* for `status == "completed"` events.
   - Persists per-sport wide tables (`hydrated_horse_racing`, `hydrated_football`) into local DuckDB with idempotent upserts and optional two-stage MotherDuck sync (`md:...`).
3. **Training (`services/trainer`):**
   - Supports both **`field_binary`** (`1` row per entrant, normalized across `event_id`) and **`multiclass`** (`1` row per match, native `K`-way probabilities).
   - `GroupKFold` groups strictly by `event_id`.
   - Fits `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` and numeric medians strictly inside each CV fold.
   - True out-of-fold stacking (`--model-type stacked`) trains fresh fold clones of CatBoost, LightGBM, and Random Forest to generate genuine OOF meta-features before fitting the `LogisticRegression` meta-learner.
   - Saves self-contained `.joblib` `ModelBundle` artifacts (zero cross-service pickle dependencies).
4. **Inference (`services/predictor`):**
   - Loads one or more `.joblib` `ModelBundle`s and shares the exact `HydrationEngine` from `haruspex_shared` so train/serve feature definitions cannot skew.
   - Normalizes probabilities to `100.00%` per event, removes bookmaker overround proportionally, computes `edge_pct` and `expected_value`, and validates output against `shared/schemas/prediction_schema.json`.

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

The existing `hydrator_cli.py`, `trainer_cli.py`, `predictor_cli.py`, and `prediction_schema.json` work automatically with zero changes.
