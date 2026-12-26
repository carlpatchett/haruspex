# Haruspex Architecture & Roadmap

## Pipeline Overview

Haruspex is organized as a polyglot monorepo separating ingestion (`.NET 9`) from analytical feature engineering, training, and inference (`Python` + `DuckDB`):

1. **Ingestion (`services/scraper`, `.NET 9`):**
   - Defines canonical `Race` and `Runner` models aligned with `shared/schemas/race_schema.json`.
   - Uses a Ports & Adapters plugin boundary (`IRaceScraper` + `IRaceWriter`) with reflection-based discovery (`ScraperRegistry`).
   - Ships a built-in deterministic `SampleRaceScraper` (`--provider sample`) for offline/public verification.
2. **Feature Hydration (`services/hydrator`, Python + DuckDB):**
   - Processes races strictly chronologically to prevent temporal data leakage.
   - Computes 120+ runner/race features (layoffs, rolling form, jockey/trainer combos, head-to-head records, sectional pace metrics, market rank, gear changes).
   - Persists wide-table ML-ready records into local DuckDB V2 and optionally syncs incrementally to MotherDuck.
3. **Training (`services/trainer`, Python):**
   - Trains and compares CatBoost, LightGBM, Random Forest, Keras/TensorFlow, and a stacked meta-model.
   - Uses `GroupKFold` grouped by `race_id` so runners from the same race are never split across train and validation folds.
4. **Inference (`services/predictor`, Python):**
   - Loads serialized models and outputs hierarchical win-probability JSON matching `shared/schemas/prediction_schema.json`.

## Pluggable Local Scrapers (`.scrapers/`)

Site-specific scraping logic is intentionally excluded from version control:

- `.gitignore` ignores everything under `.scrapers/*` except `.scrapers/README.md` and `.scrapers/CustomScraper.cs.example`.
- `services/scraper/Haruspex.Scraper.csproj` conditionally includes `..\..\.scrapers\**\*.cs` when present.
- At startup, `ScraperRegistry` scans the compiled assembly for concrete `IRaceScraper` implementations and exposes them via `--provider <name>`.
- On a clean public clone, `.scrapers/` contains no `.cs` files, the solution compiles with zero warnings, and `--provider sample` runs out of the box.

## Data Contracts (`shared/schemas/`)

| Schema | Producer | Consumer |
| :--- | :--- | :--- |
| `race_schema.json` | `services/scraper` | `services/hydrator` |
| `hydrated_race_schema.json` | `services/hydrator` | `services/trainer` |
| `prediction_schema.json` | `services/predictor` | Downstream clients / CLI |

## Known Gaps & Next Iteration Roadmap

This initial consolidation establishes a clean, buildable polyglot monorepo baseline without altering existing ML behavior. Planned follow-up iterations:

1. **Align `Predictor` with DuckDB V2 120-feature schema:** `Hydrator` and `Trainer` use the DuckDB V2 wide-table schema (120+ `snake_case` features), whereas `Predictor` still reads legacy ~47-feature JSON.
2. **Automated Test Suite & GitHub Actions CI:** Add xUnit tests for `services/scraper` (`ScraperRegistry`, `SampleRaceScraper`, `JsonRaceWriter`), `pytest` tests for `shared/python` and `hydrator`/`trainer`/`predictor`, and a green `.NET` + `Python` CI workflow.
3. **End-to-End Offline Demo:** Wire a small synthetic dataset through `sample -> hydrate -> train -> predict` as a single repeatable smoke test.
