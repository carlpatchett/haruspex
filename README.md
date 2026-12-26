# Haruspex

[![CI](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml/badge.svg)](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml)

Polyglot (`.NET 10 LTS` + `Python 3.12`) **multi-sport data engineering & predictive ML platform** for calibrated event outcome probabilities, walk-forward backtesting, and market-odds value detection.

Supports both **multi-entrant field sports** (`horse_racing`, 100+ chronological features) and **head-to-head match sports** (`football` 3-way `Home / Draw / Away` with dynamic Elo, rolling form, attack/defense, H2H, and market overround removal — extensible to Rugby, Tennis, and Cricket).

## Architecture

```mermaid
flowchart LR
    P["Built-in Providers (football-csv, sample-racing)<br/>+ Local Gitignored Plugins (.scrapers/)"] --> S["services/scraper (.NET 10 LTS)"]
    S -->|"event_schema.json<br/>(pre_event vs post_event)"| Raw["data/raw (JSON)"]
    Raw --> H["haruspex-hydrator (Python 3.12)<br/>Anti-Leakage Chronological Engine"]
    H -->|"hydrated_<sport> + state snapshots<br/>+ pipeline_runs lineage"| DB["DuckDB / MotherDuck"]
    DB --> T["haruspex-trainer (Python)<br/>Walk-Forward CV + Temp Calibration + OOF Stacking"]
    T -->|"Self-contained .joblib bundles"| M["CatBoost / LightGBM / RF / Stacked"]
    DB -->|"O(upcoming) feature reads<br/>or state snapshot resume"| Pr["haruspex-predictor (Python)<br/>100%-Normalized Probs + Value Edge"]
    M --> Pr
    DB --> Bt["haruspex-backtest<br/>Calibration Bins + Flat / 0.25x Kelly"]
    Pr -->|"prediction_schema.json"| Out["data/predictions (JSON)"]
    Bt -->|"backtest_schema.json + .md"| Rep["data/reports (JSON / Markdown)"]
```

## Platform & ML Engineering Highlights

- **Structural Anti-Leakage:** [event_schema.json](shared/schemas/event_schema.json) separates `pre_event_attributes` / `metadata` from `post_event_stats` / outcomes. `HydrationEngine` wipes outcomes and `post_event_stats` before calling any sport plugin's `extract_features(...)`, only updating historical lookback state *after* feature extraction and never from `"scheduled"` fixtures.
- **DuckDB Feature Store, State Snapshots & Lineage:** `haruspex_hydrator` persists per-sport wide tables (`hydrated_horse_racing`, `hydrated_football`), serialized incremental lookback snapshots (`hydration_state_snapshots`), and run telemetry (`pipeline_runs`). `haruspex_predictor` reads pre-hydrated rows directly from DuckDB or hydrates brand-new fixtures in `O(upcoming_events)` using the persisted state snapshot—no `O(N_history)` raw JSON re-scans.
- **Chronological Walk-Forward CV, Calibration & Backtesting:** `ChronologicalEventSplit` enforces `max(train_date) < min(val_date)` across expanding windows, fits fold-internal `OrdinalEncoder` + OOF temperature calibration (`T`), supports `--odds-mode fundamental` (non-circular pure-fundamental training) vs. `blended`, compares against the bookmaker implied-probability baseline (`market_log_loss`, `market_brier_score`, `ECE`), and runs flat-stake + fractional-Kelly out-of-sample backtests.
- **Clean Polyglot Workspace & Strict CI Gates:** `.NET 10 LTS` (`TreatWarningsAsErrors=true`, xUnit) + 4 installable Python workspace packages (`haruspex-shared`, `haruspex-hydrator`, `haruspex-trainer`, `haruspex-predictor`) with zero `sys.path` hacks, enforced by `ruff`, `mypy`, `pytest`, and end-to-end demos in GitHub Actions.

## Quick Start

### 1. Install & Run Full Quality Gate (`.NET 10` + `Python 3.12`)

```bash
# .NET 10 build & xUnit tests
dotnet test Haruspex.sln

# Python 3.12 workspace install, lint, type-check & pytest
python3 -m venv .venv
source .venv/bin/activate
pip install -e shared/python -e services/hydrator -e services/trainer -e services/predictor pytest ruff mypy types-PyYAML

make lint
make test-python
```

### 2. End-to-End Multi-Sport Demos & Walk-Forward Backtests (Offline)

```bash
# Football (380-match full season + 10 scheduled fixtures -> DuckDB -> Walk-Forward Train -> Predict -> Backtest)
make demo-football
make backtest-football

# Horse Racing (N-entrant field win probabilities -> DuckDB -> Walk-Forward Train -> Predict -> Backtest)
make demo-racing
make backtest-racing
```

### 3. Bring Your Own Historical Football CSV

Download any league season CSV from `football-data.co.uk` and ingest it directly:

```bash
dotnet run --project services/scraper -- \
  --provider football-csv \
  --input /path/to/E0.csv \
  --output data/raw
```

To plug in a private local scraper without committing site-specific code, see [`.scrapers/README.md`](.scrapers/README.md).

## Documentation

- [Architecture, DuckDB Lineage, Walk-Forward Calibration & Adding New Sports](docs/architecture.md)
- [Custom Local Ingestion Plugins](.scrapers/README.md)
- Service guides: [`services/scraper`](services/scraper/README.md), [`services/hydrator`](services/hydrator/README.md), [`services/trainer`](services/trainer/README.md), [`services/predictor`](services/predictor/README.md), [`shared`](shared/README.md)

## License

MIT — see [LICENSE](LICENSE).
