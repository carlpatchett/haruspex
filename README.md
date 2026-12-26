# Haruspex

[![CI](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml/badge.svg)](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml)

Polyglot (`.NET 10 LTS` + `Python 3.12`) **multi-sport data engineering & predictive ML platform** for calibrated event outcome probabilities, walk-forward backtesting, and market-odds value detection.

Supports both **multi-entrant field sports** (`horse_racing`, 100+ chronological features) and **head-to-head match sports** (`football` 3-way `Home / Draw / Away` with dynamic Elo, rolling form, attack/defense, H2H, and market overround removal — extensible to Rugby, Tennis, and Cricket).

## Architecture

```mermaid
flowchart LR
    P["Built-in Providers (football-csv, sample-racing)<br/>+ Local Gitignored Plugins (.scrapers/)"] --> S["services/scraper (.NET 10 LTS)"]
    S -->|"event_schema.json<br/>(pre_event vs post_event)"| Raw["data/raw (JSON)"]
    Raw --> H["haruspex-hydrator (Python 3.12)<br/>Anti-Leakage + Incremental Resume"]
    H -.->|"Schema-invalid payloads"| Q["data/quarantine (Dead-Letter)"]
    H -->|"hydrated_<sport> + state snapshots<br/>+ processed_events + pipeline_runs"| DB["DuckDB / MotherDuck"]
    DB --> T["haruspex-trainer (Python)<br/>Walk-Forward CV + Temp Calibration + OOF Stacking"]
    T -->|"Self-contained .joblib bundles<br/>+ model_registry metadata"| M["CatBoost / LightGBM / RF / Stacked"]
    DB -->|"O(upcoming) feature reads<br/>or state snapshot resume"| Pr["haruspex-predictor (Python)<br/>100%-Normalized Probs + Value Edge"]
    M --> Pr
    DB --> Bt["haruspex-backtest<br/>Calibration Bins + Flat / 0.25x Kelly"]
    DB -->|"read_only=True"| Api["haruspex-api (FastAPI)<br/>/catalog/* & /predictions/{sport}"]
    M --> Api
    Pr -->|"prediction_schema.json"| Out["data/predictions (JSON)"]
    Bt -->|"backtest_schema.json + .md"| Rep["data/reports (JSON / Markdown)"]
```

## Platform & ML Engineering Highlights

- **Structural Anti-Leakage & Data-Contract Quarantine:** [event_schema.json](shared/schemas/event_schema.json) separates `pre_event_attributes` / `metadata` from `post_event_stats` / outcomes. `haruspex_hydrator` enforces schema validation at ingestion, routes malformed payloads to `data/quarantine/` (recording `rejected_events` in lineage), and wipes outcomes + `post_event_stats` before calling any sport plugin's `extract_features(...)`—updating lookback state only *after* extraction and never from `"scheduled"` fixtures.
- **Idempotent Incremental Hydration & DuckDB Catalog:** `haruspex_hydrator --incremental` resumes from persisted `hydration_state_snapshots` and an exactly-once `processed_events` ledger so re-runs never double-count history while newly settled fixtures seamlessly transition from `scheduled` to `completed`. Every stage (`hydrate`, `train`, `backtest`, `predict`) logs into DuckDB's `model_registry` and `pipeline_runs` catalog, inspectable via `make status` (`haruspex-status`).
- **Chronological Walk-Forward CV, Calibration & Backtesting:** `ChronologicalEventSplit` enforces `max(train_date) < min(val_date)` across expanding windows, fits fold-internal `OrdinalEncoder` + OOF temperature calibration (`T`), supports `--odds-mode fundamental` (non-circular pure-fundamental training) vs. `blended`, benchmarks against bookmaker implied probabilities (`market_log_loss`, `market_brier_score`, `ECE`), and runs flat-stake + fractional-Kelly out-of-sample backtests.
- **Read-Only FastAPI Serving & Single-Command Compose DAG:** `services/api` (`haruspex-api`) serves `/health`, `/catalog/status`, `/catalog/models`, and `/predictions/{sport}` over `read_only=True` DuckDB connections (`record_lineage=False`) for lock-free concurrent reads. `docker-compose.yml` orchestrates `scraper -> hydrator -> trainer -> predictor + backtester` via `service_completed_successfully`, plus an opt-in `--profile api` serving container.
- **Clean Polyglot Workspace & Strict CI Gates:** `.NET 10 LTS` (`TreatWarningsAsErrors=true`, xUnit) + 5 installable Python workspace packages (`haruspex-shared`, `haruspex-hydrator`, `haruspex-trainer`, `haruspex-predictor`, `haruspex-api`) with zero `sys.path` hacks, enforced by `ruff`, `mypy`, `pytest`, `docker compose config --quiet`, and end-to-end demos in GitHub Actions.

## Quick Start

### 1. Install & Run Full Quality Gate (`.NET 10` + `Python 3.12`)

```bash
# .NET 10 build & xUnit tests
dotnet test Haruspex.sln

# Python 3.12 workspace install, lint, type-check & pytest
python3 -m venv .venv
source .venv/bin/activate
pip install -e shared/python -e services/hydrator -e services/trainer -e services/predictor -e services/api pytest httpx ruff mypy types-PyYAML

make lint
make test-python
```

### 2. End-to-End Multi-Sport Demos, Backtests, Catalog & API (Offline)

```bash
# Football (380-match full season + 10 scheduled fixtures -> DuckDB -> Walk-Forward Train -> Predict -> Backtest)
make demo-football
make backtest-football

# Horse Racing (N-entrant field win probabilities -> DuckDB -> Walk-Forward Train -> Predict -> Backtest)
make demo-racing
make backtest-racing

# Inspect DuckDB feature tables, snapshot watermarks, model registry & pipeline lineage
make status

# Serve read-only FastAPI endpoints on http://127.0.0.1:8000
make serve
```

Or run the entire containerized DAG with Docker Compose:

```bash
# Run scraper -> hydrator -> trainer -> predictor + backtester
docker compose up --build

# Start the read-only FastAPI serving container on port 8000
docker compose --profile api up api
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

## Sample Output

### DuckDB Platform Catalog (`make status`)

| Table | Rows | Completed Events | Scheduled Events | Date Range |
| :--- | ---: | ---: | ---: | :--- |
| `hydrated_football` | 390 | 380 | 10 | 2024-08-17 .. 2025-05-10 |
| `hydrated_horse_racing` | 720 | 84 | 6 | 2025-10-01 .. 2025-10-15 |

| Model ID | CV | Temp `T` | LogLoss | Market LL | ECE | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `football:catboost:blended` | `walk_forward` | 1.41 | 0.9811 | 0.9457 | 0.0422 | 56.7% |
| `football:random_forest:blended` | `walk_forward` | 1.41 | 0.9849 | 0.9457 | 0.0339 | 56.3% |
| `football:stacked:blended` | `walk_forward` | 1.14 | 0.9927 | 0.9457 | 0.0397 | 55.0% |
| `horse_racing:random_forest:blended` | `walk_forward` | 0.91 | 0.3130 | 0.3443 | 0.0218 | 37.9% |
| `horse_racing:catboost:blended` | `walk_forward` | 1.23 | 0.3200 | 0.3443 | 0.0243 | 37.9% |

### Walk-Forward Backtest Scorecard (`data/reports/football_backtest.md`)

> Model: `random_forest` | Odds Mode: `fundamental` | Windows: `4` | Out-of-Sample Events: `300`
> Log Loss: `0.99154` (Market Baseline: `0.94575`) | Brier: `0.59137` (Market: `0.55688`) | ECE: `0.03170` | Top-1 Accuracy: `54.33%`
> Flat Staking (`edge >= 2.0%`, `EV > 0`): `437` bets, `93` wins (`21.28%`), `+34.43u` (`+7.88%` ROI, max drawdown `35.85u`)

### Calibrated Prediction Envelope (`data/predictions/football_predictions.json`)

```json
{
  "event_id": "football:2025-05-10:arsenal:arsenal_vs_southampton",
  "sport": "football",
  "date": "2025-05-10",
  "status": "scheduled",
  "top_selection": "home",
  "top_probability_pct": 63.1,
  "outcomes": [
    {
      "selection": "home",
      "label": "Arsenal",
      "probability_pct": 63.1,
      "market_odds_decimal": 1.16,
      "fair_market_prob_pct": 82.04,
      "edge_pct": -18.94,
      "expected_value": -0.268
    },
    {
      "selection": "draw",
      "label": "Draw",
      "probability_pct": 22.12,
      "market_odds_decimal": 6.71,
      "fair_market_prob_pct": 14.18,
      "edge_pct": 7.94,
      "expected_value": 0.4843
    },
    {
      "selection": "away",
      "label": "Southampton",
      "probability_pct": 14.78,
      "market_odds_decimal": 25.18,
      "fair_market_prob_pct": 3.78,
      "edge_pct": 11.0,
      "expected_value": 2.7216
    }
  ]
}
```

## Documentation

- [Architecture, DuckDB Lineage, Walk-Forward Calibration & Adding New Sports](docs/architecture.md)
- [Custom Local Ingestion Plugins](.scrapers/README.md)
- Service guides: [`services/scraper`](services/scraper/README.md), [`services/hydrator`](services/hydrator/README.md), [`services/trainer`](services/trainer/README.md), [`services/predictor`](services/predictor/README.md), [`services/api`](services/api/README.md), [`shared`](shared/README.md)

## License

MIT — see [LICENSE](LICENSE).
