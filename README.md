# Haruspex

[![CI](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml/badge.svg)](https://github.com/carlpatchett/haruspex/actions/workflows/ci.yml)

Polyglot (`.NET 10 LTS` + `Python 3.12`) **multi-sport data engineering & predictive ML platform** for calibrated event outcome probabilities, walk-forward backtesting, and market-odds value detection.

Supports all three canonical outcome topologies defined in `event_schema.json`: **multi-entrant field sports** (`horse_racing` `participant_win`, 100+ chronological features), **3-way head-to-head match sports** (`football` `match_3way` with dynamic Elo, rolling form, attack/defense, H2H, and market overround removal), and **2-way head-to-head match sports** (`tennis` `match_2way` with overall + surface-specific `Hard` / `Clay` / `Grass` Elo and serve telemetry) — extensible to Rugby and Cricket.

## Architecture

```mermaid
flowchart LR
    P["Built-in Providers (football-csv, tennis-csv, sample-racing)<br/>+ Local Gitignored Plugins (.scrapers/)"] --> S["services/scraper (.NET 10 LTS)"]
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
- **Read-Only FastAPI Serving & Single-Command Compose DAG:** `services/api` (`haruspex-api`) serves `/health`, `/catalog/status`, `/catalog/models`, and `/predictions/{sport}` over `read_only=True` DuckDB connections (`record_lineage=False`) for lock-free concurrent reads. `docker-compose.yml` orchestrates `scraper -> hydrator -> trainer -> predictor -> backtester` sequentially via `service_completed_successfully` (avoiding DuckDB cross-process write-lock contention), plus an opt-in `--profile api` serving container—verified end-to-end by a live `docker compose up --build` smoke test in GitHub Actions.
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
# Football (380-match Premier League season: 370 settled + 10 scheduled Matchweek 38 fixtures)
make demo-football
make backtest-football

# Tennis (240-match ATP season across Hard/Clay/Grass: 232 settled + 8 scheduled ATP Finals fixtures)
make demo-tennis
make backtest-tennis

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
# Run scraper -> hydrator -> trainer -> predictor -> backtester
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
| `hydrated_football` | 380 | 370 | 10 | 2024-08-17 .. 2025-05-25 |
| `hydrated_horse_racing` | 720 | 84 | 6 | 2025-10-01 .. 2025-10-15 |
| `hydrated_tennis` | 240 | 232 | 8 | 2025-01-15 .. 2025-11-12 |

| Model ID | CV | Temp `T` | LogLoss | Market LL | ECE | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `football:random_forest:blended` | `walk_forward` | 3.15 | 1.0840 | 1.0512 | 0.0250 | 40.6% |
| `football:catboost:blended` | `walk_forward` | 3.95 | 1.0902 | 1.0512 | 0.0199 | 37.9% |
| `tennis:random_forest:blended` | `walk_forward` | 1.12 | 0.6316 | 0.6088 | 0.0278 | 63.6% |
| `tennis:catboost:blended` | `walk_forward` | 2.25 | 0.6475 | 0.6088 | 0.0397 | 65.2% |
| `horse_racing:random_forest:blended` | `walk_forward` | 1.05 | 0.2999 | 0.3368 | 0.0331 | 36.4% |
| `horse_racing:catboost:blended` | `walk_forward` | 1.43 | 0.3004 | 0.3368 | 0.0418 | 33.3% |

### Walk-Forward Backtest Scorecard (`data/reports/football_backtest.md`)

> Model: `random_forest` | Odds Mode: `fundamental` | Windows: `4` | Out-of-Sample Events: `293`
> Log Loss: `1.12267` (Market Baseline: `1.05124`) | Brier: `0.67815` (Market: `0.63358`) | ECE: `0.05370` | Top-1 Accuracy: `35.15%`
> Flat Staking (`edge >= 2.0%`, `EV > 0`, max 1 bet/event): `289` bets, `95` wins (`32.87%`), `+44.61u` (`+15.44%` ROI, max drawdown `15.75u`)
> Fractional Kelly (`0.25x`, 5% bet / 20% daily cap): `100.00u -> 151.66u` (`+51.66%` ROI, max drawdown `43.11%`)

### Calibrated Prediction Envelope (`data/predictions/football_predictions.json`)

```json
{
  "event_id": "football:2025-05-25:arsenal:arsenal_vs_man_city",
  "sport": "football",
  "date": "2025-05-25",
  "status": "scheduled",
  "top_selection": "home",
  "top_probability_pct": 36.79,
  "outcomes": [
    {
      "selection": "home",
      "label": "Arsenal",
      "probability_pct": 36.79,
      "market_odds_decimal": 2.29,
      "fair_market_prob_pct": 41.58,
      "edge_pct": -4.79,
      "expected_value": -0.1575
    },
    {
      "selection": "draw",
      "label": "Draw",
      "probability_pct": 28.39,
      "market_odds_decimal": 3.3,
      "fair_market_prob_pct": 28.85,
      "edge_pct": -0.46,
      "expected_value": -0.0631
    },
    {
      "selection": "away",
      "label": "Man City",
      "probability_pct": 34.82,
      "market_odds_decimal": 3.22,
      "fair_market_prob_pct": 29.57,
      "edge_pct": 5.25,
      "expected_value": 0.1212
    }
  ]
}
```

## Documentation

- [Architecture, DuckDB Lineage, Walk-Forward Calibration & Adding New Sports](docs/architecture.md)
- Architecture Decision Records: [ADR 001 (Polyglot `.NET 10` / `Python`)](docs/adr/001-polyglot-dotnet-python-boundary.md) · [ADR 002 (DuckDB Single-Writer & Read-Only Serving)](docs/adr/002-duckdb-single-writer-readonly-serving.md) · [ADR 003 (Anti-Leakage & Causal Calibration)](docs/adr/003-structural-anti-leakage-and-causal-calibration.md)
- [Custom Local Ingestion Plugins](.scrapers/README.md)
- Service guides: [`services/scraper`](services/scraper/README.md), [`services/hydrator`](services/hydrator/README.md), [`services/trainer`](services/trainer/README.md), [`services/predictor`](services/predictor/README.md), [`services/api`](services/api/README.md), [`shared`](shared/README.md)

## License

MIT — see [LICENSE](LICENSE).
