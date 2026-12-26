# Haruspex

Polyglot (`.NET 10 LTS` + `Python 3.12`) **multi-sport predictive ML platform** for calibrated event outcome probabilities and market-odds value detection.

Supports both **multi-entrant field sports** (e.g. `horse_racing`, 100+ chronological features) and **head-to-head match sports** (e.g. `football` 3-way `Home / Draw / Away` with dynamic Elo, rolling form, attack/defense, H2H, and market overround removal — extensible to Rugby, Tennis, and Cricket).

## Architecture

```mermaid
flowchart LR
    P["Built-in Providers (football-csv, sample-racing)<br/>+ Local Gitignored Plugins (.scrapers/)"] --> S["services/scraper (.NET 10 LTS)"]
    S -->|"event_schema.json<br/>(pre_event vs post_event)"| Raw["data/raw (JSON)"]
    Raw --> H["services/hydrator (Python 3.12)<br/>Anti-Leakage Chronological Engine"]
    H -->|"Per-sport wide tables"| DB["DuckDB / MotherDuck"]
    DB --> T["services/trainer (Python)<br/>Event-Grouped GroupKFold + True OOF Stacking"]
    T -->|"Self-contained .joblib bundles"| M["CatBoost / LightGBM / RF / Stacked"]
    M --> Pr["services/predictor (Python)<br/>100%-Normalized Probs + Value Edge"]
    Pr -->|"prediction_schema.json"| Out["data/predictions (JSON)"]
```

## Key Engineering Highlights

- **Structural Anti-Leakage:** Canonical `event_schema.json` separates `pre_event_attributes` / `metadata` from `post_event_stats` / outcomes. The chronological `HydrationEngine` strips all outcome and `post_event_stats` fields from the current event before invoking any sport plugin's `extract_features(...)`, only updating historical lookback state *after* feature extraction and never from `"scheduled"` unplayed events.
- **Event-Grouped Cross-Validation & True OOF Stacking:** `GroupKFold` groups strictly by `event_id` (preventing same-event splits), fits `OrdinalEncoder(handle_unknown='use_encoded_value')` and numeric medians inside each fold, and trains fresh fold-level base models for out-of-fold meta-learner stacking.
- **Pluggable `.NET 10` Ingestion Boundary:** Built-in offline/open providers (`football-csv`, `sample-racing`) run out of the box with zero warnings (`TreatWarningsAsErrors=true`), while site-specific scrapers stay cleanly gitignored under `.scrapers/`.
- **Calibrated Multi-Sport Inference:** Normalizes probabilities to `100.00%` per event (`1-of-N` for racing; `Home / Draw / Away` for football), removes bookmaker overround, and ranks positive-edge (`model_prob - fair_market_prob`) and expected-value (`EV`) selections.

## Repository Layout

```text
haruspex/
├── Haruspex.sln                 # .NET 10 LTS solution (Scraper + xUnit tests)
├── Makefile                     # build, test, demo-football, demo-racing, clean
├── docker-compose.yml           # Multi-sport Docker Compose pipeline
├── .github/workflows/ci.yml     # .NET 10 + Python 3.12 CI workflow
├── shared/
│   ├── schemas/                 # event_schema.json, hydrated_event_schema.json, prediction_schema.json
│   ├── samples/                 # Bundled football-data.co.uk-format sample CSV (200 settled + 6 scheduled)
│   └── python/                  # Installable `haruspex_shared` package + anti-leakage hydration plugins
├── services/
│   ├── scraper/                 # .NET 10 pluggable ingestion host (ISportIngestor)
│   ├── hydrator/                # Chronological hydration CLI + DuckDB / MotherDuck store
│   ├── trainer/                 # Multi-sport GroupKFold training & true OOF stacking CLI
│   └── predictor/               # Multi-model calibrated probability & value-edge CLI
├── tests/
│   ├── Haruspex.Scraper.Tests/  # .NET 10 xUnit test suite
│   └── python/                  # pytest unit, anti-leakage, training & E2E tests
├── .scrapers/                   # Gitignored drop-in folder for local ISportIngestor plugins
└── docs/
    └── architecture.md          # Data contracts, anti-leakage design & adding new sports
```

## Quick Start

### 1. Run Tests (`.NET 10` + `Python 3.12`)

```bash
# .NET 10 xUnit tests
dotnet test Haruspex.sln

# Python 3.12 virtual environment & pytest suite
python3 -m venv .venv
source .venv/bin/activate
pip install -e shared/python pytest
(cd services/hydrator && pip install -r requirements.txt)
(cd services/trainer && pip install -r requirements.txt)
(cd services/predictor && pip install -r requirements.txt)
pytest tests/python -v
```

### 2. End-to-End Multi-Sport Demos (Offline, Zero API Keys)

```bash
# Football (3-way Home / Draw / Away from bundled football-data.co.uk CSV)
make demo-football

# Horse Racing (N-entrant field win probabilities from deterministic generator)
make demo-racing
```

### 3. Bring Your Own Historical Football CSV

Download any league season CSV from `football-data.co.uk` and run:

```bash
dotnet run --project services/scraper -- \
  --provider football-csv \
  --input /path/to/E0.csv \
  --output data/raw
```

To plug in your own local scraper without committing site-specific code, see [`.scrapers/README.md`](.scrapers/README.md).

## Documentation

- [Architecture, Anti-Leakage Design & Extending to Rugby/Tennis/Cricket](docs/architecture.md)
- [Custom Local Ingestion Plugins](.scrapers/README.md)
- Service guides: [`services/scraper`](services/scraper/README.md), [`services/hydrator`](services/hydrator/README.md), [`services/trainer`](services/trainer/README.md), [`services/predictor`](services/predictor/README.md), [`shared`](shared/README.md)

## License

MIT — see [LICENSE](LICENSE).
