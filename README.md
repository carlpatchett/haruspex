# Haruspex

Polyglot (`.NET 9` + `Python`) data engineering and machine learning pipeline for UK horse racing analytics: pluggable race ingestion, chronological anti-leakage feature hydration (**120+ features**) into **DuckDB / MotherDuck**, multi-model `GroupKFold` training (**CatBoost, LightGBM, Random Forest, Keras, Stacked Ensemble**), and win-probability inference.

## Architecture

```mermaid
flowchart LR
    P["Local Plugins (.scrapers/) / Built-in Sample"] --> S["services/scraper (.NET 9)"]
    S -->|"race_schema.json"| Raw["data/raw (JSON)"]
    Raw --> H["services/hydrator (Python)"]
    H -->|"120+ chronological features"| DB["DuckDB V2 / MotherDuck"]
    DB --> T["services/trainer (Python)"]
    T -->|"GroupKFold CV"| M["Models (CatBoost / LightGBM / RF / Keras / Stacked)"]
    M --> Pr["services/predictor (Python)"]
    Pr -->|"prediction_schema.json"| Out["data/predictions (JSON)"]
```

## Repository Layout

```text
haruspex/
├── Haruspex.sln                 # .NET 9 solution
├── docker-compose.yml           # Unified multi-service Docker Compose
├── shared/
│   ├── schemas/                 # Canonical JSON contracts (race, hydrated, prediction)
│   └── python/                  # Installable `horse_shared` Python package
├── services/
│   ├── scraper/                 # .NET 9 pluggable ingestion host (IRaceScraper)
│   ├── hydrator/                # Chronological 120-feature engineering -> DuckDB / MotherDuck
│   ├── trainer/                 # Multi-model GroupKFold training & comparison CLI
│   └── predictor/               # Inference & best-bets CLI
├── .scrapers/                   # Gitignored drop-in folder for local IRaceScraper plugins
└── docs/
    └── architecture.md          # Data contracts, plugin guide, and roadmap
```

## Quick Start

### 1. Ingestion (`.NET 9`)

```bash
# Build solution
dotnet build Haruspex.sln

# List discovered providers (built-in `sample` + any local plugins in .scrapers/)
dotnet run --project services/scraper -- --list-providers

# Generate synthetic schema-valid sample races (no external network calls)
dotnet run --project services/scraper -- \
  --provider sample \
  --start-date 2025-11-01 \
  --end-date 2025-11-02 \
  --tracks Ascot,Newmarket \
  --output data/raw
```

To plug in your own data source without committing site-specific scrapers, see [`.scrapers/README.md`](.scrapers/README.md).

### 2. Python Services (`hydrator`, `trainer`, `predictor`)

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install shared package and a service's dependencies
pip install -e shared/python
pip install -r services/hydrator/requirements.txt

# Hydrate raw JSON into DuckDB V2
python services/hydrator/hydrator_cli.py \
  --input-dir data/raw \
  --output-dir data/hydrated \
  --duckdb-path data/duckdb/hydrated_races.duckdb
```

### 3. Docker Compose

```bash
cp .env.example .env
docker compose build
docker compose run --rm scraper
docker compose run --rm hydrator
docker compose run --rm trainer
```

## Documentation

- [Architecture, Data Contracts & Roadmap](docs/architecture.md)
- [Custom Local Scraper Plugins](.scrapers/README.md)
- Service guides: [`services/scraper`](services/scraper/README.md), [`services/hydrator`](services/hydrator/README.md), [`services/trainer`](services/trainer/README.md), [`services/predictor`](services/predictor/README.md), [`shared`](shared/README.md)

## License

MIT — see [LICENSE](LICENSE).
