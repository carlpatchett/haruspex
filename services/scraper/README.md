# Haruspex Scraper (`.NET 9` Ingestion Host)

Pluggable `.NET 9` ingestion CLI that normalizes race data into the canonical JSON contract defined in [`shared/schemas/race_schema.json`](../../shared/schemas/race_schema.json).

## Architecture

- **`Abstractions/IRaceScraper.cs`** — Plugin contract for any race data provider.
- **`Abstractions/IRaceWriter.cs`** — Output writer abstraction (`Storage/JsonRaceWriter.cs` writes `YYYY-MM-DD/<Track>/<HH:MM>.json`).
- **`Models/Race.cs` & `Models/Runner.cs`** — Canonical domain models matching `race_schema.json`.
- **`Providers/ScraperRegistry.cs`** — Reflection-based auto-discovery of all compiled `IRaceScraper` providers.
- **`Providers/SampleRaceScraper.cs`** — Built-in deterministic synthetic provider (`sample`) with zero external network calls.

### Local Scraper Plugins (`.scrapers/`)

Site-specific scrapers are intentionally excluded from version control. Any `.cs` files placed in the gitignored [`.scrapers/`](../../.scrapers/README.md) directory are automatically compiled into `Haruspex.Scraper` via MSBuild and discovered at runtime by `ScraperRegistry`.

## Usage

From the monorepo root:

```bash
# List discovered providers (built-in + any local .scrapers/ plugins)
dotnet run --project services/scraper -- --list-providers

# Generate synthetic sample races matching race_schema.json
dotnet run --project services/scraper -- \
  --provider sample \
  --start-date 2025-11-01 \
  --end-date 2025-11-02 \
  --tracks Ascot,Newmarket \
  --output data/raw
```

### CLI Options

| Flag | Env Var | Default | Description |
| :--- | :--- | :--- | :--- |
| `--provider`, `-p` | `SCRAPER_PROVIDER` | `sample` | Registered provider name or alias |
| `--list-providers` | — | `false` | Print discovered providers and exit |
| `--start-date` | `START_DATE` | `today - 6d` | Start date (`yyyy-MM-dd`) |
| `--end-date` | `END_DATE` | `today` | End date (`yyyy-MM-dd`) |
| `--tracks`, `-t` | `TRACKS` | *(provider default)* | Comma-separated or repeated track names |
| `--output`, `-o` | `OUTPUT_DIR` | `data/raw` | Output directory |
| `--headless` | `HEADLESS` | `false` | Enable headless browser mode if supported |
| `--option key=val` | — | — | Repeatable provider-specific option |
| `--log-level`, `-l` | `LOG_LEVEL` | `Information` | Console log verbosity |
