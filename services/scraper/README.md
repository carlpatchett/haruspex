# Haruspex Scraper (`.NET 10 LTS`)

Pluggable multi-sport event ingestion host built on `.NET 10 LTS` (`System.CommandLine 2.0.0`, `TreatWarningsAsErrors=true`).

## Commands

```bash
# List discovered built-in and local (.scrapers/) providers
dotnet run --project services/scraper -- --list-providers

# Ingest football-data.co.uk CSV (defaults to shared/samples/football_matches.csv)
dotnet run --project services/scraper -- --provider football-csv --output data/raw

# Ingest ATP-style tennis CSV (defaults to shared/samples/tennis_matches.csv)
dotnet run --project services/scraper -- --provider tennis-csv --output data/raw

# Generate synthetic multi-day horse racing events (+ scheduled final day)
dotnet run --project services/scraper -- \
  --provider sample-racing \
  --start-date 2025-10-01 \
  --end-date 2025-10-15 \
  --output data/raw \
  --option include_upcoming=true
```
