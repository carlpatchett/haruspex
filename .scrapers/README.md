# Local Ingestion Plugins (`.scrapers/`)

This directory holds **gitignored, local-only** implementations of `Haruspex.Scraper.Abstractions.ISportIngestor`.

Only this `README.md` and `CustomScraper.cs.example` are tracked in Git. Any subdirectory or `.cs` file you add here (for example `.scrapers/my-source/MyProvider.cs`) is automatically ignored by Git, compiled by `services/scraper/Haruspex.Scraper.csproj`, and discovered at runtime by `IngestorRegistry`.

## Adding a Custom Provider

1. Create a folder under `.scrapers/`, e.g. `.scrapers/my-source/`.
2. Copy `CustomScraper.cs.example` to `.scrapers/my-source/MySourceIngestor.cs` and implement `ISportIngestor`.
3. Verify discovery from the monorepo root:
   ```bash
   dotnet run --project services/scraper -- --list-providers
   ```
4. Run your provider:
   ```bash
   dotnet run --project services/scraper -- \
     --provider my-source \
     --start-date 2025-11-01 \
     --end-date 2025-11-05 \
     --output data/raw \
     --option api_key=demo
   ```

Your provider should populate `SportEvent` and `Participant` models conforming to [`shared/schemas/event_schema.json`](../shared/schemas/event_schema.json) — placing pre-event features in `PreEventAttributes`/`Metadata` and post-event telemetry strictly in `PostEventStats` — and pass them to `writer.SaveAsync(events, request.OutputDirectory, cancellationToken)`.
