# Local Scraper Plugins (`.scrapers/`)

This directory holds **gitignored, local-only** implementations of `Haruspex.Scraper.Abstractions.IRaceScraper`.

Only this `README.md` and `CustomScraper.cs.example` are tracked in Git. Any subdirectory or `.cs` file you add here (for example `.scrapers/my-source/MyProvider.cs`) is automatically ignored by Git, compiled by `services/scraper/Haruspex.Scraper.csproj`, and discovered at runtime by `ScraperRegistry`.

## Adding a Custom Provider

1. Create a folder under `.scrapers/`, e.g. `.scrapers/my-source/`.
2. Copy `CustomScraper.cs.example` to `.scrapers/my-source/MySourceScraper.cs` and implement `IRaceScraper`.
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

Your provider should populate `Race` and `Runner` models conforming to [`shared/schemas/race_schema.json`](../shared/schemas/race_schema.json) and pass them to `writer.SaveAsync(races, request.OutputDirectory, cancellationToken)`.
