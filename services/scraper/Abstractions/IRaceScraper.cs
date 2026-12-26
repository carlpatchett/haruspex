namespace Haruspex.Scraper.Abstractions;

/// <summary>
/// Pluggable ingestion provider contract. Drop any C# implementation into
/// the gitignored .scrapers/ directory and it will be discovered automatically.
/// </summary>
public interface IRaceScraper
{
    string Name { get; }
    IReadOnlyList<string> Aliases => Array.Empty<string>();
    string Description { get; }

    Task ScrapeAsync(
        ScrapeRequest request,
        IRaceWriter writer,
        CancellationToken cancellationToken = default);
}
