namespace Haruspex.Scraper.Abstractions;

/// <summary>
/// Pluggable multi-sport ingestion provider contract. Drop any C# implementation into
/// the gitignored .scrapers/ directory and it will be discovered automatically.
/// </summary>
public interface ISportIngestor
{
    string Name { get; }
    string Sport { get; }
    IReadOnlyList<string> Aliases => Array.Empty<string>();
    string Description { get; }

    Task IngestAsync(
        IngestRequest request,
        IEventWriter writer,
        CancellationToken cancellationToken = default);
}
