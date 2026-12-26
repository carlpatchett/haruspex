namespace Haruspex.Scraper.Abstractions;

public sealed record IngestRequest(
    string? Sport,
    DateTime? StartDate,
    DateTime? EndDate,
    IReadOnlyList<string> Venues,
    string OutputDirectory,
    string? InputPath,
    bool Headless,
    IReadOnlyDictionary<string, string> Options);
