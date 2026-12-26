namespace Haruspex.Scraper.Abstractions;

public sealed record ScrapeRequest(
    DateTime StartDate,
    DateTime EndDate,
    IReadOnlyList<string> Tracks,
    string OutputDirectory,
    bool Headless,
    IReadOnlyDictionary<string, string> Options);
