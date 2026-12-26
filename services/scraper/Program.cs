using System.CommandLine;
using System.CommandLine.Invocation;
using DotNetEnv;
using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Providers;
using Haruspex.Scraper.Storage;
using Microsoft.Extensions.Logging;

// Load .env from current working directory or binary base directory if present
var workingDirEnv = Path.Combine(Directory.GetCurrentDirectory(), ".env");
var baseDirEnv = Path.Combine(AppContext.BaseDirectory, ".env");
if (File.Exists(workingDirEnv))
{
    Env.Load(workingDirEnv);
}
else if (File.Exists(baseDirEnv))
{
    Env.Load(baseDirEnv);
}

var providerOption = new Option<string>(
    aliases: ["--provider", "-p"],
    description: "Ingestion provider name or alias (default: SCRAPER_PROVIDER env var or 'sample')",
    getDefaultValue: () => Environment.GetEnvironmentVariable("SCRAPER_PROVIDER") ?? "sample");

var listProvidersOption = new Option<bool>(
    aliases: ["--list-providers"],
    description: "List all discovered IRaceScraper providers and exit");

var tracksOption = new Option<string[]>(
    aliases: ["--tracks", "-t"],
    description: "Tracks to ingest (comma-separated or repeated; defaults to provider default or TRACKS env var)",
    getDefaultValue: () =>
    {
        var envTracks = Environment.GetEnvironmentVariable("TRACKS");
        if (!string.IsNullOrWhiteSpace(envTracks))
            return envTracks.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return Array.Empty<string>();
    });

var startDateOption = new Option<DateTime>(
    aliases: ["--start-date"],
    description: "Start date (yyyy-MM-dd, default: today-6d or START_DATE env var)",
    getDefaultValue: () =>
    {
        var envDate = Environment.GetEnvironmentVariable("START_DATE");
        if (!string.IsNullOrWhiteSpace(envDate) && DateTime.TryParse(envDate, out var date))
            return date.Date;
        return DateTime.UtcNow.Date.AddDays(-6);
    });

var endDateOption = new Option<DateTime>(
    aliases: ["--end-date"],
    description: "End date (yyyy-MM-dd, default: today or END_DATE env var)",
    getDefaultValue: () =>
    {
        var envDate = Environment.GetEnvironmentVariable("END_DATE");
        if (!string.IsNullOrWhiteSpace(envDate) && DateTime.TryParse(envDate, out var date))
            return date.Date;
        return DateTime.UtcNow.Date;
    });

var outputOption = new Option<string>(
    aliases: ["--output", "-o"],
    description: "Output directory for canonical race JSON (or OUTPUT_DIR env var)",
    getDefaultValue: () => Environment.GetEnvironmentVariable("OUTPUT_DIR") ?? "data/raw");

var headlessOption = new Option<bool>(
    aliases: ["--headless"],
    description: "Enable headless browser mode if supported by the selected provider (or HEADLESS=true env var)",
    getDefaultValue: () =>
    {
        var envVal = Environment.GetEnvironmentVariable("HEADLESS");
        return !string.IsNullOrWhiteSpace(envVal) &&
               (envVal.Equals("true", StringComparison.OrdinalIgnoreCase) || envVal == "1");
    });

var providerOptionsArg = new Option<string[]>(
    aliases: ["--option"],
    description: "Provider-specific key=value option (can be specified multiple times)",
    getDefaultValue: () => Array.Empty<string>());

var logLevelOption = new Option<LogLevel>(
    aliases: ["--log-level", "-l"],
    description: "Log verbosity (Trace, Debug, Information, Warning, Error, Critical)",
    getDefaultValue: () =>
    {
        var envLevel = Environment.GetEnvironmentVariable("LOG_LEVEL");
        if (!string.IsNullOrWhiteSpace(envLevel) && Enum.TryParse<LogLevel>(envLevel, true, out var level))
            return level;
        return LogLevel.Information;
    });

var rootCmd = new RootCommand("Haruspex.Scraper - Pluggable horse racing ingestion host")
{
    providerOption,
    listProvidersOption,
    tracksOption,
    startDateOption,
    endDateOption,
    outputOption,
    headlessOption,
    providerOptionsArg,
    logLevelOption
};

rootCmd.SetHandler(async (InvocationContext context) =>
{
    var providerName = context.ParseResult.GetValueForOption(providerOption)!;
    var listProviders = context.ParseResult.GetValueForOption(listProvidersOption);
    var rawTracks = context.ParseResult.GetValueForOption(tracksOption) ?? Array.Empty<string>();
    var startDate = context.ParseResult.GetValueForOption(startDateOption);
    var endDate = context.ParseResult.GetValueForOption(endDateOption);
    var outputDir = context.ParseResult.GetValueForOption(outputOption)!;
    var headless = context.ParseResult.GetValueForOption(headlessOption);
    var rawOptions = context.ParseResult.GetValueForOption(providerOptionsArg) ?? Array.Empty<string>();
    var logLevel = context.ParseResult.GetValueForOption(logLevelOption);

    using var loggerFactory = LoggerFactory.Create(builder =>
    {
        builder.AddConsole();
        builder.SetMinimumLevel(logLevel);
    });
    var logger = loggerFactory.CreateLogger("Haruspex.Scraper");

    var registry = new ScraperRegistry(loggerFactory);

    if (listProviders)
    {
        Console.WriteLine("Available scraper providers:");
        foreach (var scraper in registry.All)
        {
            var aliases = scraper.Aliases.Count > 0 ? $" (aliases: {string.Join(", ", scraper.Aliases)})" : string.Empty;
            Console.WriteLine($"  - {scraper.Name}{aliases}: {scraper.Description}");
        }
        context.ExitCode = 0;
        return;
    }

    var provider = registry.Resolve(providerName);
    if (provider == null)
    {
        var available = string.Join(", ", registry.All.Select(s => s.Name));
        logger.LogError(
            "Unknown scraper provider '{Provider}'. Available providers: [{Available}]. See .scrapers/README.md to add local providers.",
            providerName,
            available);
        context.ExitCode = 1;
        return;
    }

    var tracks = rawTracks
        .SelectMany(t => t.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        .ToArray();

    var optionsDict = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
    foreach (var entry in rawOptions)
    {
        var idx = entry.IndexOf('=');
        if (idx > 0)
        {
            optionsDict[entry[..idx].Trim()] = entry[(idx + 1)..].Trim();
        }
    }

    var request = new ScrapeRequest(
        StartDate: startDate.Date,
        EndDate: endDate.Date,
        Tracks: tracks,
        OutputDirectory: outputDir,
        Headless: headless,
        Options: optionsDict);

    var writer = new JsonRaceWriter(loggerFactory.CreateLogger<JsonRaceWriter>());
    logger.LogInformation("Running provider '{Provider}'", provider.Name);
    await provider.ScrapeAsync(request, writer, context.GetCancellationToken());
});

return await rootCmd.InvokeAsync(args);
