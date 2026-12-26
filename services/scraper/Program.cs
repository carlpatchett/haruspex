using System.CommandLine;
using System.Globalization;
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

var providerOption = new Option<string>("--provider", "-p")
{
    Description = "Ingestion provider name or alias (default: SCRAPER_PROVIDER env var or 'sample-racing')",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("SCRAPER_PROVIDER") ?? "sample-racing"
};

var sportOption = new Option<string?>("--sport", "-s")
{
    Description = "Optional sport filter/selector (e.g., horse_racing, football)",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("SPORT")
};

var listProvidersOption = new Option<bool>("--list-providers")
{
    Description = "List all discovered ISportIngestor providers and exit"
};

var venuesOption = new Option<string[]>("--venues", "--tracks", "-t")
{
    Description = "Venues/tracks/teams to filter (comma-separated or repeated; defaults to provider default or TRACKS/VENUES env var)",
    DefaultValueFactory = _ =>
    {
        var envVenues = Environment.GetEnvironmentVariable("VENUES") ?? Environment.GetEnvironmentVariable("TRACKS");
        if (!string.IsNullOrWhiteSpace(envVenues))
            return envVenues.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return Array.Empty<string>();
    }
};

var inputOption = new Option<string?>("--input", "-i")
{
    Description = "Optional input file or directory for file-backed providers (e.g., football CSV path)",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("INPUT_PATH")
};

var startDateOption = new Option<string?>("--start-date")
{
    Description = "Optional start date filter (yyyy-MM-dd, or START_DATE env var)",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("START_DATE")
};

var endDateOption = new Option<string?>("--end-date")
{
    Description = "Optional end date filter (yyyy-MM-dd, or END_DATE env var)",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("END_DATE")
};

var outputOption = new Option<string>("--output", "-o")
{
    Description = "Output directory for canonical SportEvent JSON (or OUTPUT_DIR env var)",
    DefaultValueFactory = _ => Environment.GetEnvironmentVariable("OUTPUT_DIR") ?? "data/raw"
};

var headlessOption = new Option<bool>("--headless")
{
    Description = "Enable headless browser mode if supported by the selected provider (or HEADLESS=true env var)",
    DefaultValueFactory = _ =>
    {
        var envVal = Environment.GetEnvironmentVariable("HEADLESS");
        return !string.IsNullOrWhiteSpace(envVal) &&
               (envVal.Equals("true", StringComparison.OrdinalIgnoreCase) || envVal == "1");
    }
};

var providerOptionsArg = new Option<string[]>("--option")
{
    Description = "Provider-specific key=value option (can be specified multiple times)",
    DefaultValueFactory = _ => Array.Empty<string>()
};

var logLevelOption = new Option<LogLevel>("--log-level", "-l")
{
    Description = "Log verbosity (Trace, Debug, Information, Warning, Error, Critical)",
    DefaultValueFactory = _ =>
    {
        var envLevel = Environment.GetEnvironmentVariable("LOG_LEVEL");
        if (!string.IsNullOrWhiteSpace(envLevel) && Enum.TryParse<LogLevel>(envLevel, true, out var level))
            return level;
        return LogLevel.Information;
    }
};

var rootCmd = new RootCommand("Haruspex.Scraper - Pluggable multi-sport event ingestion host (.NET 10)")
{
    providerOption,
    sportOption,
    listProvidersOption,
    venuesOption,
    inputOption,
    startDateOption,
    endDateOption,
    outputOption,
    headlessOption,
    providerOptionsArg,
    logLevelOption
};

rootCmd.SetAction(async (parseResult, cancellationToken) =>
{
    var providerName = parseResult.GetValue(providerOption) ?? "sample-racing";
    var sportFilter = parseResult.GetValue(sportOption);
    var listProviders = parseResult.GetValue(listProvidersOption);
    var rawVenues = parseResult.GetValue(venuesOption) ?? Array.Empty<string>();
    var inputPath = parseResult.GetValue(inputOption);
    var rawStartDate = parseResult.GetValue(startDateOption);
    var rawEndDate = parseResult.GetValue(endDateOption);
    var outputDir = parseResult.GetValue(outputOption) ?? "data/raw";
    var headless = parseResult.GetValue(headlessOption);
    var rawOptions = parseResult.GetValue(providerOptionsArg) ?? Array.Empty<string>();
    var logLevel = parseResult.GetValue(logLevelOption);

    using var loggerFactory = LoggerFactory.Create(builder =>
    {
        builder.AddConsole();
        builder.SetMinimumLevel(logLevel);
    });
    var logger = loggerFactory.CreateLogger("Haruspex.Scraper");

    var registry = new IngestorRegistry(loggerFactory);

    if (listProviders)
    {
        var listed = string.IsNullOrWhiteSpace(sportFilter) ? registry.All : registry.BySport(sportFilter);
        Console.WriteLine("Available ingestion providers:");
        foreach (var ingestor in listed)
        {
            var aliases = ingestor.Aliases.Count > 0 ? $" (aliases: {string.Join(", ", ingestor.Aliases)})" : string.Empty;
            Console.WriteLine($"  - [{ingestor.Sport}] {ingestor.Name}{aliases}: {ingestor.Description}");
        }
        return 0;
    }

    var provider = registry.Resolve(providerName, sportFilter);
    if (provider == null)
    {
        var available = string.Join(", ", registry.All.Select(s => $"{s.Name} [{s.Sport}]"));
        logger.LogError(
            "Unknown ingestion provider '{Provider}' (sport filter: '{Sport}'). Available providers: [{Available}]. See .scrapers/README.md to add local providers.",
            providerName,
            sportFilter ?? "any",
            available);
        return 1;
    }

    DateTime? startDate = null;
    if (!string.IsNullOrWhiteSpace(rawStartDate))
    {
        if (!DateTime.TryParse(rawStartDate, CultureInfo.InvariantCulture, DateTimeStyles.None, out var parsedStart))
        {
            logger.LogError("Invalid --start-date '{StartDate}'. Expected yyyy-MM-dd.", rawStartDate);
            return 1;
        }
        startDate = parsedStart.Date;
    }

    DateTime? endDate = null;
    if (!string.IsNullOrWhiteSpace(rawEndDate))
    {
        if (!DateTime.TryParse(rawEndDate, CultureInfo.InvariantCulture, DateTimeStyles.None, out var parsedEnd))
        {
            logger.LogError("Invalid --end-date '{EndDate}'. Expected yyyy-MM-dd.", rawEndDate);
            return 1;
        }
        endDate = parsedEnd.Date;
    }

    var venues = rawVenues
        .SelectMany(v => v.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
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

    var request = new IngestRequest(
        Sport: provider.Sport,
        StartDate: startDate,
        EndDate: endDate,
        Venues: venues,
        OutputDirectory: outputDir,
        InputPath: inputPath,
        Headless: headless,
        Options: optionsDict);

    var writer = new JsonEventWriter(loggerFactory.CreateLogger<JsonEventWriter>());
    logger.LogInformation("Running provider '{Provider}' for sport '{Sport}'", provider.Name, provider.Sport);
    await provider.IngestAsync(request, writer, cancellationToken);
    return 0;
});

return await rootCmd.Parse(args).InvokeAsync();
