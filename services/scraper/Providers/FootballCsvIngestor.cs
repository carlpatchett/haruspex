using System.Globalization;
using System.Text.RegularExpressions;
using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Ingests standard football-data.co.uk-compatible historical and upcoming match CSV files
/// into canonical multi-sport SportEvent JSON (3-way Home / Draw / Away).
/// </summary>
public sealed partial class FootballCsvIngestor : ISportIngestor
{
    private static readonly string[] SupportedDateFormats =
    [
        "dd/MM/yyyy",
        "d/M/yyyy",
        "dd/MM/yy",
        "d/M/yy",
        "yyyy-MM-dd"
    ];

    private readonly ILogger _logger;

    public FootballCsvIngestor(ILogger logger)
    {
        _logger = logger;
    }

    public string Name => "football-csv";
    public string Sport => "football";
    public IReadOnlyList<string> Aliases => ["football", "sample-football", "demo-football"];
    public string Description => "Ingests football-data.co.uk-format match CSVs (defaults to shared/samples/football_matches.csv) into canonical 3-way SportEvent JSON.";

    public async Task IngestAsync(
        IngestRequest request,
        IEventWriter writer,
        CancellationToken cancellationToken = default)
    {
        var csvPath = ResolveInputPath(request.InputPath);
        if (!File.Exists(csvPath))
        {
            throw new FileNotFoundException($"Football CSV file not found: {csvPath}", csvPath);
        }

        _logger.LogInformation("Ingesting football matches from {CsvPath}", csvPath);

        var lines = await File.ReadAllLinesAsync(csvPath, cancellationToken);
        if (lines.Length < 2)
        {
            _logger.LogWarning("CSV file {CsvPath} contains no data rows.", csvPath);
            return;
        }

        var headers = SplitCsvLine(lines[0]);
        var colIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < headers.Length; i++)
        {
            var key = headers[i].Trim().TrimStart('\uFEFF');
            if (!string.IsNullOrEmpty(key) && !colIndex.ContainsKey(key))
            {
                colIndex[key] = i;
            }
        }

        var events = new List<SportEvent>();
        var venueFilter = request.Venues.Count > 0
            ? new HashSet<string>(request.Venues, StringComparer.OrdinalIgnoreCase)
            : null;

        for (var lineIdx = 1; lineIdx < lines.Length; lineIdx++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var rawLine = lines[lineIdx];
            if (string.IsNullOrWhiteSpace(rawLine))
                continue;

            var cols = SplitCsvLine(rawLine);
            var dateStr = GetField(cols, colIndex, "Date");
            var homeTeam = GetField(cols, colIndex, "HomeTeam");
            var awayTeam = GetField(cols, colIndex, "AwayTeam");

            if (string.IsNullOrWhiteSpace(dateStr) ||
                string.IsNullOrWhiteSpace(homeTeam) ||
                string.IsNullOrWhiteSpace(awayTeam))
            {
                continue;
            }

            if (!TryParseDate(dateStr, out var matchDate))
            {
                _logger.LogWarning("Skipping row {Row}: unrecognized date '{Date}'", lineIdx + 1, dateStr);
                continue;
            }

            if (request.StartDate.HasValue && matchDate.Date < request.StartDate.Value.Date)
                continue;
            if (request.EndDate.HasValue && matchDate.Date > request.EndDate.Value.Date)
                continue;
            if (venueFilter != null && !venueFilter.Contains(homeTeam) && !venueFilter.Contains(awayTeam))
                continue;

            var division = GetField(cols, colIndex, "Div") ?? "E0";
            var startTime = GetField(cols, colIndex, "Time") ?? "15:00";
            var referee = GetField(cols, colIndex, "Referee");

            var fthg = ParseInt(GetField(cols, colIndex, "FTHG"));
            var ftag = ParseInt(GetField(cols, colIndex, "FTAG"));
            var ftr = GetField(cols, colIndex, "FTR")?.ToUpperInvariant();

            var isCompleted = fthg.HasValue && ftag.HasValue && !string.IsNullOrWhiteSpace(ftr);
            string? winningOutcome = null;
            if (isCompleted)
            {
                winningOutcome = ftr switch
                {
                    "H" => "home",
                    "D" => "draw",
                    "A" => "away",
                    _ => fthg > ftag ? "home" : (ftag > fthg ? "away" : "draw")
                };
            }

            var oddsHome = ParseDouble(GetField(cols, colIndex, "B365H") ?? GetField(cols, colIndex, "AvgH") ?? GetField(cols, colIndex, "PSH"));
            var oddsDraw = ParseDouble(GetField(cols, colIndex, "B365D") ?? GetField(cols, colIndex, "AvgD") ?? GetField(cols, colIndex, "PSD"));
            var oddsAway = ParseDouble(GetField(cols, colIndex, "B365A") ?? GetField(cols, colIndex, "AvgA") ?? GetField(cols, colIndex, "PSA"));

            Dictionary<string, double>? marketOdds = null;
            if (oddsHome.HasValue && oddsDraw.HasValue && oddsAway.HasValue)
            {
                marketOdds = new Dictionary<string, double>
                {
                    ["home"] = oddsHome.Value,
                    ["draw"] = oddsDraw.Value,
                    ["away"] = oddsAway.Value
                };
            }

            var homePostStats = new Dictionary<string, object?>();
            var awayPostStats = new Dictionary<string, object?>();
            if (isCompleted)
            {
                AddIfPresent(homePostStats, "half_time_goals", ParseInt(GetField(cols, colIndex, "HTHG")));
                AddIfPresent(awayPostStats, "half_time_goals", ParseInt(GetField(cols, colIndex, "HTAG")));
                AddIfPresent(homePostStats, "shots", ParseInt(GetField(cols, colIndex, "HS")));
                AddIfPresent(awayPostStats, "shots", ParseInt(GetField(cols, colIndex, "AS")));
                AddIfPresent(homePostStats, "shots_on_target", ParseInt(GetField(cols, colIndex, "HST")));
                AddIfPresent(awayPostStats, "shots_on_target", ParseInt(GetField(cols, colIndex, "AST")));
                AddIfPresent(homePostStats, "corners", ParseInt(GetField(cols, colIndex, "HC")));
                AddIfPresent(awayPostStats, "corners", ParseInt(GetField(cols, colIndex, "AC")));
                AddIfPresent(homePostStats, "fouls", ParseInt(GetField(cols, colIndex, "HF")));
                AddIfPresent(awayPostStats, "fouls", ParseInt(GetField(cols, colIndex, "AF")));
                AddIfPresent(homePostStats, "yellow_cards", ParseInt(GetField(cols, colIndex, "HY")));
                AddIfPresent(awayPostStats, "yellow_cards", ParseInt(GetField(cols, colIndex, "AY")));
                AddIfPresent(homePostStats, "red_cards", ParseInt(GetField(cols, colIndex, "HR")));
                AddIfPresent(awayPostStats, "red_cards", ParseInt(GetField(cols, colIndex, "AR")));
            }

            var homeSlug = Slugify(homeTeam);
            var awaySlug = Slugify(awayTeam);
            var eventId = $"football:{matchDate:yyyy-MM-dd}:{homeSlug}:{homeSlug}_vs_{awaySlug}";

            var homeParticipant = new Participant
            {
                Name = homeTeam,
                Role = "home",
                Slot = 1,
                MarketOddsRaw = oddsHome?.ToString("0.00", CultureInfo.InvariantCulture),
                MarketOddsDecimal = oddsHome,
                PreEventAttributes = new Dictionary<string, object?> { ["side"] = "home" },
                OutcomeRank = isCompleted ? (winningOutcome == "home" ? 1 : 2) : null,
                OutcomeStatus = isCompleted ? (winningOutcome == "home" ? "W" : (winningOutcome == "draw" ? "D" : "L")) : null,
                Won = isCompleted ? winningOutcome == "home" : null,
                Score = fthg,
                PostEventStats = homePostStats
            };

            var awayParticipant = new Participant
            {
                Name = awayTeam,
                Role = "away",
                Slot = 2,
                MarketOddsRaw = oddsAway?.ToString("0.00", CultureInfo.InvariantCulture),
                MarketOddsDecimal = oddsAway,
                PreEventAttributes = new Dictionary<string, object?> { ["side"] = "away" },
                OutcomeRank = isCompleted ? (winningOutcome == "away" ? 1 : 2) : null,
                OutcomeStatus = isCompleted ? (winningOutcome == "away" ? "W" : (winningOutcome == "draw" ? "D" : "L")) : null,
                Won = isCompleted ? winningOutcome == "away" : null,
                Score = ftag,
                PostEventStats = awayPostStats
            };

            var metadata = new Dictionary<string, string?>
            {
                ["division"] = division
            };
            if (!string.IsNullOrWhiteSpace(referee))
            {
                metadata["referee"] = referee;
            }

            events.Add(new SportEvent
            {
                EventId = eventId,
                Sport = Sport,
                Competition = division,
                Season = ComputeSeasonLabel(matchDate),
                Venue = homeTeam,
                Date = matchDate.Date,
                StartTime = startTime,
                Status = isCompleted ? "completed" : "scheduled",
                OutcomeMode = "match_3way",
                PossibleOutcomes = ["home", "draw", "away"],
                WinningOutcome = winningOutcome,
                MarketOdds = marketOdds,
                Metadata = metadata,
                Participants = [homeParticipant, awayParticipant]
            });
        }

        await writer.SaveAsync(events, request.OutputDirectory, cancellationToken);
        _logger.LogInformation("Football CSV ingestion complete: wrote {Count} matches to {OutputDir}", events.Count, request.OutputDirectory);
    }

    private static string ResolveInputPath(string? requestedPath)
    {
        if (!string.IsNullOrWhiteSpace(requestedPath))
            return requestedPath;

        var candidates = new[]
        {
            Path.Combine(Directory.GetCurrentDirectory(), "shared", "samples", "football_matches.csv"),
            Path.Combine(AppContext.BaseDirectory, "shared", "samples", "football_matches.csv")
        };

        foreach (var path in candidates)
        {
            if (File.Exists(path))
                return path;
        }

        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (dir != null)
        {
            var probe = Path.Combine(dir.FullName, "shared", "samples", "football_matches.csv");
            if (File.Exists(probe))
                return probe;
            dir = dir.Parent;
        }

        return candidates[0];
    }

    private static bool TryParseDate(string raw, out DateTime parsed)
    {
        var trimmed = raw.Trim();
        if (DateTime.TryParseExact(trimmed, SupportedDateFormats, CultureInfo.InvariantCulture, DateTimeStyles.None, out parsed))
            return true;

        return DateTime.TryParse(trimmed, CultureInfo.InvariantCulture, DateTimeStyles.None, out parsed);
    }

    private static string ComputeSeasonLabel(DateTime date)
    {
        var startYear = date.Month >= 7 ? date.Year : date.Year - 1;
        return $"{startYear}-{(startYear + 1) % 100:00}";
    }

    private static string? GetField(string[] cols, Dictionary<string, int> colIndex, string name)
    {
        if (!colIndex.TryGetValue(name, out var idx) || idx >= cols.Length)
            return null;
        var val = cols[idx].Trim();
        return string.IsNullOrWhiteSpace(val) ? null : val;
    }

    private static int? ParseInt(string? raw)
        => int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v : null;

    private static double? ParseDouble(string? raw)
        => double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : null;

    private static void AddIfPresent(Dictionary<string, object?> dict, string key, int? value)
    {
        if (value.HasValue)
            dict[key] = value.Value;
    }

    private static string Slugify(string value)
        => NonAlnumRegex().Replace(value.Trim().ToLowerInvariant(), "_").Trim('_');

    private static string[] SplitCsvLine(string line)
    {
        var fields = new List<string>();
        var inQuotes = false;
        var current = new System.Text.StringBuilder();

        for (var i = 0; i < line.Length; i++)
        {
            var ch = line[i];
            if (ch == '"')
            {
                if (inQuotes && i + 1 < line.Length && line[i + 1] == '"')
                {
                    current.Append('"');
                    i++;
                }
                else
                {
                    inQuotes = !inQuotes;
                }
            }
            else if (ch == ',' && !inQuotes)
            {
                fields.Add(current.ToString());
                current.Clear();
            }
            else
            {
                current.Append(ch);
            }
        }
        fields.Add(current.ToString());
        return fields.ToArray();
    }

    [GeneratedRegex(@"[^a-z0-9]+")]
    private static partial Regex NonAlnumRegex();
}
