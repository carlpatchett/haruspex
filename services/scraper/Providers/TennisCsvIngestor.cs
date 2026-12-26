using System.Globalization;
using System.Text.RegularExpressions;
using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Ingests ATP/WTA-style match CSV files (Hard, Clay, Grass) into canonical
/// multi-sport SportEvent JSON (2-way match_2way: home = Player1, away = Player2).
/// </summary>
public sealed partial class TennisCsvIngestor : ISportIngestor
{
    private static readonly string[] SupportedDateFormats =
    [
        "yyyy-MM-dd",
        "dd/MM/yyyy",
        "d/M/yyyy",
        "dd/MM/yy"
    ];

    private readonly ILogger _logger;

    public TennisCsvIngestor(ILogger logger)
    {
        _logger = logger;
    }

    public string Name => "tennis-csv";
    public string Sport => "tennis";
    public IReadOnlyList<string> Aliases => ["tennis", "atp-csv", "sample-tennis", "demo-tennis"];
    public string Description => "Ingests ATP-style tennis match CSVs (defaults to shared/samples/tennis_matches.csv) into canonical 2-way SportEvent JSON.";

    public async Task IngestAsync(
        IngestRequest request,
        IEventWriter writer,
        CancellationToken cancellationToken = default)
    {
        var csvPath = ResolveInputPath(request.InputPath);
        if (!File.Exists(csvPath))
        {
            throw new FileNotFoundException($"Tennis CSV file not found: {csvPath}", csvPath);
        }

        _logger.LogInformation("Ingesting tennis matches from {CsvPath}", csvPath);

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
            var player1 = GetField(cols, colIndex, "Player1");
            var player2 = GetField(cols, colIndex, "Player2");

            if (string.IsNullOrWhiteSpace(dateStr) ||
                string.IsNullOrWhiteSpace(player1) ||
                string.IsNullOrWhiteSpace(player2))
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

            var tournament = GetField(cols, colIndex, "Tournament") ?? "ATP Tour";
            if (venueFilter != null &&
                !venueFilter.Contains(tournament) &&
                !venueFilter.Contains(player1) &&
                !venueFilter.Contains(player2))
            {
                continue;
            }

            var startTime = GetField(cols, colIndex, "Time") ?? "13:00";
            var surface = GetField(cols, colIndex, "Surface") ?? "Hard";
            var round = GetField(cols, colIndex, "Round") ?? "R16";
            var bestOf = GetField(cols, colIndex, "BestOf") ?? "3";

            var rank1 = ParseInt(GetField(cols, colIndex, "Rank1"));
            var rank2 = ParseInt(GetField(cols, colIndex, "Rank2"));
            var sets1 = ParseInt(GetField(cols, colIndex, "Sets1"));
            var sets2 = ParseInt(GetField(cols, colIndex, "Sets2"));
            var winnerRaw = GetField(cols, colIndex, "Winner");

            var isCompleted = !string.IsNullOrWhiteSpace(winnerRaw) && sets1.HasValue && sets2.HasValue;
            string? winningOutcome = null;
            if (isCompleted)
            {
                if (string.Equals(winnerRaw, player1, StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(winnerRaw, "home", StringComparison.OrdinalIgnoreCase))
                {
                    winningOutcome = "home";
                }
                else if (string.Equals(winnerRaw, player2, StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(winnerRaw, "away", StringComparison.OrdinalIgnoreCase))
                {
                    winningOutcome = "away";
                }
                else
                {
                    winningOutcome = sets1 >= sets2 ? "home" : "away";
                }
            }

            var odds1 = ParseDouble(GetField(cols, colIndex, "Odds1"));
            var odds2 = ParseDouble(GetField(cols, colIndex, "Odds2"));
            Dictionary<string, double>? marketOdds = null;
            if (odds1.HasValue && odds2.HasValue && odds1.Value >= 1.0 && odds2.Value >= 1.0)
            {
                marketOdds = new Dictionary<string, double>
                {
                    ["home"] = odds1.Value,
                    ["away"] = odds2.Value
                };
            }

            var p1Post = new Dictionary<string, object?>();
            var p2Post = new Dictionary<string, object?>();
            if (isCompleted)
            {
                AddIfPresent(p1Post, "aces", ParseInt(GetField(cols, colIndex, "Aces1")));
                AddIfPresent(p2Post, "aces", ParseInt(GetField(cols, colIndex, "Aces2")));
                AddIfPresent(p1Post, "double_faults", ParseInt(GetField(cols, colIndex, "DF1")));
                AddIfPresent(p2Post, "double_faults", ParseInt(GetField(cols, colIndex, "DF2")));
                AddDoubleIfPresent(p1Post, "first_serve_won_pct", ParseDouble(GetField(cols, colIndex, "FirstServeWonPct1")));
                AddDoubleIfPresent(p2Post, "first_serve_won_pct", ParseDouble(GetField(cols, colIndex, "FirstServeWonPct2")));
            }

            var p1Pre = new Dictionary<string, object?> { ["side"] = "home" };
            var p2Pre = new Dictionary<string, object?> { ["side"] = "away" };
            if (rank1.HasValue) p1Pre["ranking"] = rank1.Value;
            if (rank2.HasValue) p2Pre["ranking"] = rank2.Value;

            var tourSlug = Slugify(tournament);
            var p1Slug = Slugify(player1);
            var p2Slug = Slugify(player2);
            var eventId = $"tennis:{matchDate:yyyy-MM-dd}:{tourSlug}:{p1Slug}_vs_{p2Slug}";

            var homeParticipant = new Participant
            {
                Name = player1,
                Role = "home",
                Slot = 1,
                MarketOddsRaw = odds1?.ToString("0.00", CultureInfo.InvariantCulture),
                MarketOddsDecimal = odds1,
                PreEventAttributes = p1Pre,
                OutcomeRank = isCompleted ? (winningOutcome == "home" ? 1 : 2) : null,
                OutcomeStatus = isCompleted ? (winningOutcome == "home" ? "W" : "L") : null,
                Won = isCompleted ? winningOutcome == "home" : null,
                Score = sets1,
                PostEventStats = p1Post
            };

            var awayParticipant = new Participant
            {
                Name = player2,
                Role = "away",
                Slot = 2,
                MarketOddsRaw = odds2?.ToString("0.00", CultureInfo.InvariantCulture),
                MarketOddsDecimal = odds2,
                PreEventAttributes = p2Pre,
                OutcomeRank = isCompleted ? (winningOutcome == "away" ? 1 : 2) : null,
                OutcomeStatus = isCompleted ? (winningOutcome == "away" ? "W" : "L") : null,
                Won = isCompleted ? winningOutcome == "away" : null,
                Score = sets2,
                PostEventStats = p2Post
            };

            events.Add(new SportEvent
            {
                EventId = eventId,
                Sport = Sport,
                Competition = tournament,
                Season = matchDate.Year.ToString(CultureInfo.InvariantCulture),
                Venue = tournament,
                Date = matchDate.Date,
                StartTime = startTime,
                Status = isCompleted ? "completed" : "scheduled",
                OutcomeMode = "match_2way",
                PossibleOutcomes = ["home", "away"],
                WinningOutcome = winningOutcome,
                MarketOdds = marketOdds,
                Metadata = new Dictionary<string, string?>
                {
                    ["surface"] = surface,
                    ["round"] = round,
                    ["best_of"] = bestOf
                },
                Participants = [homeParticipant, awayParticipant]
            });
        }

        await writer.SaveAsync(events, request.OutputDirectory, cancellationToken);
        _logger.LogInformation("Tennis CSV ingestion complete: wrote {Count} matches to {OutputDir}", events.Count, request.OutputDirectory);
    }

    private static string ResolveInputPath(string? requestedPath)
    {
        if (!string.IsNullOrWhiteSpace(requestedPath))
            return requestedPath;

        var candidates = new[]
        {
            Path.Combine(Directory.GetCurrentDirectory(), "shared", "samples", "tennis_matches.csv"),
            Path.Combine(AppContext.BaseDirectory, "shared", "samples", "tennis_matches.csv")
        };

        foreach (var path in candidates)
        {
            if (File.Exists(path))
                return path;
        }

        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (dir != null)
        {
            var probe = Path.Combine(dir.FullName, "shared", "samples", "tennis_matches.csv");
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

    private static void AddDoubleIfPresent(Dictionary<string, object?> dict, string key, double? value)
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
