using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Built-in deterministic synthetic horse racing provider that emits schema-compliant
/// multi-day SportEvent JSON without making external network requests.
/// </summary>
public sealed class SampleHorseRacingIngestor : ISportIngestor
{
    private static readonly string[] DefaultVenues = ["Ascot", "Newmarket", "York"];
    private static readonly string[] RaceTimes = ["14:00", "14:35"];
    private static readonly string[] Distances = ["6f", "1m", "1m 2f"];
    private static readonly string[] Goings = ["Good", "Good to Soft", "Soft"];
    private static readonly string[] Classes = ["Class 2", "Class 3", "Class 4"];

    private static readonly (string Name, double Skill, string PrefGoing, string PrefDist, string StyleNote)[] HorsePool =
    [
        ("Northern Echo", 1.25, "Good", "1m 2f", "Led inside final furlong, ran on well"),
        ("Silver Gale", 1.15, "Good to Soft", "1m", "Prominent throughout, travelled well"),
        ("Highland Crown", 1.05, "Soft", "1m 2f", "Held up in rear, headway late, finished well"),
        ("Velvet Thunder", 0.95, "Good", "6f", "Made all, kept on strongly"),
        ("Copper Arrow", 0.90, "Good to Soft", "1m 2f", "Tracked leaders, stayed on"),
        ("Midnight Harbor", 0.80, "Soft", "1m", "Held up, hampered 2f out, ran on"),
        ("Golden Sovereign", 1.18, "Good", "1m", "Always prominent, smooth progress"),
        ("Emerald Spire", 1.02, "Soft", "6f", "Tracked leaders, clear run, stayed on"),
        ("Iron Monarch", 0.88, "Good to Soft", "1m 2f", "Raced wide, kept on one pace"),
        ("Amber Tempest", 0.96, "Good", "6f", "Prominent, ran on well"),
        ("Celtic Horizon", 0.85, "Soft", "1m", "Towards rear, strong finish"),
        ("Obsidian Star", 1.10, "Good to Soft", "1m 2f", "Tracked leaders, travelled strongly"),
        ("Crimson Falcon", 0.78, "Good", "6f", "Held up, checked 1f out"),
        ("Sapphire Crest", 0.92, "Soft", "1m 2f", "Prominent, kept on"),
        ("Thistle Runner", 0.74, "Good", "1m", "Towards rear, one pace"),
        ("Bramble Knight", 0.82, "Good to Soft", "6f", "Led early, weakened final furlong"),
        ("Harbor Sentinel", 1.00, "Good", "1m 2f", "Tracked leaders, ran on"),
        ("Stormy Regent", 0.86, "Soft", "1m", "Held up, headway late")
    ];

    private static readonly string[] Jockeys =
    [
        "A. Vance", "L. Mercer", "C. Holloway", "J. Whitaker",
        "R. Sterling", "M. Aldridge", "T. Kingsley", "E. Shaw"
    ];

    private static readonly string[] Trainers =
    [
        "E. Beaumont", "H. Prescott", "S. Langford", "D. Thornton",
        "K. Ashworth", "P. Caldwell", "G. Fairfax", "W. Bellamy"
    ];

    private readonly ILogger _logger;

    public SampleHorseRacingIngestor(ILogger logger)
    {
        _logger = logger;
    }

    public string Name => "sample-racing";
    public string Sport => "horse_racing";
    public IReadOnlyList<string> Aliases => ["sample", "demo", "demo-racing"];
    public string Description => "Generates deterministic synthetic horse racing SportEvent JSON matching shared/schemas/event_schema.json.";

    public async Task IngestAsync(
        IngestRequest request,
        IEventWriter writer,
        CancellationToken cancellationToken = default)
    {
        var startDate = (request.StartDate ?? new DateTime(2025, 10, 1)).Date;
        var endDate = (request.EndDate ?? startDate.AddDays(19)).Date;
        var venues = request.Venues.Count > 0 ? request.Venues : DefaultVenues;
        var includeUpcoming = request.Options.TryGetValue("include_upcoming", out var upcomingRaw) &&
                              (upcomingRaw.Equals("true", StringComparison.OrdinalIgnoreCase) || upcomingRaw == "1");

        _logger.LogInformation(
            "Generating sample horse racing events from {Start:yyyy-MM-dd} to {End:yyyy-MM-dd} for venues: {Venues} (includeUpcoming={Upcoming})",
            startDate,
            endDate,
            string.Join(", ", venues),
            includeUpcoming);

        var events = new List<SportEvent>();
        for (var date = startDate; date <= endDate; date = date.AddDays(1))
        {
            var isScheduledDay = includeUpcoming && date == endDate;
            foreach (var venue in venues)
            {
                for (var raceIndex = 0; raceIndex < RaceTimes.Length; raceIndex++)
                {
                    var seed = HashCode.Combine(date.Year, date.Month, date.Day, venue, raceIndex);
                    var rng = new Random(seed);
                    var distance = Distances[(date.Day + raceIndex) % Distances.Length];
                    var going = Goings[(date.Day + venue.Length) % Goings.Length];
                    var classGrade = Classes[(raceIndex + date.Day) % Classes.Length];
                    var prizeMoney = classGrade switch
                    {
                        "Class 2" => "£25,000",
                        "Class 3" => "£15,000",
                        _ => "£10,000"
                    };

                    // Pick 8 distinct horses deterministically
                    var selected = HorsePool
                        .OrderBy(_ => rng.Next())
                        .Take(8)
                        .ToList();

                    // Compute latent performance scores for realistic odds + outcome correlation
                    var scores = new double[selected.Count];
                    var ratings = new int[selected.Count];
                    for (var i = 0; i < selected.Count; i++)
                    {
                        var h = selected[i];
                        var prefBonus = (h.PrefGoing == going ? 0.15 : 0.0) + (h.PrefDist == distance ? 0.12 : 0.0);
                        ratings[i] = (int)Math.Round(72 + h.Skill * 22 + rng.Next(-4, 5));
                        scores[i] = h.Skill + prefBonus + (rng.NextDouble() * 0.55);
                    }

                    // Market probabilities from latent skill + noise
                    var expWeights = selected
                        .Select((h, idx) => Math.Exp((h.Skill + (ratings[idx] - 90) * 0.025) * 1.4))
                        .ToArray();
                    var sumWeights = expWeights.Sum();

                    // Finishing order (descending by realized score)
                    var finishOrder = Enumerable.Range(0, selected.Count)
                        .OrderByDescending(i => scores[i])
                        .ToList();
                    var rankByIndex = new int[selected.Count];
                    for (var r = 0; r < finishOrder.Count; r++)
                    {
                        rankByIndex[finishOrder[r]] = r + 1;
                    }

                    var raceTime = RaceTimes[raceIndex];
                    var venueSlug = venue.Trim().ToLowerInvariant().Replace(' ', '_');
                    var eventId = $"horse_racing:{date:yyyy-MM-dd}:{venueSlug}:{raceTime}";

                    var participants = new List<Participant>(selected.Count);
                    var marketOdds = new Dictionary<string, double>();
                    string? winnerName = null;

                    for (var i = 0; i < selected.Count; i++)
                    {
                        var h = selected[i];
                        var impliedProb = expWeights[i] / sumWeights;
                        var decimalOdds = Math.Round(Math.Max(1.35, 1.0 / (impliedProb * 1.12)), 2);
                        var rank = rankByIndex[i];
                        var isWinner = rank == 1;
                        if (isWinner && !isScheduledDay)
                        {
                            winnerName = h.Name;
                        }

                        marketOdds[h.Name] = decimalOdds;

                        var jockey = Jockeys[(i + date.Day) % Jockeys.Length];
                        var trainer = Trainers[(i + raceIndex) % Trainers.Length];
                        var weightStones = 8 + (ratings[i] >= 92 ? 1 : 0);
                        var weightLbs = 4 + (i % 10);

                        var preAttrs = new Dictionary<string, object?>
                        {
                            ["age"] = 3 + (i % 5),
                            ["weight"] = $"{weightStones}-{weightLbs}",
                            ["official_rating"] = ratings[i].ToString(),
                            ["form"] = $"{1 + (i % 4)}-{1 + ((i + 1) % 5)}-{1 + ((i + 2) % 6)}",
                            ["gear"] = i % 3 == 0 ? "Tongue Tie" : (i % 4 == 0 ? "Blinkers" : null),
                            ["gear_raw"] = i % 3 == 0 ? "t" : (i % 4 == 0 ? "b" : null),
                            ["claim"] = i == 7 ? 3 : 0,
                            ["form_sum1"] = 1 + (i % 4),
                            ["form_sum2"] = 3 + (i % 5),
                            ["form_sum4"] = 7 + i,
                            ["form_sum8"] = 16 + i * 2
                        };

                        var postStats = new Dictionary<string, object?>();
                        if (!isScheduledDay)
                        {
                            postStats["distance_beaten"] = isWinner ? null : $"{Math.Round((rank - 1) * 1.25, 2)}";
                            postStats["notes"] = h.StyleNote;
                            postStats["sectional_times"] = new Dictionary<string, double>
                            {
                                ["Start-5f"] = Math.Round(13.7 + rank * 0.08, 2),
                                ["5f-3f"] = Math.Round(23.0 + rank * 0.11, 2),
                                ["3f-Finish"] = Math.Round(35.2 + (isWinner ? -0.35 : rank * 0.14), 2)
                            };
                        }

                        participants.Add(new Participant
                        {
                            Name = h.Name,
                            Role = "runner",
                            Slot = i + 1,
                            MarketOddsRaw = decimalOdds.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture),
                            MarketOddsDecimal = decimalOdds,
                            Connections = new Dictionary<string, string?>
                            {
                                ["jockey"] = jockey,
                                ["trainer"] = trainer
                            },
                            PreEventAttributes = preAttrs,
                            OutcomeRank = isScheduledDay ? null : rank,
                            OutcomeStatus = isScheduledDay ? null : rank.ToString(),
                            Won = isScheduledDay ? null : isWinner,
                            Score = null,
                            PostEventStats = postStats
                        });
                    }

                    events.Add(new SportEvent
                    {
                        EventId = eventId,
                        Sport = Sport,
                        Competition = "UK Flat",
                        Season = date.Year.ToString(),
                        Venue = venue,
                        Date = date,
                        StartTime = raceTime,
                        Status = isScheduledDay ? "scheduled" : "completed",
                        OutcomeMode = "participant_win",
                        PossibleOutcomes = participants.Select(p => p.Name).ToList(),
                        WinningOutcome = winnerName,
                        MarketOdds = marketOdds,
                        Metadata = new Dictionary<string, string?>
                        {
                            ["distance"] = distance,
                            ["going"] = going,
                            ["class_grade"] = classGrade,
                            ["race_type"] = "Handicap",
                            ["age_range"] = "4YO plus",
                            ["prize_money"] = prizeMoney,
                            ["start_type"] = "Stalls",
                            ["weather"] = "Clear",
                            ["wind"] = "Light",
                            ["rainfall"] = "None",
                            ["draw_advantage"] = "Neutral"
                        },
                        Participants = participants
                    });
                }
            }
        }

        await writer.SaveAsync(events, request.OutputDirectory, cancellationToken);
        _logger.LogInformation("Sample horse racing generation complete: wrote {Count} events to {OutputDir}", events.Count, request.OutputDirectory);
    }
}
