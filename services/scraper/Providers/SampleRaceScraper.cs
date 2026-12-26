using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Built-in deterministic synthetic data provider that emits schema-compliant
/// race JSON without making any external network requests.
/// </summary>
public sealed class SampleRaceScraper : IRaceScraper
{
    private static readonly string[] DefaultTracks = ["Ascot", "Newmarket"];
    private static readonly string[] RaceTimes = ["14:00", "14:35"];
    private static readonly string[] SampleHorses =
    [
        "Northern Echo", "Silver Gale", "Highland Crown",
        "Velvet Thunder", "Copper Arrow", "Midnight Harbor"
    ];
    private static readonly string[] SampleJockeys =
    [
        "A. Vance", "L. Mercer", "C. Holloway",
        "J. Whitaker", "R. Sterling", "M. Aldridge"
    ];
    private static readonly string[] SampleTrainers =
    [
        "E. Beaumont", "H. Prescott", "S. Langford",
        "D. Thornton", "K. Ashworth", "P. Caldwell"
    ];
    private static readonly string[] SampleOdds = ["5/2", "7/2", "9/2", "6/1", "10/1", "16/1"];
    private static readonly string[] SampleForms = ["1-2-1", "2-1-3", "3-2-4", "1-4-2", "4-3-5", "5-6-3"];
    private static readonly string[] SampleWeights = ["9-6", "9-4", "9-2", "9-0", "8-12", "8-10"];

    private readonly ILogger _logger;

    public SampleRaceScraper(ILogger logger)
    {
        _logger = logger;
    }

    public string Name => "sample";
    public IReadOnlyList<string> Aliases => ["demo"];
    public string Description => "Generates deterministic synthetic race JSON matching shared/schemas/race_schema.json (no network requests).";

    public async Task ScrapeAsync(
        ScrapeRequest request,
        IRaceWriter writer,
        CancellationToken cancellationToken = default)
    {
        var tracks = request.Tracks.Count > 0 ? request.Tracks : DefaultTracks;
        _logger.LogInformation(
            "Generating sample races from {Start:yyyy-MM-dd} to {End:yyyy-MM-dd} for tracks: {Tracks}",
            request.StartDate,
            request.EndDate,
            string.Join(", ", tracks));

        var races = new List<Race>();
        for (var date = request.StartDate.Date; date <= request.EndDate.Date; date = date.AddDays(1))
        {
            foreach (var track in tracks)
            {
                for (var raceIndex = 0; raceIndex < RaceTimes.Length; raceIndex++)
                {
                    var rng = new Random(HashCode.Combine(date.Year, date.Month, date.Day, track, raceIndex));
                    var winnerIdx = rng.Next(SampleHorses.Length);

                    var runners = new List<Runner>();
                    var placeCounter = 2;
                    for (var i = 0; i < SampleHorses.Length; i++)
                    {
                        var isWinner = i == winnerIdx;
                        var position = isWinner ? 1 : placeCounter++;
                        runners.Add(new Runner
                        {
                            Name = SampleHorses[i],
                            Draw = i + 1,
                            Age = 3 + (i % 4),
                            Weight = SampleWeights[i],
                            Jockey = SampleJockeys[i],
                            Trainer = SampleTrainers[i],
                            OfficialRating = (85 + rng.Next(16)).ToString(),
                            Form = SampleForms[i],
                            SP = SampleOdds[i],
                            Result = position.ToString(),
                            Winner = isWinner,
                            DistanceBeaten = isWinner ? null : $"{position - 1}L",
                            Notes = isWinner ? "Led inside final furlong, ran on well" : "Tracked leaders, kept on",
                            Gear = i % 3 == 0 ? "Tongue Tie" : null,
                            GearRaw = i % 3 == 0 ? "t" : null,
                            Claim = i == 5 ? 3 : 0,
                            SectionalTimesByLabel = new Dictionary<string, double>
                            {
                                ["Start-5f"] = Math.Round(13.8 + i * 0.12, 2),
                                ["5f-3f"] = Math.Round(23.1 + i * 0.15, 2),
                                ["3f-Finish"] = Math.Round(35.4 + (isWinner ? -0.3 : i * 0.18), 2)
                            },
                            FormSum1 = 1 + (i % 4),
                            FormSum2 = 3 + i,
                            FormSum4 = 8 + i * 2,
                            FormSum8 = 18 + i * 3
                        });
                    }

                    var winner = runners[winnerIdx];
                    races.Add(new Race
                    {
                        Track = track,
                        Date = date,
                        RaceTime = RaceTimes[raceIndex],
                        ClassGrade = raceIndex == 0 ? "Class 2" : "Class 3",
                        RaceType = "Handicap",
                        AgeRange = "4YO plus",
                        PrizeMoney = raceIndex == 0 ? "£25,000" : "£15,000",
                        Start = "Stalls",
                        Distance = raceIndex == 0 ? "1m 2f" : "7f",
                        Going = "Good",
                        Weather = "Clear",
                        Wind = "Light",
                        Rainfall = "None",
                        DrawAdvantage = "Neutral",
                        Runners = runners,
                        Winner = winner
                    });
                }
            }
        }

        await writer.SaveAsync(races, request.OutputDirectory, cancellationToken);
        _logger.LogInformation("Sample generation complete: wrote {Count} races to {OutputDir}", races.Count, request.OutputDirectory);
    }
}
