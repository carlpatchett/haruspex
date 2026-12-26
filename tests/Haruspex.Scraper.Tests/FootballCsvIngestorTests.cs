using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Haruspex.Scraper.Providers;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Haruspex.Scraper.Tests;

public sealed class FootballCsvIngestorTests
{
    private sealed class CapturingWriter : IEventWriter
    {
        public List<SportEvent> Events { get; } = [];

        public Task SaveAsync(IEnumerable<SportEvent> events, string outputDir, CancellationToken cancellationToken = default)
        {
            Events.AddRange(events);
            return Task.CompletedTask;
        }
    }

    private static string FindSampleCsv()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            var candidate = Path.Combine(dir.FullName, "shared", "samples", "football_matches.csv");
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
        throw new FileNotFoundException("Could not locate shared/samples/football_matches.csv");
    }

    [Fact]
    public async Task IngestsAllRowsWhenNoDateFilterIsProvided()
    {
        var ingestor = new FootballCsvIngestor(NullLogger.Instance);
        var writer = new CapturingWriter();
        var request = new IngestRequest(
            Sport: "football",
            StartDate: null,
            EndDate: null,
            Venues: [],
            OutputDirectory: Path.GetTempPath(),
            InputPath: FindSampleCsv(),
            Headless: false,
            Options: new Dictionary<string, string>());

        await ingestor.IngestAsync(request, writer);

        Assert.Equal(390, writer.Events.Count);
        Assert.Equal(380, writer.Events.Count(e => e.Status == "completed"));
        Assert.Equal(10, writer.Events.Count(e => e.Status == "scheduled"));

        var completed = writer.Events.First(e => e.Status == "completed");
        Assert.Equal("football", completed.Sport);
        Assert.Equal("match_3way", completed.OutcomeMode);
        Assert.Equal(["home", "draw", "away"], completed.PossibleOutcomes);
        Assert.NotNull(completed.WinningOutcome);
        Assert.NotNull(completed.MarketOdds);
        Assert.True(completed.MarketOdds!.ContainsKey("home"));
        Assert.True(completed.MarketOdds!.ContainsKey("draw"));
        Assert.True(completed.MarketOdds!.ContainsKey("away"));
        Assert.All(completed.Participants, p =>
        {
            Assert.Contains("shots", p.PostEventStats.Keys);
            Assert.DoesNotContain("shots", p.PreEventAttributes.Keys);
        });

        var scheduled = writer.Events.First(e => e.Status == "scheduled");
        Assert.Null(scheduled.WinningOutcome);
        Assert.All(scheduled.Participants, p =>
        {
            Assert.Null(p.Score);
            Assert.Null(p.Won);
            Assert.Empty(p.PostEventStats);
        });
    }

    [Fact]
    public async Task FiltersByDateRangeAndSupportsMultipleDateFormats()
    {
        var tempCsv = Path.Combine(Path.GetTempPath(), $"haruspex_fb_{Guid.NewGuid():N}.csv");
        try
        {
            await File.WriteAllTextAsync(tempCsv, string.Join(Environment.NewLine,
                "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A",
                "E0,17/08/2024,15:00,Arsenal,Wolves,2,0,H,1.30,5.25,9.50",
                "E0,24/08/24,15:00,Chelsea,Fulham,1,1,D,1.75,3.80,4.50",
                "E0,2024-09-01,16:30,Liverpool,Everton,3,1,H,1.40,4.75,7.00"));

            var ingestor = new FootballCsvIngestor(NullLogger.Instance);
            var writer = new CapturingWriter();
            var request = new IngestRequest(
                Sport: "football",
                StartDate: new DateTime(2024, 8, 20),
                EndDate: new DateTime(2024, 9, 5),
                Venues: [],
                OutputDirectory: Path.GetTempPath(),
                InputPath: tempCsv,
                Headless: false,
                Options: new Dictionary<string, string>());

            await ingestor.IngestAsync(request, writer);

            Assert.Equal(2, writer.Events.Count);
            Assert.Contains(writer.Events, e => e.WinningOutcome == "draw" && e.Date == new DateTime(2024, 8, 24));
            Assert.Contains(writer.Events, e => e.WinningOutcome == "home" && e.Date == new DateTime(2024, 9, 1));
        }
        finally
        {
            if (File.Exists(tempCsv)) File.Delete(tempCsv);
        }
    }
}
