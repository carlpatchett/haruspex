using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Haruspex.Scraper.Providers;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Haruspex.Scraper.Tests;

public sealed class TennisCsvIngestorTests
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
            var candidate = Path.Combine(dir.FullName, "shared", "samples", "tennis_matches.csv");
            if (File.Exists(candidate))
                return candidate;
            dir = dir.Parent;
        }
        throw new FileNotFoundException("Could not locate shared/samples/tennis_matches.csv");
    }

    [Fact]
    public async Task IngestsTennisMatchesAsMatch2WayWithStrictPreVsPostSeparation()
    {
        var ingestor = new TennisCsvIngestor(NullLogger.Instance);
        var writer = new CapturingWriter();
        var request = new IngestRequest(
            Sport: "tennis",
            StartDate: null,
            EndDate: null,
            Venues: [],
            OutputDirectory: Path.GetTempPath(),
            InputPath: FindSampleCsv(),
            Headless: false,
            Options: new Dictionary<string, string>());

        await ingestor.IngestAsync(request, writer);

        Assert.Equal(240, writer.Events.Count);
        Assert.Equal(232, writer.Events.Count(e => e.Status == "completed"));
        Assert.Equal(8, writer.Events.Count(e => e.Status == "scheduled"));

        var completed = writer.Events.First(e => e.Status == "completed");
        Assert.Equal("tennis", completed.Sport);
        Assert.Equal("match_2way", completed.OutcomeMode);
        Assert.Equal(["home", "away"], completed.PossibleOutcomes);
        Assert.NotNull(completed.WinningOutcome);
        Assert.NotNull(completed.MarketOdds);
        Assert.True(completed.MarketOdds!.ContainsKey("home"));
        Assert.True(completed.MarketOdds!.ContainsKey("away"));
        Assert.True(completed.Metadata.ContainsKey("surface"));
        Assert.All(completed.Participants, p =>
        {
            Assert.Contains("ranking", p.PreEventAttributes.Keys);
            Assert.DoesNotContain("aces", p.PreEventAttributes.Keys);
            Assert.Contains("aces", p.PostEventStats.Keys);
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
}
