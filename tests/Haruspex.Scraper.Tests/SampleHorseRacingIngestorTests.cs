using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Haruspex.Scraper.Providers;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Haruspex.Scraper.Tests;

public sealed class SampleHorseRacingIngestorTests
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

    [Fact]
    public async Task SeparatesPreEventAttributesFromPostEventStats()
    {
        var ingestor = new SampleHorseRacingIngestor(NullLogger.Instance);
        var writer = new CapturingWriter();
        var request = new IngestRequest(
            Sport: "horse_racing",
            StartDate: new DateTime(2025, 10, 1),
            EndDate: new DateTime(2025, 10, 3),
            Venues: ["Ascot", "Newmarket"],
            OutputDirectory: Path.GetTempPath(),
            InputPath: null,
            Headless: false,
            Options: new Dictionary<string, string>());

        await ingestor.IngestAsync(request, writer);

        Assert.NotEmpty(writer.Events);
        Assert.All(writer.Events, ev =>
        {
            Assert.Equal("horse_racing", ev.Sport);
            Assert.Equal("participant_win", ev.OutcomeMode);
            Assert.Equal("completed", ev.Status);
            Assert.NotNull(ev.WinningOutcome);
            Assert.Contains("going", ev.Metadata.Keys);
            Assert.Contains("distance", ev.Metadata.Keys);
            Assert.Contains("class_grade", ev.Metadata.Keys);

            foreach (var p in ev.Participants)
            {
                Assert.DoesNotContain("notes", p.PreEventAttributes.Keys);
                Assert.DoesNotContain("distance_beaten", p.PreEventAttributes.Keys);
                Assert.DoesNotContain("sectional_times", p.PreEventAttributes.Keys);
                Assert.Contains("notes", p.PostEventStats.Keys);
                Assert.Contains("sectional_times", p.PostEventStats.Keys);
            }
        });
    }

    [Fact]
    public async Task IncludeUpcomingOptionEmitsScheduledLastDayWithoutOutcomes()
    {
        var ingestor = new SampleHorseRacingIngestor(NullLogger.Instance);
        var writer = new CapturingWriter();
        var request = new IngestRequest(
            Sport: "horse_racing",
            StartDate: new DateTime(2025, 10, 1),
            EndDate: new DateTime(2025, 10, 3),
            Venues: ["Ascot"],
            OutputDirectory: Path.GetTempPath(),
            InputPath: null,
            Headless: false,
            Options: new Dictionary<string, string> { ["include_upcoming"] = "true" });

        await ingestor.IngestAsync(request, writer);

        var scheduled = writer.Events.Where(e => e.Status == "scheduled").ToList();
        Assert.NotEmpty(scheduled);
        Assert.All(scheduled, ev =>
        {
            Assert.Equal(new DateTime(2025, 10, 3), ev.Date.Date);
            Assert.Null(ev.WinningOutcome);
            Assert.All(ev.Participants, p =>
            {
                Assert.Null(p.Won);
                Assert.Null(p.OutcomeRank);
                Assert.Empty(p.PostEventStats);
            });
        });
    }
}
