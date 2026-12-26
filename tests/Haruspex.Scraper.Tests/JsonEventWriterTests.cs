using System.Text.Json;
using Haruspex.Scraper.Models;
using Haruspex.Scraper.Storage;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Haruspex.Scraper.Tests;

public sealed class JsonEventWriterTests
{
    [Fact]
    public async Task SerializesCanonicalSnakeCaseEventJsonToSportDateVenuePath()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), $"haruspex_writer_{Guid.NewGuid():N}");
        try
        {
            var writer = new JsonEventWriter(NullLogger.Instance);
            var ev = new SportEvent
            {
                EventId = "football:2024-08-17:arsenal:arsenal_vs_wolves",
                Sport = "football",
                Competition = "E0",
                Venue = "Arsenal",
                Date = new DateTime(2024, 8, 17),
                StartTime = "15:00",
                Status = "completed",
                OutcomeMode = "match_3way",
                PossibleOutcomes = ["home", "draw", "away"],
                WinningOutcome = "home",
                MarketOdds = new Dictionary<string, double> { ["home"] = 1.35, ["draw"] = 5.0, ["away"] = 9.0 },
                Metadata = new Dictionary<string, string?> { ["division"] = "E0" },
                Participants =
                [
                    new Participant
                    {
                        Name = "Arsenal",
                        Role = "home",
                        Slot = 1,
                        Score = 2,
                        Won = true,
                        PreEventAttributes = new Dictionary<string, object?> { ["side"] = "home" },
                        PostEventStats = new Dictionary<string, object?> { ["shots"] = 15 }
                    },
                    new Participant
                    {
                        Name = "Wolves",
                        Role = "away",
                        Slot = 2,
                        Score = 0,
                        Won = false,
                        PreEventAttributes = new Dictionary<string, object?> { ["side"] = "away" },
                        PostEventStats = new Dictionary<string, object?> { ["shots"] = 6 }
                    }
                ]
            };

            await writer.SaveAsync([ev], tempDir);

            var files = Directory.GetFiles(tempDir, "*.json", SearchOption.AllDirectories);
            Assert.Single(files);
            Assert.Contains(Path.Combine("football", "2024-08-17", "Arsenal"), files[0]);

            var jsonText = await File.ReadAllTextAsync(files[0]);
            using var doc = JsonDocument.Parse(jsonText);
            var root = doc.RootElement;
            Assert.Equal("football:2024-08-17:arsenal:arsenal_vs_wolves", root.GetProperty("event_id").GetString());
            Assert.Equal("2024-08-17", root.GetProperty("date").GetString());
            Assert.Equal("match_3way", root.GetProperty("outcome_mode").GetString());
            Assert.True(root.GetProperty("participants")[0].TryGetProperty("pre_event_attributes", out _));
            Assert.True(root.GetProperty("participants")[0].TryGetProperty("post_event_stats", out _));
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }
}
