using System.Text.Json;
using System.Text.Json.Serialization;
using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Storage;

public sealed class JsonRaceWriter : IRaceWriter
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        Converters = { new IsoDateOnlyConverter() }
    };

    private readonly ILogger _logger;

    public JsonRaceWriter(ILogger logger)
    {
        _logger = logger;
    }

    public async Task SaveAsync(
        IEnumerable<Race> races,
        string outputDir,
        CancellationToken cancellationToken = default)
    {
        foreach (var race in races)
        {
            cancellationToken.ThrowIfCancellationRequested();

            try
            {
                var dateFolder = race.Date.ToString("yyyy-MM-dd");
                var trackFolder = string.IsNullOrWhiteSpace(race.Track) ? "Unknown" : race.Track.Trim();
                var outDir = Path.Combine(outputDir, dateFolder, trackFolder);
                Directory.CreateDirectory(outDir);

                var safeTime = string.IsNullOrWhiteSpace(race.RaceTime)
                    ? "unknown"
                    : race.RaceTime.Trim();
                var outFile = Path.Combine(outDir, $"{safeTime}.json");

                var json = JsonSerializer.Serialize(race, SerializerOptions);
                await File.WriteAllTextAsync(outFile, json, cancellationToken);
                _logger.LogInformation("Saved race to {OutputFile}", outFile);
            }
            catch (Exception ex)
            {
                _logger.LogError(
                    ex,
                    "Failed to save race {Track} {Date:yyyy-MM-dd} {RaceTime}",
                    race.Track,
                    race.Date,
                    race.RaceTime);
            }
        }
    }

    private sealed class IsoDateOnlyConverter : JsonConverter<DateTime>
    {
        public override DateTime Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
            => DateTime.Parse(reader.GetString() ?? string.Empty);

        public override void Write(Utf8JsonWriter writer, DateTime value, JsonSerializerOptions options)
            => writer.WriteStringValue(value.ToString("yyyy-MM-dd"));
    }
}
