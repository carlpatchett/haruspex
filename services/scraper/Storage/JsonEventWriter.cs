using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Haruspex.Scraper.Abstractions;
using Haruspex.Scraper.Models;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Storage;

public sealed partial class JsonEventWriter : IEventWriter
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        Converters = { new IsoDateOnlyConverter() }
    };

    private readonly ILogger _logger;

    public JsonEventWriter(ILogger logger)
    {
        _logger = logger;
    }

    public async Task SaveAsync(
        IEnumerable<SportEvent> events,
        string outputDir,
        CancellationToken cancellationToken = default)
    {
        foreach (var ev in events)
        {
            cancellationToken.ThrowIfCancellationRequested();

            try
            {
                var sportFolder = SanitizePathSegment(string.IsNullOrWhiteSpace(ev.Sport) ? "unknown" : ev.Sport);
                var dateFolder = ev.Date.ToString("yyyy-MM-dd");
                var venueFolder = SanitizePathSegment(string.IsNullOrWhiteSpace(ev.Venue) ? "Unknown" : ev.Venue);
                var outDir = Path.Combine(outputDir, sportFolder, dateFolder, venueFolder);
                Directory.CreateDirectory(outDir);

                var rawSlug = string.IsNullOrWhiteSpace(ev.EventId)
                    ? (string.IsNullOrWhiteSpace(ev.StartTime) ? Guid.NewGuid().ToString("N")[..8] : ev.StartTime)
                    : ev.EventId.Split(':').Last();
                var fileSlug = SanitizePathSegment(rawSlug);
                var outFile = Path.Combine(outDir, $"{fileSlug}.json");

                var json = JsonSerializer.Serialize(ev, SerializerOptions);
                await File.WriteAllTextAsync(outFile, json, cancellationToken);
                _logger.LogDebug("Saved event {EventId} to {OutputFile}", ev.EventId, outFile);
            }
            catch (Exception ex)
            {
                _logger.LogError(
                    ex,
                    "Failed to save event {EventId} ({Sport} {Venue} {Date:yyyy-MM-dd})",
                    ev.EventId,
                    ev.Sport,
                    ev.Venue,
                    ev.Date);
            }
        }
    }

    private static string SanitizePathSegment(string raw)
    {
        var trimmed = raw.Trim();
        var cleaned = InvalidSegmentChars().Replace(trimmed, "_");
        return string.IsNullOrWhiteSpace(cleaned) ? "unknown" : cleaned;
    }

    [GeneratedRegex(@"[^A-Za-z0-9._-]+")]
    private static partial Regex InvalidSegmentChars();

    private sealed class IsoDateOnlyConverter : JsonConverter<DateTime>
    {
        public override DateTime Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
            => DateTime.Parse(reader.GetString() ?? string.Empty);

        public override void Write(Utf8JsonWriter writer, DateTime value, JsonSerializerOptions options)
            => writer.WriteStringValue(value.ToString("yyyy-MM-dd"));
    }
}
