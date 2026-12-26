namespace Haruspex.Scraper.Models;

/// <summary>
/// Canonical multi-sport event record matching shared/schemas/event_schema.json.
/// Strictly separates pre-event metadata/attributes from post-event outcomes/telemetry.
/// </summary>
public sealed class SportEvent
{
    public string EventId { get; set; } = string.Empty;
    public string Sport { get; set; } = string.Empty;
    public string? Competition { get; set; }
    public string? Season { get; set; }
    public string Venue { get; set; } = string.Empty;
    public DateTime Date { get; set; }
    public string? StartTime { get; set; }

    /// <summary>
    /// "completed" or "scheduled".
    /// </summary>
    public string Status { get; set; } = "completed";

    /// <summary>
    /// "participant_win", "match_3way", or "match_2way".
    /// </summary>
    public string OutcomeMode { get; set; } = "participant_win";

    public List<string> PossibleOutcomes { get; set; } = [];
    public string? WinningOutcome { get; set; }
    public Dictionary<string, double>? MarketOdds { get; set; }
    public Dictionary<string, string?> Metadata { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public List<Participant> Participants { get; set; } = [];
}
