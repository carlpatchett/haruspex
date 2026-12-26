namespace Haruspex.Scraper.Models;

/// <summary>
/// Canonical participant record matching shared/schemas/event_schema.json#/definitions/Participant.
/// </summary>
public sealed class Participant
{
    public string Name { get; set; } = string.Empty;
    public string Role { get; set; } = "runner";
    public int? Slot { get; set; }
    public string? MarketOddsRaw { get; set; }
    public double? MarketOddsDecimal { get; set; }
    public Dictionary<string, string?> Connections { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Strictly pre-event attributes known prior to event start.
    /// </summary>
    public Dictionary<string, object?> PreEventAttributes { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    public int? OutcomeRank { get; set; }
    public string? OutcomeStatus { get; set; }
    public bool? Won { get; set; }
    public double? Score { get; set; }

    /// <summary>
    /// Strictly post-event telemetry/commentary (notes, sectionals, shots, cards).
    /// Never consumed when computing current-event features.
    /// </summary>
    public Dictionary<string, object?> PostEventStats { get; set; } = new(StringComparer.OrdinalIgnoreCase);
}
