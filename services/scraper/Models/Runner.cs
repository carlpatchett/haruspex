namespace Haruspex.Scraper.Models;

/// <summary>
/// Canonical runner record matching shared/schemas/race_schema.json.
/// </summary>
public class Runner
{
    /// <summary>
    /// Mapping of section label (e.g. "Start-5f") to sectional time in seconds.
    /// </summary>
    public Dictionary<string, double>? SectionalTimesByLabel { get; set; }

    /// <summary>
    /// Post-race or in-running notes about the horse's performance.
    /// </summary>
    public string? Notes { get; set; }

    /// <summary>
    /// Normalized equipment/gear worn by the horse, e.g. "Tongue Tie, Hood".
    /// </summary>
    public string? Gear { get; set; }

    /// <summary>
    /// Raw gear code string from source data, e.g. "t t1 h".
    /// </summary>
    public string? GearRaw { get; set; }

    public int? Age { get; set; }
    public string? Weight { get; set; }
    public string? DistanceBeaten { get; set; }

    /// <summary>
    /// Jockey's weight claim in pounds, if applicable.
    /// </summary>
    public int? Claim { get; set; }

    public string? Name { get; set; }
    public string? OfficialRating { get; set; }
    public string? Form { get; set; }
    public string? Jockey { get; set; }
    public string? Trainer { get; set; }
    public string? Result { get; set; }
    public bool Winner { get; set; }
    public int? Draw { get; set; }

    /// <summary>
    /// Starting Price odds, e.g. "5/2" or "11/4F".
    /// </summary>
    public string? SP { get; set; }

    public int? FormSum1 { get; set; }
    public int? FormSum2 { get; set; }
    public int? FormSum4 { get; set; }
    public int? FormSum8 { get; set; }
}
