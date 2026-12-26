namespace Haruspex.Scraper.Models;

/// <summary>
/// Canonical race record matching shared/schemas/race_schema.json.
/// </summary>
public class Race
{
    /// <summary>
    /// The class or grade of the race, e.g. "Class 4", "Group 2", "Listed".
    /// </summary>
    public string? ClassGrade { get; set; }

    /// <summary>
    /// The type of the race, e.g. "Handicap", "Novice Stakes".
    /// </summary>
    public string? RaceType { get; set; }

    /// <summary>
    /// The age range for the race, e.g. "4YO plus", "3YO only".
    /// </summary>
    public string? AgeRange { get; set; }

    public string? PrizeMoney { get; set; }
    public string? Start { get; set; }
    public string? Track { get; set; }
    public DateTime Date { get; set; }
    public string? RaceTime { get; set; }
    public string? Distance { get; set; }
    public string? Going { get; set; }
    public string? Weather { get; set; }
    public string? Wind { get; set; }
    public string? Rainfall { get; set; }
    public string? DrawAdvantage { get; set; }
    public List<Runner> Runners { get; set; } = [];
    public Runner? Winner { get; set; }
}
