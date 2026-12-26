using Haruspex.Scraper.Models;

namespace Haruspex.Scraper.Abstractions;

public interface IRaceWriter
{
    Task SaveAsync(
        IEnumerable<Race> races,
        string outputDir,
        CancellationToken cancellationToken = default);
}
