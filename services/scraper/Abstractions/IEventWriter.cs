using Haruspex.Scraper.Models;

namespace Haruspex.Scraper.Abstractions;

public interface IEventWriter
{
    Task SaveAsync(
        IEnumerable<SportEvent> events,
        string outputDir,
        CancellationToken cancellationToken = default);
}
