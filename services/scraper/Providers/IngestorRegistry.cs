using Haruspex.Scraper.Abstractions;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Discovers all concrete ISportIngestor implementations compiled into this assembly
/// (both built-in providers and any local drop-in providers under .scrapers/).
/// </summary>
public sealed class IngestorRegistry
{
    private readonly List<ISportIngestor> _ingestors = [];

    public IngestorRegistry(ILoggerFactory loggerFactory)
    {
        var interfaceType = typeof(ISportIngestor);
        var types = typeof(IngestorRegistry).Assembly
            .GetTypes()
            .Where(t => !t.IsAbstract && !t.IsInterface && interfaceType.IsAssignableFrom(t))
            .OrderBy(t => t.Name, StringComparer.OrdinalIgnoreCase);

        foreach (var type in types)
        {
            var instance = Instantiate(type, loggerFactory);
            if (instance != null)
            {
                _ingestors.Add(instance);
            }
        }
    }

    public IReadOnlyList<ISportIngestor> All => _ingestors;

    public IReadOnlyList<ISportIngestor> BySport(string sport)
    {
        if (string.IsNullOrWhiteSpace(sport))
            return _ingestors;

        return _ingestors
            .Where(s => string.Equals(s.Sport, sport, StringComparison.OrdinalIgnoreCase))
            .ToList();
    }

    public ISportIngestor? Resolve(string nameOrAlias, string? sport = null)
    {
        if (string.IsNullOrWhiteSpace(nameOrAlias))
            return null;

        IEnumerable<ISportIngestor> candidates = string.IsNullOrWhiteSpace(sport)
            ? _ingestors
            : BySport(sport);

        return candidates.FirstOrDefault(s =>
            string.Equals(s.Name, nameOrAlias, StringComparison.OrdinalIgnoreCase) ||
            s.Aliases.Any(a => string.Equals(a, nameOrAlias, StringComparison.OrdinalIgnoreCase)));
    }

    private static ISportIngestor? Instantiate(Type type, ILoggerFactory loggerFactory)
    {
        var loggerFactoryCtor = type.GetConstructor([typeof(ILoggerFactory)]);
        if (loggerFactoryCtor != null)
            return (ISportIngestor)loggerFactoryCtor.Invoke([loggerFactory]);

        var loggerCtor = type.GetConstructor([typeof(ILogger)]);
        if (loggerCtor != null)
            return (ISportIngestor)loggerCtor.Invoke([loggerFactory.CreateLogger(type.FullName ?? type.Name)]);

        var defaultCtor = type.GetConstructor(Type.EmptyTypes);
        if (defaultCtor != null)
            return (ISportIngestor)defaultCtor.Invoke(null);

        return null;
    }
}
