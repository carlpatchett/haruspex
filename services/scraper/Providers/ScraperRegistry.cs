using System.Reflection;
using Haruspex.Scraper.Abstractions;
using Microsoft.Extensions.Logging;

namespace Haruspex.Scraper.Providers;

/// <summary>
/// Discovers all concrete IRaceScraper implementations compiled into this assembly
/// (both built-in providers and any local drop-in providers under .scrapers/).
/// </summary>
public sealed class ScraperRegistry
{
    private readonly List<IRaceScraper> _scrapers = [];

    public ScraperRegistry(ILoggerFactory loggerFactory)
    {
        var scraperInterface = typeof(IRaceScraper);
        var types = typeof(ScraperRegistry).Assembly
            .GetTypes()
            .Where(t => !t.IsAbstract && !t.IsInterface && scraperInterface.IsAssignableFrom(t))
            .OrderBy(t => t.Name, StringComparer.OrdinalIgnoreCase);

        foreach (var type in types)
        {
            var instance = Instantiate(type, loggerFactory);
            if (instance != null)
            {
                _scrapers.Add(instance);
            }
        }
    }

    public IReadOnlyList<IRaceScraper> All => _scrapers;

    public IRaceScraper? Resolve(string nameOrAlias)
    {
        if (string.IsNullOrWhiteSpace(nameOrAlias))
            return null;

        return _scrapers.FirstOrDefault(s =>
            string.Equals(s.Name, nameOrAlias, StringComparison.OrdinalIgnoreCase) ||
            s.Aliases.Any(a => string.Equals(a, nameOrAlias, StringComparison.OrdinalIgnoreCase)));
    }

    private static IRaceScraper? Instantiate(Type type, ILoggerFactory loggerFactory)
    {
        var loggerFactoryCtor = type.GetConstructor([typeof(ILoggerFactory)]);
        if (loggerFactoryCtor != null)
            return (IRaceScraper)loggerFactoryCtor.Invoke([loggerFactory]);

        var loggerCtor = type.GetConstructor([typeof(ILogger)]);
        if (loggerCtor != null)
            return (IRaceScraper)loggerCtor.Invoke([loggerFactory.CreateLogger(type.FullName ?? type.Name)]);

        var defaultCtor = type.GetConstructor(Type.EmptyTypes);
        if (defaultCtor != null)
            return (IRaceScraper)defaultCtor.Invoke(null);

        return null;
    }
}
