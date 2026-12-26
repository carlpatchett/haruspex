using Haruspex.Scraper.Providers;
using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Haruspex.Scraper.Tests;

public sealed class IngestorRegistryTests
{
    [Fact]
    public void DiscoversBuiltInMultiSportProviders()
    {
        var registry = new IngestorRegistry(NullLoggerFactory.Instance);

        Assert.NotNull(registry.Resolve("sample-racing"));
        Assert.NotNull(registry.Resolve("sample"));
        Assert.NotNull(registry.Resolve("demo"));
        Assert.NotNull(registry.Resolve("football-csv"));
        Assert.NotNull(registry.Resolve("football"));
        Assert.NotNull(registry.Resolve("sample-football"));
        Assert.NotNull(registry.Resolve("tennis-csv"));
        Assert.NotNull(registry.Resolve("tennis"));
        Assert.NotNull(registry.Resolve("atp-csv"));
    }

    [Fact]
    public void FiltersProvidersBySport()
    {
        var registry = new IngestorRegistry(NullLoggerFactory.Instance);

        var racing = registry.BySport("horse_racing");
        var football = registry.BySport("football");
        var tennis = registry.BySport("tennis");

        Assert.Contains(racing, p => p.Name == "sample-racing");
        Assert.Contains(football, p => p.Name == "football-csv");
        Assert.Contains(tennis, p => p.Name == "tennis-csv");
        Assert.DoesNotContain(football, p => p.Name == "sample-racing");
        Assert.DoesNotContain(tennis, p => p.Name == "football-csv");
    }
}
