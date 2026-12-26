# Build from monorepo root: docker build -f services/scraper/Dockerfile .
FROM mcr.microsoft.com/dotnet/sdk:10.0 AS build
WORKDIR /src

# Restore dependencies
COPY services/scraper/Haruspex.Scraper.csproj services/scraper/
RUN dotnet restore services/scraper/Haruspex.Scraper.csproj

# Copy tracked scraper host and optional local .scrapers/ directory
COPY services/scraper/ services/scraper/
COPY .scrapers/ .scrapers/

# Publish
RUN dotnet publish services/scraper/Haruspex.Scraper.csproj -c Release -o /app/publish --no-restore

FROM mcr.microsoft.com/dotnet/runtime:10.0
WORKDIR /app

COPY --from=build /app/publish .
COPY shared/samples/ /app/shared/samples/
RUN mkdir -p /data/raw

ENV OUTPUT_DIR=/data/raw
ENV SCRAPER_PROVIDER=sample-racing
ENV LOG_LEVEL=Information

ENTRYPOINT ["dotnet", "Haruspex.Scraper.dll"]
