#!/bin/bash
set -e  # Exit on error

echo "🏇 Daily Horse Racing Data Update"
echo "=================================="
echo

# Step 1: Scrape today's races
echo "📥 Step 1: Scraping today's races..."
cd ../scraper
dotnet run --project Haruspex.Scraper.csproj -- --start-date "$(date +%Y-%m-%d)" --end-date "$(date +%Y-%m-%d)"
echo

# Step 2: Hydrate only new data
echo "🔧 Step 2: Hydrating new data..."
cd ../hydrator
source venv/bin/activate
python3 hydrate_incremental.py
echo

# Step 3: Update local DuckDB (only new rows)
echo "💾 Step 3: Updating local DuckDB..."
HYDRATED_GLOB="output_hydrated/**/*.json" DUCKDB_PATH="hydrated_races.duckdb" python3 hydrate_to_duckdb_v2.py
echo

# Step 4: Incremental sync to MotherDuck
echo "☁️  Step 4: Syncing to MotherDuck..."
python3 sync_incremental.py hydrated_races.duckdb md:horse_racing
echo

echo "✅ Daily update complete!"

