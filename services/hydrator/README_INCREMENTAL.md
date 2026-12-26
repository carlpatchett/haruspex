# Incremental Hydration & Sync Workflow

This document explains the new incremental workflow that only processes new data.

## Daily Workflow

Run this command every day to get the latest races:

```bash
cd services/hydrator
./daily_update.sh
```

This will:
1. Scrape today's races
2. Hydrate only the new (unhydrated) files
3. Update local DuckDB with new data using INSERT OR REPLACE
4. Sync only new rows to MotherDuck

## Manual Steps

### 1. Hydrate Only New Files

```bash
cd services/hydrator
source venv/bin/activate
python3 hydrate_incremental.py
```

This checks which files in `../../data/raw` haven't been hydrated yet and only processes those.

### 2. Update Local DuckDB

```bash
HYDRATED_GLOB="output_hydrated/**/*.json" DUCKDB_PATH="hydrated_races.duckdb" python3 hydrate_to_duckdb_v2.py
```

This uses `INSERT OR REPLACE` so it only adds new rows or updates existing ones (based on `result_id` primary key).

### 3. Incremental Sync to MotherDuck

```bash
python3 sync_incremental.py hydrated_races.duckdb md:horse_racing
```

This:
- Compares local vs MotherDuck by `result_id`
- Only syncs rows that don't exist in MotherDuck yet
- Much faster than full sync!

## Checking Status

### Check if hydration/sync is done:
```bash
ls -lh hydrated_races.duckdb*
```
When the `.wal` file disappears or stops updating, the process is complete.

### Check what needs hydration:
```bash
python3 hydrate_incremental.py
```
This will show you how many files are already hydrated vs need hydration (without actually running the hydration).

## How It Prevents Data Loss

The key fixes:
1. **Incremental hydration** - Only processes files that don't have output files yet
2. **INSERT OR REPLACE** - Never drops the table, only adds/updates rows
3. **result_id primary key** - Ensures each race result is unique (track + date + race_time + horse_name)
4. **Incremental sync** - Only syncs rows that don't exist in MotherDuck yet

This means you can run the daily workflow on any machine and it will:
- ✅ Add new data
- ✅ Update changed data
- ❌ Never delete existing data
- ❌ Never overwrite the entire database

