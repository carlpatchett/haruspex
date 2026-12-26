# Horse Hydrator

Data enrichment service for horse racing data. Hydrates scraped race data with calculated features and stores in DuckDB. Part of the Haruspex microservices platform.

## Features

- Enriches scraped race JSON with **120+ calculated features**
- Temporal feature engineering (days since last run, form trends, layoff analysis)
- Trainer/jockey statistics and strike rates (multiple time windows)
- Sectional timing analysis (pace, acceleration, running style)
- Head-to-head records between horses
- Course/distance/going winner indicators and performance patterns
- Market features (SP rank, favorite analysis, percentiles)
- Form quality metrics (consistency, trends, strike rates)
- Gear/equipment change detection
- Weight/age context analysis
- Running style classification (front runner, closer, hold-up)
- Pace context analysis
- **NEW:** DuckDB storage with wide-table schema for ML-ready data
- Incremental hydration support
- Docker support

## Quick Start (Docker)

### Build and run with Docker Compose

```bash
# Create data directories
mkdir -p data/input data/hydrated data/duckdb

# Copy scraped data to input
cp -r ../scraper/output/* data/input/

# Build and run
docker-compose up
```

## Local Development

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # or venv/bin/activate.fish for fish shell

# Install horse-shared
pip install -e ../../shared/python

# Install dependencies
pip install -r requirements.txt
```

### Usage

```bash
# Hydrate JSON and load into DuckDB (default)
python hydrator_cli.py --input-dir ../scraper/output

# Hydrate JSON only
python hydrator_cli.py --mode hydrate --input-dir input --output-dir output_hydrated

# Load into DuckDB only (from pre-hydrated JSON)
python hydrator_cli.py --mode duckdb --output-dir output_hydrated --duckdb-path hydrated_races.duckdb

# Incremental hydration (single race)
python hydrator_cli.py --mode incremental --incremental-race path/to/race.json --duckdb-path hydrated_races.duckdb
```

## Command Line Options

```
--mode <mode>              Hydration mode: hydrate, duckdb, both (default), incremental
--input-dir <dir>          Input directory with scraped JSON (default: output)
--output-dir <dir>         Output directory for hydrated JSON (default: output_hydrated)
--duckdb-path <path>       Path to DuckDB database (default: hydrated_races.duckdb)
--incremental-race <path>  Path to single race JSON (for incremental mode)
--verbose                  Enable verbose logging
```

## Hydrated Features

The hydrator adds **120+ features** to each runner, organized into categories:

### Temporal Features (3)
- `DaysSinceLastRun`: Days since horse's last race (-1 if never ran)
- `LayoffBucket`: Categorized layoff period (`<15`, `15-30`, `31-60`, `>60`, `NeverRan`)
- `FirstRunAfter60Layoff`: Binary flag for returning from 60+ day layoff

### Form Features - Basic (17)
- `TrainerForm14`: Trainer wins in last 14 days
- `JockeyForm14`: Jockey wins in last 14 days
- `JockeyTrainerRuns_Xd`: Jockey-trainer combo runs (7d, 14d, 30d, 180d windows)
- `JockeyTrainerWins_Xd`: Jockey-trainer combo wins (4 windows)
- `JockeyTrainerStrikeRate_Xd`: Jockey-trainer strike rate (4 windows)

### Form Features - Advanced (13)
- `FormStdDev`: Standard deviation of finishing positions (consistency)
- `FormWeightedAvg`: Exponentially weighted average (recent runs weighted higher)
- `WinStrikeRate5/10/20`: Win percentage over last 5/10/20 runs
- `PlaceStrikeRate5/10`: Top-3 percentage over last 5/10 runs
- `BestPosition5`: Best finishing position in last 5 runs
- `WorstPosition5`: Worst finishing position in last 5 runs
- `PercentageTop3Finishes`: Percentage of all runs finishing top-3
- `AvgFinishPosition5/10`: Average finishing position
- `FormTrend`: Linear regression slope (negative = improving)

### Head-to-Head (2)
- `HeadToHeadBeaten`: Times beaten today's rivals in past meetings
- `HeadToHeadLost`: Times lost to today's rivals in past meetings

### Class & Rating (9)
- `ClassChange`: Move up/down in class (-1=up, 0=same, 1=down, -99=unknown)
- `ORChange`: Change in official rating from last run
- `ORvsRaceAvg`: This horse's OR vs race average OR
- `ORRankInField`: OR rank within field (1=highest)
- `PercentageWithLowerOR`: Percentage of field with lower OR
- `ORTrend5`: Linear slope of OR over last 5 runs
- `ORVolatility`: Standard deviation of OR over last 10 runs
- `DaysSincePeakOR`: Days since highest career OR
- `ClassMoveFrequency`: Percentage of runs with class change

### Course/Distance/Going (12)
- `CourseWinner`: Won at this track before (0/1)
- `DistanceWinner`: Won at this distance before (0/1)
- `GoingWinner`: Won on this going before (0/1)
- `TrackWinRate`: Win rate at this track
- `DistanceWinRate`: Win rate at this distance
- `GoingWinRate`: Win rate on this going
- `AvgPositionAtTrack`: Average finishing position at this track
- `AvgPositionAtDistance`: Average finishing position at this distance
- `AvgPositionOnGoing`: Average finishing position on this going
- `AvgPositionInClass`: Average finishing position in this class
- `AvgWinMargin`: Average winning margin (when wins)
- `AvgDefeatMargin`: Average defeat margin (when loses)

### Sectional Timing (13)
- `SectionalAverageSpeed`: Average sectional speed (furlongs/sec)
- `SectionalMaxSpeed`: Maximum sectional speed
- `SectionalMinSpeed`: Minimum sectional speed
- `SectionalSpeedStd`: Speed standard deviation
- `LatePace`: Average speed in final 2 sections
- `EarlyPace`: Average speed in first 2 sections
- `LateVsEarlyPace`: Difference (late - early pace)
- `OverallAverageSpeed`: Overall race speed
- `SectionalAccelerations`: List of speed changes between sections
- `SectionalSpeeds`: Dict of speeds by section label
- `SectionalLengths`: Dict of lengths by section label
- `TotalSectionalDistance`: Total distance covered in sectionals
- `TotalSectionalTime`: Total time in sectionals

### Market Features (5)
- `SP_Rank`: Rank by starting price (1=favorite)
- `IsFavorite`: Boolean, is this the favorite
- `IsSecondFavorite`: Boolean, is this second favorite
- `SP_Percentile`: SP rank / field size
- `SPvsRaceAvg`: This horse's SP vs race average SP

### Field Composition (4)
- `FieldSize`: Number of runners in race
- `FieldQualityAvgOR`: Average OR of all runners
- `FieldQualityStdOR`: Standard deviation of ORs
- `ORRankInField`: This horse's OR rank (1=highest)

### Draw Features (6)
- `DrawPercentile`: Draw number / field size (0-1)
- `DrawPosition`: `Inside` (<=33%), `Middle` (33-67%), `Outside` (>67%)
- `DrawInTopQuartile`: Boolean, draw in top 25%
- `DrawInBottomQuartile`: Boolean, draw in bottom 25%
- `DrawVsWinners`: This draw has won at track/distance before

### Gear/Equipment (5)
- `GearChange`: Boolean, any gear change from last run
- `FirstTimeBlinkers`: Boolean, wearing blinkers for first time
- `FirstTimeTongueTie`: Boolean, wearing tongue tie for first time
- `GearRemoved`: Boolean, had gear last time but not now
- `DaysSinceGearChange`: Days since gear last changed

### Weight & Age Context (4)
- `WeightVsRaceAvg`: This horse's weight vs race average
- `WeightPercentile`: Weight rank / field size
- `AgeVsOptimalForDistance`: Age difference from optimal for distance
- `WeightPerAge`: Weight to age ratio

### Running Style (6)
- `RunStyle_FrontRunner`: Runs at front (from race notes)
- `RunStyle_HoldUp`: Held up / runs from back
- `RunStyle_Closer`: Late headway / stays on
- `TroubledTrip`: Hampered / short of room / checked
- `WideTrip`: Raced wide throughout
- `ClearRun`: Smooth / travelled well

### Pace Context (3)
- `FrontRunnerCount`: Number of front runners in race
- `CloserCount`: Number of closers in race
- `PaceAdvantage`: Pace advantage score (0-1)

### Changes from Last Run (2)
- `JockeyChange`: Jockey changed since last run (0/1)
- `TrainerChange`: Trainer changed since last run (0/1)

### Parsed Fields (5)
- `SP_Decimal`: Starting price as decimal odds
- `DistanceBeatenNum`: Distance beaten in lengths
- `WeightNum`: Weight in total pounds
- `ClassGradeNum`: Class as numeric (1-7)
- `PrizeMoneyNum`: Prize money as integer

### Distance Beaten Averages (2)
- `AvgBeatenDist3`: Average distance beaten in last 3 runs
- `AvgBeatenDist5`: Average distance beaten in last 5 runs

**Total: 120+ features** for comprehensive ML model training

## Output Formats

### Hydrated JSON

Same structure as input with additional fields per runner:

```json
{
  "Track": "Ascot",
  "Date": "2025-11-01",
  "Runners": [
    {
      "Name": "Swift Arrow",
      "DaysSinceLastRun": 21,
      "TrainerForm14": 3,
      "JockeyForm14": 5,
      "CourseWinner": 1,
      "SP_Decimal": 3.5,
      ...
    }
  ]
}
```

### DuckDB Schema

**V2 Schema (Recommended - Wide Table)**

Single denormalized table `race_results` with 146 columns:
- Each row = one horse-race entry with ALL features
- No joins needed for ML feature extraction  
- Optimized for analytics workloads
- Use `hydrate_to_duckdb_v2.py`

**V1 Schema (Legacy - Normalized)**

Normalized relational schema:
- `horses`: horse_id (PK), name, birthdate, sex, country
- `races`: race_id (PK), date, track, race_time, class_grade, distance, going, etc.
- `race_entries`: entry_id (PK), race_id (FK), horse_id (FK), all runner data
- `horse_trends`: horse_id (FK), trend_type, value, calculated_on

**Schema Comparison:**

| Aspect | V1 (Normalized) | V2 (Wide Table) |
|--------|----------------|-----------------|
| Tables | 4 tables | 1 table |
| Joins needed | Yes (3-way join) | No joins |
| ML feature extraction | Slow (joins) | Fast (single SELECT) |
| Space efficiency | Good | Excellent (columnar) |
| Update performance | Good | N/A (append-only) |
| Query complexity | High | Low |

**Recommendation:** Use V2 for ML workloads. V1 only for legacy compatibility.

## Schema Migration Guide

### Migrating from V1 to V2

**Option 1: Re-hydrate from scratch (Recommended)**

```bash
# Step 1: Run new hydration with all features
python hydrate_output.py

# Step 2: Load into V2 schema
python hydrate_to_duckdb_v2.py
```

This gives you all 120+ features with correct values.

**Option 2: Migrate existing V1 database (Limited)**

```bash
python migrate_duckdb_schema.py hydrated_races.duckdb hydrated_races_v2.duckdb
```

⚠️ **Warning:** Migration only transfers existing V1 fields. New features will be NULL. Re-hydration recommended for complete feature set.

### Using V2 Schema

```python
import duckdb

# Connect to V2 database
con = duckdb.connect('hydrated_races_v2.duckdb')

# Simple query - no joins!
df = con.execute('''
    SELECT * 
    FROM race_results 
    WHERE race_date >= '2024-01-01'
      AND is_favorite = true
    LIMIT 100
''').df()

# Export for ML training
training_data = con.execute('''
    SELECT 
        -- All features in one table!
        field_size,
        or_rank_in_field,
        sp_rank,
        days_since_last_run,
        form_trend,
        track_win_rate,
        pace_advantage,
        -- ... 140+ more features
        winner  -- target variable
    FROM race_results
    WHERE race_date BETWEEN '2024-01-01' AND '2024-12-31'
''').df()
```

## Performance Benchmarks

### Hydration Performance

On MacBook Pro 13-inch (2017), 2.3 GHz i5, 8GB RAM:

| Dataset Size | Hydration Time | Rate |
|--------------|----------------|------|
| 1 day (50 races) | 30 seconds | 100 runners/sec |
| 1 week (350 races) | 3.5 minutes | 100 runners/sec |
| 1 month (1,500 races) | 15 minutes | 100 runners/sec |
| 5 months (7,500 races) | 75 minutes | 100 runners/sec |

### DuckDB Loading Performance

| Operation | V1 (Normalized) | V2 (Wide Table) | Speedup |
|-----------|----------------|-----------------|---------|
| Initial load (5 months) | 5 minutes | 3 minutes | 1.7x |
| Query (all features) | 2.5 seconds | 0.3 seconds | 8.3x |
| Export to pandas | 3.5 seconds | 0.5 seconds | 7x |
| Incremental add (1 race) | 0.2 seconds | 0.1 seconds | 2x |

### Memory Usage

| Dataset Size | Peak RAM (Hydration) | DuckDB Size (V2) |
|--------------|----------------------|------------------|
| 1 month | 1.2 GB | 45 MB |
| 5 months | 5.5 GB | 220 MB |
| 1 year | 12 GB | 500 MB |

**Optimization Tips:**
- For datasets >6 months, consider batch processing by month
- DuckDB V2 uses excellent columnar compression (~40:1 ratio)
- Hydration is CPU-bound; consider multi-core machine for large datasets

## Docker

### Dockerfile

Multi-stage Python build:
1. Install system dependencies
2. Install Python packages
3. Copy application code

### Volumes

- `/data/input`: Scraped JSON files (read-only)
- `/data/hydrated`: Hydrated JSON output
- `/data/duckdb`: DuckDB database persistence

### Environment Variables

- `INPUT_DIR`: Input directory (default: /data/input)
- `OUTPUT_DIR`: Output directory (default: /data/hydrated)
- `DUCKDB_PATH`: DuckDB path (default: /data/duckdb/hydrated_races.duckdb)
- `MODE`: Hydration mode (default: both)

## Architecture

### Components

- **hydrator_cli.py**: Unified CLI entry point
- **hydrate_output.py**: JSON hydration logic (120+ features)
- **hydrate_to_duckdb.py**: V1 DuckDB loading (legacy, normalized schema)
- **hydrate_to_duckdb_v2.py**: V2 DuckDB loading (recommended, wide-table schema)
- **migrate_duckdb_schema.py**: Migration script from V1 to V2
- **hydrate_incremental_duckdb.py**: Incremental single-race hydration (V1)
- **add_hydrated_race_to_duckdb.py**: Utility for adding races to DuckDB

### Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **duckdb**: Analytical database
- **tqdm**: Progress bars
- **horse-shared**: Shared utilities (from horse-shared package)

## Hydration Logic

### Chronological Processing

**Critical**: Hydration must process races chronologically because features depend on historical data (e.g., "days since last run", "recent form").

The hydrator:
1. Loads all races from input directory
2. Sorts by date (ascending)
3. For each race chronologically:
   - Calculate features using previous races only
   - Add race to history for future lookups
4. Saves hydrated races to output

### Feature Calculation Examples

**Days Since Last Run:**
```python
# Look up horse's previous runs
previous_runs = get_runs_before(horse_name, race_date)
if previous_runs:
    days_since = (race_date - max(previous_runs)).days
```

**Trainer Form (14 days):**
```python
# Count trainer wins in last 14 days
trainer_runs = get_runs_in_window(trainer_name, race_date, days=14)
wins = sum(1 for run in trainer_runs if run['Result'] == '1')
```

**Head-to-Head:**
```python
# Find previous races where both horses ran
my_races = set(horse_history[my_name])
rival_races = set(horse_history[rival_name])
common_races = my_races & rival_races

# Compare finishing positions
for race in common_races:
    if my_position < rival_position:
        head_to_head_beaten += 1
```

## Performance

On MacBook Pro 13-inch (2017):
- ~5 minutes to hydrate 1 day (50 races, ~500 runners)
- ~2 minutes to load into DuckDB

Hydration is CPU-bound (feature calculation). DuckDB loading is I/O-bound.

## Troubleshooting

### "No such file or directory" error

Ensure input directory exists and contains JSON files:
```bash
ls -R data/input
```

### Chronological order errors

If features seem incorrect, verify races are sorted by date:
```python
# In hydrate_output.py
all_races.sort(key=lambda r: parse_date(r.get('Date')) or datetime.min)
```

### DuckDB constraint violations

Usually caused by duplicate races. Check for:
- Duplicate race files
- Re-running hydration without cleaning output

Clean and re-run:
```bash
rm -rf data/hydrated/* data/duckdb/*.duckdb
python hydrator_cli.py
```

### Memory issues

For large datasets (>100k races), consider:
- Process in batches
- Use DuckDB directly (skip intermediate JSON)
- Increase Docker memory limit

## Integration

This service is part of the Haruspex platform:

**Data Flow:**
```
Scraper → JSON → Hydrator → Hydrated JSON + DuckDB → Trainer → Models
```

**Previous Step:** [horse-scraper](../scraper)  
**Next Step:** [horse-trainer](../trainer)

## Development

### Project Structure

```
services/hydrator/
├── hydrator_cli.py
├── hydrate_output.py
├── hydrate_to_duckdb.py
├── hydrate_incremental_duckdb.py
├── add_hydrated_race_to_duckdb.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── README.md
```

### Testing

```bash
# Run with test data
python hydrator_cli.py --input-dir test_data

# Verify output
ls -la output_hydrated/

# Check DuckDB
python3 << EOF
import duckdb
con = duckdb.connect('hydrated_races.duckdb')
print(con.execute('SELECT COUNT(*) FROM races').fetchone())
EOF
```

## License

MIT License

## Credits

Named after **Haruspex**, the ancient Roman diviners who interpreted omens and signs.

