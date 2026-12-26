import glob
import json
import duckdb
import os
import hashlib
from datetime import datetime
from tqdm import tqdm
import math

# --- CONFIG ---
JSON_GLOB = os.getenv('HYDRATED_GLOB', 'output_hydrated/**/*.json')
DUCKDB_PATH = os.getenv('DUCKDB_PATH', 'hydrated_races_v2.duckdb')
BATCH_SIZE = 5000

# For MotherDuck, we'll use a two-stage approach: local then copy
IS_MOTHERDUCK = DUCKDB_PATH.startswith('md:')
LOCAL_TEMP_PATH = 'temp_hydrated_v2.duckdb' if IS_MOTHERDUCK else None

# --- UTILITY FUNCTIONS ---
def parse_date(date_str):
    try:
        return datetime.strptime(date_str, '%Y-%m-%d').date()
    except Exception:
        try:
            return datetime.fromisoformat(date_str).date()
        except Exception:
            return None

def safe_float(val):
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None

def safe_int(val):
    try:
        i = int(float(val))
        if math.isnan(i) or math.isinf(i):
            return None
        return i
    except Exception:
        return None

def safe_bool(val):
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    return bool(val)

def generate_result_id(track, date, race_time, horse_name):
    """Generate unique ID for each race result"""
    key = f"{track}|{date}|{race_time}|{horse_name}".lower()
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF

# --- CONNECT TO DUCKDB ---
# For MotherDuck, load to local file first, then sync to cloud (much faster)
WORKING_PATH = LOCAL_TEMP_PATH if IS_MOTHERDUCK else DUCKDB_PATH

if IS_MOTHERDUCK:
    print(f"MotherDuck detected. Loading to local temp file first: {LOCAL_TEMP_PATH}")
    print(f"Will sync to {DUCKDB_PATH} after loading completes.")
    # Remove old temp file if it exists
    if os.path.exists(LOCAL_TEMP_PATH):
        os.remove(LOCAL_TEMP_PATH)

con = duckdb.connect(WORKING_PATH)

# Optimize for bulk loading
print("Optimizing DuckDB for bulk loading...")
con.execute("SET memory_limit='4GB'")  # Increase memory
con.execute("SET threads TO 4")  # Use multiple threads
con.execute("SET preserve_insertion_order=false")  # Don't preserve order (faster)

print("Creating wide-table schema...")
print(f"Using batch size: {BATCH_SIZE} rows")

# --- CREATE WIDE TABLE SCHEMA ---
# For local temp files, always start fresh (but NOT for MotherDuck!)
if IS_MOTHERDUCK:
    # For MotherDuck, we want to MERGE data, not drop everything
    # Check if table exists
    try:
        con.execute("SELECT 1 FROM race_results LIMIT 1")
        print("✓ MotherDuck table exists - will merge new data")
    except:
        # Table doesn't exist, will create it
        print("MotherDuck table doesn't exist - will create it")
        pass
else:
    # For regular DuckDB files, check if we need to recreate
    try:
        schema_info = con.execute("DESCRIBE race_results").df()
        if len(schema_info) != 137:
            print(f"Existing table has {len(schema_info)} columns, expected 137. Dropping and recreating...")
            con.execute("DROP TABLE IF EXISTS race_results")
    except:
        # Table doesn't exist, that's fine
        pass

con.execute('''
CREATE TABLE IF NOT EXISTS race_results (
    -- Primary key
    result_id BIGINT PRIMARY KEY,
    
    -- Race context
    race_date DATE NOT NULL,
    track VARCHAR NOT NULL,
    race_time VARCHAR,
    distance VARCHAR,
    going VARCHAR,
    class_grade VARCHAR,
    class_grade_num INTEGER,
    race_type VARCHAR,
    age_range VARCHAR,
    prize_money VARCHAR,
    prize_money_num INTEGER,
    start_type VARCHAR,
    weather VARCHAR,
    wind VARCHAR,
    rainfall VARCHAR,
    draw_advantage VARCHAR,
    
    -- Field composition
    field_size INTEGER,
    field_quality_avg_or FLOAT,
    field_quality_std_or FLOAT,
    
    -- Runner identity
    horse_name VARCHAR NOT NULL,
    jockey VARCHAR,
    trainer VARCHAR,
    
    -- Runner attributes
    age INTEGER,
    weight VARCHAR,
    weight_num INTEGER,
    draw INTEGER,
    official_rating INTEGER,
    form VARCHAR,
    gear VARCHAR,
    gear_raw VARCHAR,
    claim INTEGER,
    
    -- Result
    finish_position INTEGER,
    winner BOOLEAN,
    distance_beaten VARCHAR,
    distance_beaten_num FLOAT,
    sp VARCHAR,
    sp_decimal FLOAT,
    notes TEXT,
    
    -- Sectional data (JSON)
    sectional_times JSON,
    sectional_speeds JSON,
    sectional_lengths JSON,
    
    -- Sectional features
    sectional_avg_speed FLOAT,
    sectional_max_speed FLOAT,
    sectional_min_speed FLOAT,
    sectional_speed_std FLOAT,
    late_pace FLOAT,
    early_pace FLOAT,
    late_vs_early_pace FLOAT,
    overall_avg_speed FLOAT,
    
    -- Temporal features
    days_since_last_run INTEGER,
    layoff_bucket VARCHAR,
    first_run_after_60_layoff BOOLEAN,
    
    -- Form features
    form_sum1 INTEGER,
    form_sum2 INTEGER,
    form_sum4 INTEGER,
    form_sum8 INTEGER,
    form_std_dev FLOAT,
    form_weighted_avg FLOAT,
    win_strike_rate_5 FLOAT,
    win_strike_rate_10 FLOAT,
    win_strike_rate_20 FLOAT,
    place_strike_rate_5 FLOAT,
    place_strike_rate_10 FLOAT,
    best_position_5 INTEGER,
    worst_position_5 INTEGER,
    percentage_top3_finishes FLOAT,
    avg_finish_position_5 FLOAT,
    avg_finish_position_10 FLOAT,
    form_trend FLOAT,
    
    -- Trainer/Jockey form
    trainer_form_14d INTEGER,
    jockey_form_14d INTEGER,
    jockey_trainer_runs_7d INTEGER,
    jockey_trainer_wins_7d INTEGER,
    jockey_trainer_strike_rate_7d FLOAT,
    jockey_trainer_runs_14d INTEGER,
    jockey_trainer_wins_14d INTEGER,
    jockey_trainer_strike_rate_14d FLOAT,
    jockey_trainer_runs_30d INTEGER,
    jockey_trainer_wins_30d INTEGER,
    jockey_trainer_strike_rate_30d FLOAT,
    jockey_trainer_runs_180d INTEGER,
    jockey_trainer_wins_180d INTEGER,
    jockey_trainer_strike_rate_180d FLOAT,
    
    -- Head-to-head
    head_to_head_beaten INTEGER,
    head_to_head_lost INTEGER,
    
    -- Class & rating
    class_change INTEGER,
    or_change INTEGER,
    or_vs_race_avg FLOAT,
    or_rank_in_field INTEGER,
    percentage_with_lower_or FLOAT,
    or_trend_5 FLOAT,
    or_volatility FLOAT,
    days_since_peak_or INTEGER,
    class_move_frequency FLOAT,
    
    -- Course/distance/going
    course_winner BOOLEAN,
    distance_winner BOOLEAN,
    going_winner BOOLEAN,
    track_win_rate FLOAT,
    distance_win_rate FLOAT,
    going_win_rate FLOAT,
    avg_position_at_track FLOAT,
    avg_position_at_distance FLOAT,
    avg_position_on_going FLOAT,
    avg_position_in_class FLOAT,
    avg_win_margin FLOAT,
    avg_defeat_margin FLOAT,
    
    -- Market features
    sp_rank INTEGER,
    is_favorite BOOLEAN,
    is_second_favorite BOOLEAN,
    sp_percentile FLOAT,
    sp_vs_race_avg FLOAT,
    
    -- Draw features
    draw_percentile FLOAT,
    draw_position VARCHAR,
    draw_in_top_quartile BOOLEAN,
    draw_in_bottom_quartile BOOLEAN,
    draw_vs_winners BOOLEAN,
    
    -- Gear features
    gear_change BOOLEAN,
    first_time_blinkers BOOLEAN,
    first_time_tongue_tie BOOLEAN,
    gear_removed BOOLEAN,
    days_since_gear_change INTEGER,
    
    -- Weight features
    weight_vs_race_avg FLOAT,
    weight_percentile FLOAT,
    age_vs_optimal_for_distance FLOAT,
    weight_per_age FLOAT,
    
    -- Running style
    run_style_front_runner BOOLEAN,
    run_style_hold_up BOOLEAN,
    run_style_closer BOOLEAN,
    troubled_trip BOOLEAN,
    wide_trip BOOLEAN,
    clear_run BOOLEAN,
    
    -- Pace context
    front_runner_count INTEGER,
    closer_count INTEGER,
    pace_advantage FLOAT,
    
    -- Changes from last run
    jockey_change BOOLEAN,
    trainer_change BOOLEAN
);
''')

# DON'T create indexes yet - will do after loading for much better performance

# --- LOAD DATA ---
print("Loading hydrated JSON files...")
files = glob.glob(JSON_GLOB, recursive=True)
print(f"Found {len(files)} hydrated JSON files")

rows_batch = []
total_rows = 0
races_processed = 0
last_report = 0

for file in tqdm(files, desc='Loading races', mininterval=0.5):
    try:
        with open(file) as f:
            race = json.load(f)
    except Exception as e:
        print(f"\nError loading {file}: {e}")
        continue
    
    race_date = parse_date(race.get('Date'))
    track = race.get('Track')
    race_time = race.get('RaceTime')
    
    races_processed += 1
    
    for runner in race.get('Runners', []):
        result_id = generate_result_id(track, race_date, race_time, runner.get('Name'))
        
        row = (
            result_id,
            # Race context
            race_date,
            track,
            race_time,
            race.get('Distance'),
            race.get('Going'),
            race.get('ClassGrade'),
            safe_int(runner.get('ClassGradeNum')),
            race.get('RaceType'),
            race.get('AgeRange'),
            race.get('PrizeMoney'),
            safe_int(runner.get('PrizeMoneyNum')),
            race.get('Start'),
            race.get('Weather'),
            race.get('Wind'),
            race.get('Rainfall'),
            race.get('DrawAdvantage'),
            # Field composition
            safe_int(runner.get('FieldSize')),
            safe_float(runner.get('FieldQualityAvgOR')),
            safe_float(runner.get('FieldQualityStdOR')),
            # Runner identity
            runner.get('Name'),
            runner.get('Jockey'),
            runner.get('Trainer'),
            # Runner attributes
            safe_int(runner.get('Age')),
            runner.get('Weight'),
            safe_int(runner.get('WeightNum')),
            safe_int(runner.get('Draw')),
            safe_int(runner.get('OfficialRating')),
            runner.get('Form'),
            runner.get('Gear'),
            runner.get('GearRaw'),
            safe_int(runner.get('Claim')),
            # Result
            safe_int(runner.get('Result')),
            safe_bool(runner.get('Winner')),
            runner.get('DistanceBeaten'),
            safe_float(runner.get('DistanceBeatenNum')),
            runner.get('SP'),
            safe_float(runner.get('SP_Decimal')),
            runner.get('Notes'),
            # Sectional data (JSON)
            json.dumps(runner.get('SectionalTimesByLabel', {})),
            json.dumps(runner.get('SectionalSpeeds', {})),
            json.dumps(runner.get('SectionalLengths', {})),
            # Sectional features
            safe_float(runner.get('SectionalAverageSpeed')),
            safe_float(runner.get('SectionalMaxSpeed')),
            safe_float(runner.get('SectionalMinSpeed')),
            safe_float(runner.get('SectionalSpeedStd')),
            safe_float(runner.get('LatePace')),
            safe_float(runner.get('EarlyPace')),
            safe_float(runner.get('LateVsEarlyPace')),
            safe_float(runner.get('OverallAverageSpeed')),
            # Temporal features
            safe_int(runner.get('DaysSinceLastRun')),
            runner.get('LayoffBucket'),
            safe_bool(runner.get('FirstRunAfter60Layoff')),
            # Form features
            safe_int(runner.get('FormSum1')),
            safe_int(runner.get('FormSum2')),
            safe_int(runner.get('FormSum4')),
            safe_int(runner.get('FormSum8')),
            safe_float(runner.get('FormStdDev')),
            safe_float(runner.get('FormWeightedAvg')),
            safe_float(runner.get('WinStrikeRate5')),
            safe_float(runner.get('WinStrikeRate10')),
            safe_float(runner.get('WinStrikeRate20')),
            safe_float(runner.get('PlaceStrikeRate5')),
            safe_float(runner.get('PlaceStrikeRate10')),
            safe_int(runner.get('BestPosition5')),
            safe_int(runner.get('WorstPosition5')),
            safe_float(runner.get('PercentageTop3Finishes')),
            safe_float(runner.get('AvgFinishPosition5')),
            safe_float(runner.get('AvgFinishPosition10')),
            safe_float(runner.get('FormTrend')),
            # Trainer/Jockey form
            safe_int(runner.get('TrainerForm14')),
            safe_int(runner.get('JockeyForm14')),
            safe_int(runner.get('JockeyTrainerRuns_7d')),
            safe_int(runner.get('JockeyTrainerWins_7d')),
            safe_float(runner.get('JockeyTrainerStrikeRate_7d')),
            safe_int(runner.get('JockeyTrainerRuns_14d')),
            safe_int(runner.get('JockeyTrainerWins_14d')),
            safe_float(runner.get('JockeyTrainerStrikeRate_14d')),
            safe_int(runner.get('JockeyTrainerRuns_30d')),
            safe_int(runner.get('JockeyTrainerWins_30d')),
            safe_float(runner.get('JockeyTrainerStrikeRate_30d')),
            safe_int(runner.get('JockeyTrainerRuns_180d')),
            safe_int(runner.get('JockeyTrainerWins_180d')),
            safe_float(runner.get('JockeyTrainerStrikeRate_180d')),
            # Head-to-head
            safe_int(runner.get('HeadToHeadBeaten')),
            safe_int(runner.get('HeadToHeadLost')),
            # Class & rating
            safe_int(runner.get('ClassChange')),
            safe_int(runner.get('ORChange')),
            safe_float(runner.get('ORvsRaceAvg')),
            safe_int(runner.get('ORRankInField')),
            safe_float(runner.get('PercentageWithLowerOR')),
            safe_float(runner.get('ORTrend5')),
            safe_float(runner.get('ORVolatility')),
            safe_int(runner.get('DaysSincePeakOR')),
            safe_float(runner.get('ClassMoveFrequency')),
            # Course/distance/going
            safe_bool(runner.get('CourseWinner')),
            safe_bool(runner.get('DistanceWinner')),
            safe_bool(runner.get('GoingWinner')),
            safe_float(runner.get('TrackWinRate')),
            safe_float(runner.get('DistanceWinRate')),
            safe_float(runner.get('GoingWinRate')),
            safe_float(runner.get('AvgPositionAtTrack')),
            safe_float(runner.get('AvgPositionAtDistance')),
            safe_float(runner.get('AvgPositionOnGoing')),
            safe_float(runner.get('AvgPositionInClass')),
            safe_float(runner.get('AvgWinMargin')),
            safe_float(runner.get('AvgDefeatMargin')),
            # Market features
            safe_int(runner.get('SP_Rank')),
            safe_bool(runner.get('IsFavorite')),
            safe_bool(runner.get('IsSecondFavorite')),
            safe_float(runner.get('SP_Percentile')),
            safe_float(runner.get('SPvsRaceAvg')),
            # Draw features
            safe_float(runner.get('DrawPercentile')),
            runner.get('DrawPosition'),
            safe_bool(runner.get('DrawInTopQuartile')),
            safe_bool(runner.get('DrawInBottomQuartile')),
            safe_bool(runner.get('DrawVsWinners')),
            # Gear features
            safe_bool(runner.get('GearChange')),
            safe_bool(runner.get('FirstTimeBlinkers')),
            safe_bool(runner.get('FirstTimeTongueTie')),
            safe_bool(runner.get('GearRemoved')),
            safe_int(runner.get('DaysSinceGearChange')),
            # Weight features
            safe_float(runner.get('WeightVsRaceAvg')),
            safe_float(runner.get('WeightPercentile')),
            safe_float(runner.get('AgeVsOptimalForDistance')),
            safe_float(runner.get('WeightPerAge')),
            # Running style
            safe_bool(runner.get('RunStyle_FrontRunner')),
            safe_bool(runner.get('RunStyle_HoldUp')),
            safe_bool(runner.get('RunStyle_Closer')),
            safe_bool(runner.get('TroubledTrip')),
            safe_bool(runner.get('WideTrip')),
            safe_bool(runner.get('ClearRun')),
            # Pace context
            safe_int(runner.get('FrontRunnerCount')),
            safe_int(runner.get('CloserCount')),
            safe_float(runner.get('PaceAdvantage')),
            # Changes from last run
            safe_bool(runner.get('JockeyChange')),
            safe_bool(runner.get('TrainerChange'))
        )
        
        rows_batch.append(row)
        total_rows += 1
        
        # Batch commit for performance
        if len(rows_batch) >= BATCH_SIZE:
            # 137 columns total (row tuple has 137 values)
            placeholders = ', '.join(['?'] * 137)
            con.executemany(f'''
                INSERT OR IGNORE INTO race_results VALUES ({placeholders})
            ''', rows_batch)
            print(f"\n  ✓ Inserted batch: {total_rows} total rows, {races_processed} races processed")
            rows_batch = []

# Insert remaining rows
if rows_batch:
    # 137 columns total (row tuple has 137 values)
    placeholders = ', '.join(['?'] * 137)
    con.executemany(f'''
        INSERT OR IGNORE INTO race_results VALUES ({placeholders})
    ''', rows_batch)

# Create indexes AFTER loading data (much faster)
print("\n\nCreating indexes on loaded data...")
con.execute('CREATE INDEX IF NOT EXISTS idx_race_date ON race_results(race_date);')
print("  ✓ Created idx_race_date")
con.execute('CREATE INDEX IF NOT EXISTS idx_track_date ON race_results(track, race_date);')
print("  ✓ Created idx_track_date")
con.execute('CREATE INDEX IF NOT EXISTS idx_horse ON race_results(horse_name);')
print("  ✓ Created idx_horse")
con.execute('CREATE INDEX IF NOT EXISTS idx_trainer ON race_results(trainer);')
print("  ✓ Created idx_trainer")
con.execute('CREATE INDEX IF NOT EXISTS idx_jockey ON race_results(jockey);')
print("  ✓ Created idx_jockey")

con.close()

if IS_MOTHERDUCK:
    print(f"\nCompleted local load! Loaded {total_rows} race results to {LOCAL_TEMP_PATH}")
else:
    print(f"\nCompleted! Loaded {total_rows} race results")

# --- SYNC TO MOTHERDUCK IF NEEDED ---
if IS_MOTHERDUCK:
    print(f"\nSyncing local database to MotherDuck: {DUCKDB_PATH}")
    print("This may take a few minutes...")
    
    try:
        # Connect to MotherDuck
        md_con = duckdb.connect(DUCKDB_PATH)
        
        # Attach local database
        md_con.execute(f"ATTACH '{LOCAL_TEMP_PATH}' AS local_db")
        
        # Check if table exists in MotherDuck
        table_exists = False
        try:
            md_con.execute("SELECT 1 FROM race_results LIMIT 1")
            table_exists = True
        except:
            pass
        
        if not table_exists:
            # Table doesn't exist - create it from scratch
            print("Creating new table in MotherDuck...")
            md_con.execute("""
                CREATE TABLE race_results AS 
                SELECT * FROM local_db.race_results
            """)
        else:
            # Table exists - merge new data using INSERT OR REPLACE
            print("Merging new data into existing MotherDuck table...")
            md_con.execute("""
                INSERT OR REPLACE INTO race_results 
                SELECT * FROM local_db.race_results
            """)
        
        # Recreate indexes
        print("Creating indexes on MotherDuck...")
        md_con.execute('CREATE INDEX IF NOT EXISTS idx_race_date ON race_results(race_date);')
        md_con.execute('CREATE INDEX IF NOT EXISTS idx_track_date ON race_results(track, race_date);')
        md_con.execute('CREATE INDEX IF NOT EXISTS idx_horse ON race_results(horse_name);')
        md_con.execute('CREATE INDEX IF NOT EXISTS idx_trainer ON race_results(trainer);')
        md_con.execute('CREATE INDEX IF NOT EXISTS idx_jockey ON race_results(jockey);')
        
        # Verify row count
        row_count = md_con.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
        print(f"✓ Synced {row_count} rows to MotherDuck")
        
        md_con.close()
        
        # Clean up temp file
        print(f"Cleaning up temp file: {LOCAL_TEMP_PATH}")
        os.remove(LOCAL_TEMP_PATH)
        
        print(f"\n✓ Successfully loaded {total_rows} race results to {DUCKDB_PATH}")
        
    except Exception as e:
        print(f"\n✗ Error syncing to MotherDuck: {e}")
        print(f"Local data is saved in: {LOCAL_TEMP_PATH}")
        raise
else:
    print(f"\n✓ Successfully loaded {total_rows} race results to {DUCKDB_PATH}")

print("\nSchema: race_results (wide table with 137 columns)")
print("\nQuery examples:")
print("  SELECT * FROM race_results WHERE race_date >= '2024-01-01' LIMIT 10;")
print("  SELECT horse_name, AVG(finish_position) FROM race_results GROUP BY horse_name;")
print("  SELECT * FROM race_results WHERE is_favorite = true AND winner = true;")

