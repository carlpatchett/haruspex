import glob
import json
import duckdb
import os
from datetime import datetime
from collections import defaultdict
import hashlib

# --- CONFIG ---
JSON_GLOB = os.getenv('JSON_GLOB', 'output_hydrated/**/*.json')  # Path to hydrated JSON files
DUCKDB_PATH = os.getenv('DUCKDB_PATH', 'hydrated_races.duckdb')  # Output DuckDB file

# --- CONNECT TO DUCKDB ---
con = duckdb.connect(DUCKDB_PATH)

# --- CREATE TABLES (Normalized, ML-ready) ---
con.execute('''
CREATE TABLE IF NOT EXISTS horses (
    horse_id BIGINT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    birthdate DATE,
    sex TEXT,
    country TEXT
);
''')

con.execute('''
CREATE TABLE IF NOT EXISTS races (
    race_id BIGINT PRIMARY KEY,
    date DATE NOT NULL,
    track TEXT NOT NULL,
    race_time TEXT,
    class_grade TEXT,
    prize_money TEXT,
    start TEXT,
    distance TEXT,
    going TEXT,
    age_range TEXT,
    draw_advantage TEXT
);
''')

con.execute('''
CREATE TABLE IF NOT EXISTS race_entries (
    entry_id BIGINT PRIMARY KEY,
    race_id BIGINT REFERENCES races(race_id),
    horse_id BIGINT REFERENCES horses(horse_id),
    draw INTEGER,
    weight TEXT,
    weight_num INTEGER,
    jockey TEXT,
    trainer TEXT,
    official_rating FLOAT,
    finish_position INTEGER,
    sp TEXT,
    sp_decimal FLOAT,
    notes TEXT,
    sectional_times JSON,
    sectional_speeds JSON,
    sectional_lengths JSON,
    days_since_last_run INTEGER,
    form TEXT,
    winner BOOLEAN,
    UNIQUE(race_id, horse_id)
);
''')

con.execute('''
CREATE TABLE IF NOT EXISTS horse_trends (
    horse_id BIGINT REFERENCES horses(horse_id),
    trend_type TEXT,
    value FLOAT,
    calculated_on DATE,
    PRIMARY KEY (horse_id, trend_type, calculated_on)
);
''')

import math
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

def get_race_key(race):
    return (race.get('Track', '').lower(), race.get('Date', ''), race.get('RaceTime', ''))

def get_race_id(race):
    key = '|'.join([str(x) for x in get_race_key(race)])
    # Use sha1 and take first 16 digits as int, mask to fit signed 64-bit
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF

def get_horse_key(runner):
    return runner.get('Name', '').strip().lower()

def get_horse_id(runner):
    # Optionally add more fields for uniqueness if needed
    key = runner.get('Name', '').strip().lower()
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF

# --- CACHES AND ID COUNTERS ---
horse_name_to_id = {}
race_key_to_id = {}
entry_id_counter = 1
trend_id_counter = 1

# --- MAIN INGESTION LOOP ---
def parse_date(date_str):
    try:
        return datetime.strptime(date_str, '%Y-%m-%d').date()
    except Exception:
        try:
            return datetime.fromisoformat(date_str).date()
        except Exception:
            return None

def get_race_key(race):
    return (race.get('Track',''), race.get('Date',''), race.get('RaceTime',''))

# Cache race keys to IDs to avoid duplicate insertion
race_key_to_id = {}

# Python-side unique ID counters
horse_id_counter = 1
race_id_counter = 1
runner_id_counter = 1
# Maps for existing horses and races
horse_name_to_id = {}
race_key_to_id = {}

for file in glob.glob(JSON_GLOB, recursive=True):
    with open(file) as f:
        race = json.load(f)
    # --- Upsert race ---
    race_key = get_race_key(race)
    race_id = get_race_id(race)
    # Try insert; if duplicate, ignore
    try:
        con.execute('''
            INSERT INTO races (race_id, date, track, race_time, class_grade, prize_money, start, distance, going, age_range, draw_advantage)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            race_id,
            parse_date(race.get('Date')),
            race.get('Track'),
            race.get('RaceTime'),
            race.get('ClassGrade'),
            race.get('PrizeMoney'),
            race.get('Start'),
            race.get('Distance'),
            race.get('Going'),
            race.get('AgeRange'),
            race.get('DrawAdvantage')
        ))
    except duckdb.ConstraintException:
        pass

    # --- Upsert runners/entries ---
    for runner in race.get('Runners', []):
        horse_key = get_horse_key(runner)
        horse_id = get_horse_id(runner)
        # Try insert; if duplicate, ignore
        try:
            con.execute('INSERT INTO horses (horse_id, name) VALUES (?, ?)', (horse_id, runner.get('Name')))
        except duckdb.ConstraintException:
            pass

        entry_id = entry_id_counter
        entry_id_counter += 1
        # --- Upsert race entry ---
        try:
            con.execute('''
                INSERT INTO race_entries (
                    entry_id, race_id, horse_id, draw, weight, weight_num, jockey, trainer, official_rating, finish_position, sp, sp_decimal, notes,
                    sectional_times, sectional_speeds, sectional_lengths, days_since_last_run, form, winner
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                entry_id,
                race_id,
                horse_id,
                safe_int(runner.get('Draw')),
                runner.get('Weight'),
                safe_int(runner.get('WeightNum')),
                runner.get('Jockey'),
                runner.get('Trainer'),
                safe_float(runner.get('OfficialRating')),
                safe_int(runner.get('Result')),
                runner.get('SP'),
                safe_float(runner.get('SP_Decimal')),
                runner.get('Notes'),
                json.dumps(runner.get('SectionalTimesByLabel', {})),
                json.dumps(runner.get('SectionalSpeeds', {})),
                json.dumps(runner.get('SectionalLengths', {})),
                safe_int(runner.get('DaysSinceLastRun')),
                runner.get('Form'),
                bool(runner.get('Winner')) if runner.get('Winner') is not None else None
            ))
        except duckdb.ConstraintException:
            pass

        # --- Upsert horse trends (example: TrainerForm14) ---
        for trend_field in ["TrainerForm14", "JockeyForm14", "LateVsEarlyPace"]:
            if trend_field in runner and runner[trend_field] is not None:
                try:
                    con.execute('''
                        INSERT INTO horse_trends (horse_id, trend_type, value, calculated_on)
                        VALUES (?, ?, ?, ?)
                    ''', (
                        horse_id, trend_field, safe_float(runner[trend_field]), parse_date(race.get('Date'))
                    ))
                except duckdb.ConstraintException:
                    pass

print(f"Finished loading all hydrated JSONs into {DUCKDB_PATH}")
print("Schema: horses, races, race_entries, horse_trends. Data is now normalized and ML-ready.")
