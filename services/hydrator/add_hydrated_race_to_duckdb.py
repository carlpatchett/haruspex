import sys
import os
import json
import duckdb
import hashlib
from datetime import datetime

# --- UTILITY FUNCTIONS (from hydrate_to_duckdb.py) ---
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
        if f != f or f == float('inf') or f == float('-inf'):
            return None
        return f
    except Exception:
        return None

def safe_int(val):
    try:
        i = int(float(val))
        if i != i or i == float('inf') or i == float('-inf'):
            return None
        return i
    except Exception:
        return None

def get_race_key(race):
    return (race.get('Track', '').lower(), race.get('Date', ''), race.get('RaceTime', ''))

def get_race_id(race):
    key = '|'.join([str(x) for x in get_race_key(race)])
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF

def get_horse_key(runner):
    return runner.get('Name', '').strip().lower()

def get_horse_id(runner):
    key = runner.get('Name', '').strip().lower()
    return int(hashlib.sha1(key.encode('utf-8')).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF

# --- MAIN SCRIPT ---
def main(json_path, duckdb_path='hydrated_races.duckdb'):
    # Load hydrated race JSON
    with open(json_path) as f:
        race = json.load(f)
    race_id = get_race_id(race)

    con = duckdb.connect(duckdb_path)

    # Check if race exists
    exists = con.execute('SELECT 1 FROM races WHERE race_id = ?', (race_id,)).fetchone()
    if exists:
        print(f"Race already exists in DB: {race.get('Track')} {race.get('Date')} {race.get('RaceTime')}")
        con.close()
        return

    # Insert race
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

    # Insert runners/entries
    entry_id_counter = int(con.execute('SELECT COALESCE(MAX(entry_id), 0) FROM race_entries').fetchone()[0]) + 1
    for runner in race.get('Runners', []):
        horse_id = get_horse_id(runner)
        # Insert horse if not exists
        try:
            con.execute('INSERT INTO horses (horse_id, name) VALUES (?, ?)', (horse_id, runner.get('Name')))
        except duckdb.ConstraintException:
            pass
        # Insert race entry
        try:
            con.execute('''
                INSERT INTO race_entries (
                    entry_id, race_id, horse_id, draw, weight, weight_num, jockey, trainer, official_rating, finish_position, sp, sp_decimal, notes,
                    sectional_times, sectional_speeds, sectional_lengths, days_since_last_run, form, winner
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                entry_id_counter,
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
            entry_id_counter += 1
        except duckdb.ConstraintException:
            pass
        # Insert horse trends (example: TrainerForm14, JockeyForm14, etc)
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
    con.close()
    print(f"Added race to DB: {race.get('Track')} {race.get('Date')} {race.get('RaceTime')}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python add_hydrated_race_to_duckdb.py <hydrated_race.json> [hydrated_races.duckdb]")
        sys.exit(1)
    json_path = sys.argv[1]
    duckdb_path = sys.argv[2] if len(sys.argv) > 2 else 'hydrated_races.duckdb'
    main(json_path, duckdb_path)
