import glob
import json
import duckdb
import os
from datetime import datetime

# --- CONFIG ---
JSON_GLOB = 'output/**/*.json'  # Path to hydrated JSON files
DUCKDB_PATH = 'hydrated_races.duckdb'  # Output DuckDB file

# --- CONNECT TO DUCKDB ---
con = duckdb.connect(DUCKDB_PATH)

# --- Ensure tables exist ---
con.execute('''
CREATE TABLE IF NOT EXISTS races (
    id BIGINT PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,
    track TEXT NOT NULL,
    race_time TEXT,
    class_grade TEXT,
    class_grade_num INTEGER,
    prize_money TEXT,
    prize_money_num INTEGER,
    going TEXT,
    distance TEXT,
    race_type TEXT,
    age_range TEXT,
    UNIQUE(track, date, race_time)
);
''')

con.execute('''
CREATE TABLE IF NOT EXISTS runners (
    id BIGINT PRIMARY KEY AUTOINCREMENT,
    race_id BIGINT REFERENCES races(id),
    name TEXT NOT NULL,
    trainer TEXT,
    jockey TEXT,
    weight TEXT,
    weight_num INTEGER,
    result INTEGER,
    sp TEXT,
    sp_decimal FLOAT,
    draw INTEGER,
    or_rating INTEGER,
    ts_rating INTEGER,
    rpr_rating INTEGER,
    class_grade_num INTEGER,
    prize_money_num INTEGER,
    days_since_last_run INTEGER,
    avg_beaten_dist3 FLOAT,
    avg_beaten_dist5 FLOAT,
    course_winner BOOLEAN,
    distance_winner BOOLEAN,
    going_winner BOOLEAN,
    track_win_rate FLOAT,
    distance_win_rate FLOAT,
    going_win_rate FLOAT,
    first_run_after60_layoff BOOLEAN,
    layoff_bucket TEXT,
    draw_vs_winners FLOAT,
    jockey_change BOOLEAN,
    trainer_change BOOLEAN,
    or_change INTEGER,
    or_vs_race_avg FLOAT,
    notes TEXT,
    INDEX(name),
    INDEX(trainer),
    INDEX(jockey)
);
''')

# --- Helper functions ---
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

# --- Load existing race keys from DB ---
race_key_to_id = {}
for row in con.execute("SELECT id, track, date, race_time FROM races").fetchall():
    race_key_to_id[(row[1], str(row[2]), row[3])] = row[0]

# --- Incremental insert logic ---
inserted_races = 0
inserted_runners = 0
new_race_dates = []
for file in glob.glob(JSON_GLOB, recursive=True):
    with open(file) as f:
        race = json.load(f)
    race_key = get_race_key(race)
    race_date = parse_date(race.get('Date'))
    # Insert race if not already present
    if race_key in race_key_to_id:
        race_id = race_key_to_id[race_key]
    else:
        con.execute('''
            INSERT OR IGNORE INTO races (date, track, race_time, class_grade, class_grade_num, prize_money, prize_money_num, going, distance, race_type, age_range)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            race_date,
            race.get('Track'),
            race.get('RaceTime'),
            race.get('ClassGrade'),
            race.get('ClassGradeNum'),
            race.get('PrizeMoney'),
            race.get('PrizeMoneyNum'),
            race.get('Going'),
            race.get('Distance'),
            race.get('RaceType'),
            race.get('AgeRange')
        ))
        race_id = con.execute('''SELECT id FROM races WHERE track=? AND date=? AND race_time=?''', (
            race.get('Track'), race_date, race.get('RaceTime'))).fetchone()[0]
        race_key_to_id[race_key] = race_id
        inserted_races += 1
        if race_date:
            new_race_dates.append(race_date)

    # Insert runners for this race (skip if already present by race_id and name)
    existing_runner_names = set(r[0] for r in con.execute('SELECT name FROM runners WHERE race_id=?', (race_id,)).fetchall())
    for runner in race.get('Runners', []):
        if runner.get('Name') in existing_runner_names:
            continue  # Already present
        con.execute('''
            INSERT INTO runners (
                race_id, name, trainer, jockey, weight, weight_num, result, sp, sp_decimal, draw, or_rating, ts_rating, rpr_rating,
                class_grade_num, prize_money_num, days_since_last_run, avg_beaten_dist3, avg_beaten_dist5, course_winner, distance_winner, going_winner,
                track_win_rate, distance_win_rate, going_win_rate, first_run_after60_layoff, layoff_bucket, draw_vs_winners, jockey_change, trainer_change,
                or_change, or_vs_race_avg, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ''', (
            race_id,
            runner.get('Name'),
            runner.get('Trainer'),
            runner.get('Jockey'),
            runner.get('Weight'),
            runner.get('WeightNum'),
            runner.get('Result'),
            runner.get('SP'),
            runner.get('SPDecimal'),
            runner.get('Draw'),
            runner.get('OR'),
            runner.get('TS'),
            runner.get('RPR'),
            runner.get('ClassGradeNum'),
            runner.get('PrizeMoneyNum'),
            runner.get('DaysSinceLastRun'),
            runner.get('AvgBeatenDist3'),
            runner.get('AvgBeatenDist5'),
            runner.get('CourseWinner'),
            runner.get('DistanceWinner'),
            runner.get('GoingWinner'),
            runner.get('TrackWinRate'),
            runner.get('DistanceWinRate'),
            runner.get('GoingWinRate'),
            runner.get('FirstRunAfter60Layoff'),
            runner.get('LayoffBucket'),
            runner.get('DrawVsWinners'),
            runner.get('JockeyChange'),
            runner.get('TrainerChange'),
            runner.get('ORChange'),
            runner.get('ORvsRaceAvg'),
            runner.get('Notes')
        ))
        inserted_runners += 1

print(f"Inserted {inserted_races} new races and {inserted_runners} new runners into {DUCKDB_PATH}")

# --- Re-hydrate all races/runners from earliest new date onward ---
if new_race_dates:
    min_date = min(new_race_dates)
    print(f"Rehydrating all races and runners from {min_date} onward...")
    
    # Get all races from min_date onward, sorted by date
    races_to_update = con.execute("SELECT id, date FROM races WHERE date >= ? ORDER BY date ASC", (min_date,)).fetchall()
    updated_runners = 0
    for race_id, race_date in races_to_update:
        # For each runner in this race, recompute engineered features using DB lookups
        runners = con.execute("SELECT id, name, trainer, jockey FROM runners WHERE race_id=?", (race_id,)).fetchall()
        for runner_id, name, trainer, jockey in runners:
            # Example: recompute number of previous runs for this horse
            prev_runs = con.execute(
                """
                SELECT COUNT(*) FROM runners r
                JOIN races ra ON r.race_id = ra.id
                WHERE r.name=? AND ra.date < ?
                """, (name, race_date)).fetchone()[0]
            # You would add more feature calculations here, e.g. win rate, days since last run, etc.
            # For demo, we just update a dummy feature (e.g., days_since_last_run)
            last_run_date = con.execute(
                """
                SELECT MAX(ra.date) FROM runners r
                JOIN races ra ON r.race_id = ra.id
                WHERE r.name=? AND ra.date < ?
                """, (name, race_date)).fetchone()[0]
            days_since = (race_date - last_run_date).days if last_run_date else -1
            # Update the runner row
            con.execute("UPDATE runners SET days_since_last_run=? WHERE id=?", (days_since, runner_id))
            updated_runners += 1
    print(f"Rehydrated {len(races_to_update)} races and {updated_runners} runners from {min_date} onward.")
