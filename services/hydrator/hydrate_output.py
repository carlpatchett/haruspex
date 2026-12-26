import glob
import json
import os
from datetime import datetime, timedelta
from tqdm import tqdm

def parse_date(date_str):
    try:
        return datetime.strptime(date_str, '%Y-%m-%d')
    except Exception:
        try:
            # Try ISO format (e.g., 2023-01-16T00:00:00)
            return datetime.fromisoformat(date_str)
        except Exception:
            return None

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# 1. Load all data
all_races = []
for file in glob.glob('output/**/*.json', recursive=True):
    with open(file) as f:
        race = json.load(f)
        race['__file'] = file  # Track file for saving
        all_races.append(race)

# --- Normalization helper ---
def normalize(name):
    return name.strip().lower() if name else None

# Sort all_races by date (ascending)
all_races.sort(key=lambda r: parse_date(r.get('Date')) or datetime.min)

# 2. Hydrate features and build lookup tables in a single chronological pass
import bisect

horse_history = {}
trainer_history = {}
jockey_history = {}

def get_recent_runs(history, key, race_date, days=None, field=None, value=None, result=None):
    """
    history: dict mapping key to list of (date, runner), sorted by date ascending
    days: if set, only runs within this many days before race_date
    field/value: if set, only runs where runner[field] == value (normalized)
    result: if set, only runs where runner['Result'] == result
    Returns: list of (date, runner)
    """
    runs = history.get(key, [])
    if not runs:
        return []
    # Extract dates for bisect
    dates = [d for d, _ in runs if d]
    idx = bisect.bisect_left(dates, race_date)
    # Only consider runs before race_date
    runs_before = runs[:idx]
    if days is not None:
        cutoff = race_date - timedelta(days=days)
        # Find leftmost index where date > cutoff
        left = bisect.bisect_right(dates, cutoff, 0, idx)
        runs_before = runs[left:idx]
    # Now filter by field/value and/or result
    filtered = []
    for d, r in runs_before:
        if field and normalize(r.get(field)) != normalize(value):
            continue
        if result and r.get('Result') != result:
            continue
        filtered.append((d, r))
    return filtered

debug_sampled = set()

def debug_print(msg):
    # Print only for the first few horses/trainers/jockeys
    if len(debug_sampled) < 10:
        print(msg)
        debug_sampled.add(msg)

def sp_to_decimal(sp_str):
    if not sp_str or not isinstance(sp_str, str):
        return None
    sp_str = sp_str.strip().lower()
    if sp_str == 'sp' or sp_str == 'evens':
        return 2.0
    if '/' in sp_str:
        try:
            num, denom = sp_str.split('/')
            num = float(num)
            denom = float(denom)
            if denom == 0:
                return None
            return round(num / denom + 1, 3)
        except Exception:
            return None
    try:
        # Try to parse as float (e.g. if already decimal odds)
        return float(sp_str)
    except Exception:
        return None

def parse_distance_beaten(dist_str):
    if not dist_str or not isinstance(dist_str, str):
        return None
    dist = dist_str.strip().lower().replace('\u00bd', '1/2').replace('\u00bc', '1/4').replace('\u00be', '3/4')
    # Unicode fractions
    unicode_fractions = {
        '½': 0.5, '¼': 0.25, '¾': 0.75, '⅓': 1/3, '⅔': 2/3, '⅛': 0.125, '⅜': 0.375, '⅝': 0.625, '⅞': 0.875
    }
    for uf, val in unicode_fractions.items():
        if uf in dist:
            dist = dist.replace(uf, f' {val}')
    # Common abbreviations
    abbr = {
        'nk': 0.1, 'nck': 0.1, 'neck': 0.1,
        'hd': 0.05, 'head': 0.05,
        'shd': 0.02, 'short head': 0.02,
        'nse': 0.01, 'nose': 0.01,
        'dist': 30.0
    }
    for k, v in abbr.items():
        if dist == k:
            return v
    # Replace common unicode fractions
    dist = dist.replace(' 1/2', '.5').replace(' 1/4', '.25').replace(' 3/4', '.75')
    # Mixed fractions (e.g. '1 1/2', '2 1/4')
    import re
    match = re.match(r'^(\d+)\s+(\d)/(\d)$', dist)
    if match:
        whole, num, denom = match.groups()
        try:
            return float(whole) + float(num)/float(denom)
        except Exception:
            return None
    # Pure fraction (e.g. '1/2')
    match = re.match(r'^(\d+)/(\d+)$', dist)
    if match:
        num, denom = match.groups()
        try:
            return float(num)/float(denom)
        except Exception:
            return None
    # Decimal or integer
    try:
        return float(dist)
    except Exception:
        pass
    # If contains abbreviation as part (e.g. '2nk', 'nk', 'hd')
    for k, v in abbr.items():
        if dist.endswith(k):
            try:
                num = float(dist[:-len(k)].strip())
                return num + v
            except Exception:
                return v
    return None

import re
import numpy as np

def parse_weight(w):
    if not w or not isinstance(w, str):
        return np.nan
    if '-' in w:
        try:
            stones, lbs = w.split('-')
            return int(stones)*14 + int(lbs)
        except:
            return np.nan
    try:
        return int(w)
    except:
        return np.nan

def extract_classgrade_num(s):
    m = re.search(r'Class\s*(\d+)', str(s))
    return int(m.group(1)) if m else -1

def extract_prize_money(s):
    m = re.search(r'£([\d,]+)', str(s))
    return int(m.group(1).replace(',', '')) if m else -1

def parse_race_distance(distance_str):
    """Convert a string like '1m 2f' to total furlongs (1m=8f)."""
    miles = re.search(r'(\\d+)m', distance_str)
    furlongs = re.search(r'(\\d+)f', distance_str)
    total_f = 0
    if miles:
        total_f += int(miles.group(1)) * 8
    if furlongs:
        total_f += int(furlongs.group(1))
    return total_f

def parse_section_label(label, total_f):
    """
    Given a label like 'Start-9f', '9f-8f', or '1f-Finish', and the total race distance in furlongs,
    return the start and end points (in furlongs from the finish).
    """
    if label.startswith('Start-'):
        end = float(label.split('-')[1].replace('f',''))
        start = total_f
    elif label.endswith('-Finish'):
        start = float(label.split('-')[0].replace('f',''))
        end = 0.0
    else:
        start = float(label.split('-')[0].replace('f',''))
        end = float(label.split('-')[1].replace('f',''))
    return start, end

def add_sectional_features_to_runner(runner, total_f):
    sectionals = runner.get('SectionalTimesByLabel', {})
    if not sectionals:
        return

    section_speeds = []
    section_lengths = []
    section_labels = []
    total_distance = 0.0
    total_time = 0.0

    for label, time in sectionals.items():
        start, end = parse_section_label(label, total_f)
        length = abs(start - end)
        if length == 0 or time == 0:
            continue
        speed = length / time  # furlongs per second
        section_labels.append(label)
        section_lengths.append(length)
        section_speeds.append(speed)
        total_distance += length
        total_time += time

    runner['SectionalSpeeds'] = dict(zip(section_labels, section_speeds))
    runner['SectionalLengths'] = dict(zip(section_labels, section_lengths))
    runner['SectionalAverageSpeed'] = sum(section_speeds) / len(section_speeds) if section_speeds else None
    runner['SectionalMaxSpeed'] = max(section_speeds) if section_speeds else None
    runner['SectionalMinSpeed'] = min(section_speeds) if section_speeds else None
    runner['SectionalSpeedStd'] = float(np.std(section_speeds)) if section_speeds else None
    runner['TotalSectionalDistance'] = total_distance
    runner['TotalSectionalTime'] = total_time
    runner['OverallAverageSpeed'] = total_distance / total_time if total_time > 0 else None

    # Late pace: average speed in last 2 sections vs. first 2
    if len(section_speeds) >= 2:
        runner['LatePace'] = sum(section_speeds[-2:]) / 2
        runner['EarlyPace'] = sum(section_speeds[:2]) / 2
        runner['LateVsEarlyPace'] = runner['LatePace'] - runner['EarlyPace']

    # Acceleration: speed difference between each section
    runner['SectionalAccelerations'] = [
        section_speeds[i+1] - section_speeds[i]
        for i in range(len(section_speeds)-1)
    ]

for race in tqdm(all_races, desc='Hydrating races'):
    race_date = parse_date(race.get('Date'))
    total_f = parse_race_distance(race.get('Distance', ''))
    for runner in race['Runners']:
        name = normalize(runner.get('Name'))
        trainer = normalize(runner.get('Trainer'))
        jockey = normalize(runner.get('Jockey'))

        # Add decimal odds for SP
        runner['SP_Decimal'] = sp_to_decimal(runner.get('SP'))
        # Add numeric distance beaten
        runner['DistanceBeatenNum'] = parse_distance_beaten(runner.get('DistanceBeaten'))

        # Sectional time features
        add_sectional_features_to_runner(runner, total_f)

        # Hydrate WeightNum, ClassGradeNum, PrizeMoneyNum
        runner['WeightNum'] = parse_weight(runner.get('Weight'))
        runner['ClassGradeNum'] = extract_classgrade_num(runner.get('ClassGrade'))
        runner['PrizeMoneyNum'] = extract_prize_money(runner.get('PrizeMoney'))
        
        # Weight/Age context (will be completed in second pass after race-level calcs)
        runner['Age'] = runner.get('Age')  # Ensure age is available

        # Days since last run
        # Use bisect for efficient lookup
        last_runs = [d for d, _ in get_recent_runs(horse_history, name, race_date)]
        if name == "coconut splash":
            print(f"Hydrating Coconut Splash on {race.get('Date')}, previous runs: {last_runs}")
        debug_print(f"Horse {name}: {len(last_runs)} previous runs found before {race.get('Date')}")
        if last_runs:
            days_since = (race_date - max(last_runs)).days
        else:
            days_since = -1
        runner['DaysSinceLastRun'] = days_since

        # Trainer form (last 14 days)
        trainer_runs = get_recent_runs(trainer_history, trainer, race_date, days=14)
        debug_print(f"Trainer {trainer}: {len(trainer_runs)} runs in last 14 days before {race.get('Date')}")
        trainer_wins = sum(1 for d, r in trainer_runs if r.get('Result') == '1')
        runner['TrainerForm14'] = trainer_wins

        # Jockey form (last 14 days)
        jockey_runs = get_recent_runs(jockey_history, jockey, race_date, days=14)
        debug_print(f"Jockey {jockey}: {len(jockey_runs)} runs in last 14 days before {race.get('Date')}")
        jockey_wins = sum(1 for d, r in jockey_runs if r.get('Result') == '1')
        runner['JockeyForm14'] = jockey_wins

        # Jockey+Trainer combo stats (strike rate, runs, wins) for various periods
        for window in [7, 14, 30, 180]:
            combo_runs = []
            for race_list in trainer_history.get(trainer, []):
                d, r = race_list
                if d and d < race_date and (race_date - d).days <= window:
                    if normalize(r.get('Jockey')) == jockey:
                        combo_runs.append((d, r))
            n_runs = len(combo_runs)
            n_wins = sum(1 for d, r in combo_runs if r.get('Result') == '1')
            strike_rate = n_wins / n_runs if n_runs > 0 else 0.0
            runner[f'JockeyTrainerRuns_{window}d'] = n_runs
            runner[f'JockeyTrainerWins_{window}d'] = n_wins
            runner[f'JockeyTrainerStrikeRate_{window}d'] = strike_rate

        # --- Head-to-head record with today's field ---
        rivals = [normalize(r.get('Name')) for r in race['Runners'] if normalize(r.get('Name')) != name]
        head_to_head_beaten = 0
        head_to_head_lost = 0
        # For each rival, look for previous races where both ran
        for rival in rivals:
            prev_races = set([d for d, _ in horse_history.get(name, []) if d and d < race_date]) & set([d for d, _ in horse_history.get(rival, []) if d and d < race_date])
            for d in prev_races:
                # Get finishing positions (Result as int, lower is better)
                my_run = next((r for dd, r in horse_history.get(name, []) if dd == d), None)
                rival_run = next((r for dd, r in horse_history.get(rival, []) if dd == d), None)
                try:
                    my_pos = int(my_run.get('Result')) if my_run and my_run.get('Result') and my_run.get('Result').isdigit() else None
                    rival_pos = int(rival_run.get('Result')) if rival_run and rival_run.get('Result') and rival_run.get('Result').isdigit() else None
                except:
                    my_pos, rival_pos = None, None
                if my_pos and rival_pos:
                    if my_pos < rival_pos:
                        head_to_head_beaten += 1
                    elif my_pos > rival_pos:
                        head_to_head_lost += 1
        runner['HeadToHeadBeaten'] = head_to_head_beaten
        runner['HeadToHeadLost'] = head_to_head_lost

        # --- Class up/down indicator ---
        def extract_class_num(class_str):
            import re
            m = re.search(r'Class\s*(\d+)', str(class_str))
            return int(m.group(1)) if m else -1
        curr_class = extract_class_num(runner.get('ClassGrade'))
        prev_class = -1
        prev_runs = [r for d, r in horse_history.get(name, []) if d and d < race_date]
        if prev_runs:
            # Use most recent previous run
            prev_class = extract_class_num(prev_runs[-1].get('ClassGrade'))
        if curr_class > 0 and prev_class > 0:
            if curr_class < prev_class:
                class_change = -1  # Up in class (lower number)
            elif curr_class > prev_class:
                class_change = 1   # Down in class (higher number)
            else:
                class_change = 0   # Same class
        else:
            class_change = -99  # Unknown
        runner['ClassChange'] = class_change

        # --- Average beaten distance over last 3 and 5 runs ---
        prev_beaten = [r.get('DistanceBeatenNum') for d, r in get_recent_runs(horse_history, name, race_date) if r.get('DistanceBeatenNum') is not None]
        runner['AvgBeatenDist3'] = float(np.mean(prev_beaten[-3:])) if len(prev_beaten) >= 1 else -1
        runner['AvgBeatenDist5'] = float(np.mean(prev_beaten[-5:])) if len(prev_beaten) >= 1 else -1

        # --- Form Quality & Patterns ---
        all_prev_runs = get_recent_runs(horse_history, name, race_date)
        prev_positions = []
        for d, r in all_prev_runs:
            result = r.get('Result')
            if result and str(result).isdigit():
                prev_positions.append(int(result))
            elif result and str(result).upper() in ['F', 'U', 'P', 'R', 'UR', 'BD', 'RO']:
                prev_positions.append(99)  # Non-completion codes
        
        if len(prev_positions) >= 2:
            runner['FormStdDev'] = float(np.std(prev_positions))
        else:
            runner['FormStdDev'] = -1
        
        # Exponentially weighted average (recent runs weighted more)
        if prev_positions:
            weights = np.exp(np.linspace(-1, 0, len(prev_positions)))
            runner['FormWeightedAvg'] = float(np.average(prev_positions, weights=weights))
        else:
            runner['FormWeightedAvg'] = -1
        
        # Win strike rates
        wins_5 = sum(1 for p in prev_positions[-5:] if p == 1)
        wins_10 = sum(1 for p in prev_positions[-10:] if p == 1)
        wins_20 = sum(1 for p in prev_positions[-20:] if p == 1)
        runner['WinStrikeRate5'] = wins_5 / min(5, len(prev_positions)) if prev_positions else 0.0
        runner['WinStrikeRate10'] = wins_10 / min(10, len(prev_positions)) if prev_positions else 0.0
        runner['WinStrikeRate20'] = wins_20 / min(20, len(prev_positions)) if prev_positions else 0.0
        
        # Place strike rates (top 3)
        places_5 = sum(1 for p in prev_positions[-5:] if p <= 3)
        places_10 = sum(1 for p in prev_positions[-10:] if p <= 3)
        runner['PlaceStrikeRate5'] = places_5 / min(5, len(prev_positions)) if prev_positions else 0.0
        runner['PlaceStrikeRate10'] = places_10 / min(10, len(prev_positions)) if prev_positions else 0.0
        
        # Best/worst positions
        recent_5 = prev_positions[-5:] if len(prev_positions) >= 5 else prev_positions
        if recent_5:
            runner['BestPosition5'] = int(min(recent_5))
            runner['WorstPosition5'] = int(max(recent_5))
        else:
            runner['BestPosition5'] = -1
            runner['WorstPosition5'] = -1
        
        # Percentage of top-3 finishes
        if prev_positions:
            runner['PercentageTop3Finishes'] = sum(1 for p in prev_positions if p <= 3) / len(prev_positions)
        else:
            runner['PercentageTop3Finishes'] = 0.0
        
        # Average finishing position
        runner['AvgFinishPosition5'] = float(np.mean(prev_positions[-5:])) if len(prev_positions) >= 1 else -1
        runner['AvgFinishPosition10'] = float(np.mean(prev_positions[-10:])) if len(prev_positions) >= 1 else -1
        
        # Form trend (linear regression slope over last 5 positions)
        # Negative slope = improving (lower positions = better)
        if len(prev_positions) >= 5:
            recent_5_positions = prev_positions[-5:]
            x = np.arange(len(recent_5_positions))
            coeffs = np.polyfit(x, recent_5_positions, 1)
            runner['FormTrend'] = float(coeffs[0])  # Slope
        else:
            runner['FormTrend'] = 0.0

        # --- Course/Distance/Going Winner (has won at this track/distance/going before) ---
        def has_won_at(field, value):
            for d, r in get_recent_runs(horse_history, name, race_date, field=field, value=value, result='1'):
                return 1
            return 0
        runner['CourseWinner'] = has_won_at('Track', race.get('Track'))
        runner['DistanceWinner'] = has_won_at('Distance', race.get('Distance'))
        runner['GoingWinner'] = has_won_at('Going', race.get('Going'))

        # --- Track/Distance/Going Win Rate ---
        def win_rate_at(field, value):
            runs = [r for d, r in get_recent_runs(horse_history, name, race_date, field=field, value=value)]
            wins = [r for r in runs if r.get('Result') == '1']
            return len(wins)/len(runs) if runs else 0.0
        runner['TrackWinRate'] = win_rate_at('Track', race.get('Track'))
        runner['DistanceWinRate'] = win_rate_at('Distance', race.get('Distance'))
        runner['GoingWinRate'] = win_rate_at('Going', race.get('Going'))
        
        # --- Performance Patterns ---
        # Average winning margin
        win_margins = [r.get('DistanceBeatenNum') for d, r in all_prev_runs 
                       if r.get('Result') == '1' and r.get('DistanceBeatenNum') is not None]
        runner['AvgWinMargin'] = float(np.mean(win_margins)) if win_margins else -1
        
        # Average defeat margin
        defeat_margins = [r.get('DistanceBeatenNum') for d, r in all_prev_runs 
                          if r.get('Result') != '1' and r.get('DistanceBeatenNum') is not None]
        runner['AvgDefeatMargin'] = float(np.mean(defeat_margins)) if defeat_margins else -1
        
        # Average position at track/distance/going/class
        track_positions = [int(r.get('Result')) for d, r in all_prev_runs 
                           if normalize(r.get('Track')) == normalize(race.get('Track')) 
                           and r.get('Result') and str(r.get('Result')).isdigit()]
        runner['AvgPositionAtTrack'] = float(np.mean(track_positions)) if track_positions else -1
        
        distance_positions = [int(r.get('Result')) for d, r in all_prev_runs 
                              if normalize(r.get('Distance')) == normalize(race.get('Distance'))
                              and r.get('Result') and str(r.get('Result')).isdigit()]
        runner['AvgPositionAtDistance'] = float(np.mean(distance_positions)) if distance_positions else -1
        
        going_positions = [int(r.get('Result')) for d, r in all_prev_runs 
                           if normalize(r.get('Going')) == normalize(race.get('Going'))
                           and r.get('Result') and str(r.get('Result')).isdigit()]
        runner['AvgPositionOnGoing'] = float(np.mean(going_positions)) if going_positions else -1
        
        curr_class = extract_classgrade_num(runner.get('ClassGrade'))
        class_positions = [int(r.get('Result')) for d, r in all_prev_runs 
                           if extract_classgrade_num(r.get('ClassGrade')) == curr_class
                           and r.get('Result') and str(r.get('Result')).isdigit()]
        runner['AvgPositionInClass'] = float(np.mean(class_positions)) if class_positions else -1

        # --- First run after 60+ day layoff ---
        prev_run_dates = [d for d, _ in get_recent_runs(horse_history, name, race_date)]
        runner['FirstRunAfter60Layoff'] = 1 if runner['DaysSinceLastRun'] >= 60 and (len(prev_run_dates) == 0 or (len(horse_history.get(name, [])) > 0 and (race_date - max(prev_run_dates)).days >= 60)) else 0

        # --- Layoff buckets ---
        dsr = runner['DaysSinceLastRun']
        if dsr < 0:
            layoff_bucket = 'NeverRan'
        elif dsr < 15:
            layoff_bucket = '<15'
        elif dsr < 31:
            layoff_bucket = '15-30'
        elif dsr < 61:
            layoff_bucket = '31-60'
        else:
            layoff_bucket = '>60'
        runner['LayoffBucket'] = layoff_bucket

        # --- Draw vs. Winners (has this draw previously won at this track/distance?) ---
        todays_draw = runner.get('Draw')
        prev_win_draws = [r.get('Draw') for d, r in get_recent_runs(horse_history, name, race_date, field=None, value=None, result='1') if normalize(r.get('Track')) == normalize(race.get('Track')) and normalize(r.get('Distance')) == normalize(race.get('Distance'))]
        runner['DrawVsWinners'] = 1 if todays_draw is not None and todays_draw in prev_win_draws else 0

        # --- Jockey/Trainer Change ---
        prev_runs = [r for d, r in horse_history.get(name, []) if d and d < race_date]
        if prev_runs:
            prev_jockey = normalize(prev_runs[-1].get('Jockey'))
            prev_trainer = normalize(prev_runs[-1].get('Trainer'))
        else:
            prev_jockey = prev_trainer = None
        runner['JockeyChange'] = 1 if prev_jockey and normalize(runner.get('Jockey')) != prev_jockey else 0
        runner['TrainerChange'] = 1 if prev_trainer and normalize(runner.get('Trainer')) != prev_trainer else 0

        # --- Gear/Equipment Features ---
        current_gear = normalize(runner.get('Gear')) or ''
        prev_gear = normalize(prev_runs[-1].get('Gear')) if prev_runs else None or ''
        runner['GearChange'] = 1 if prev_gear and current_gear != prev_gear else 0
        
        # First time gear flags
        current_gear_lower = current_gear.lower()
        prev_gear_lower = prev_gear.lower() if prev_gear else ''
        runner['FirstTimeBlinkers'] = 1 if 'blinker' in current_gear_lower and 'blinker' not in prev_gear_lower else 0
        runner['FirstTimeTongueTie'] = 1 if 'tongue' in current_gear_lower and 'tongue' not in prev_gear_lower else 0
        runner['GearRemoved'] = 1 if prev_gear and not current_gear else 0
        
        # Days since gear change
        days_since_gear_change = -1
        for d, r in reversed(all_prev_runs):
            hist_gear = normalize(r.get('Gear')) or ''
            if hist_gear != current_gear:
                days_since_gear_change = (race_date - d).days
                break
        runner['DaysSinceGearChange'] = days_since_gear_change

        # --- OR Change and OR vs. Race Average ---
        try:
            curr_or = int(runner.get('OfficialRating')) if runner.get('OfficialRating') and str(runner.get('OfficialRating')).isdigit() else -1
        except:
            curr_or = -1
        prev_or = -1
        if prev_runs:
            try:
                prev_or = int(prev_runs[-1].get('OfficialRating')) if prev_runs[-1].get('OfficialRating') and str(prev_runs[-1].get('OfficialRating')).isdigit() else -1
            except:
                prev_or = -1
        runner['ORChange'] = curr_or - prev_or if curr_or != -1 and prev_or != -1 else -99
        # OR vs. Race Average
        or_list = []
        for r in race['Runners']:
            try:
                or_val = int(r.get('OfficialRating')) if r.get('OfficialRating') and str(r.get('OfficialRating')).isdigit() else None
                if or_val is not None:
                    or_list.append(or_val)
            except:
                pass
        race_avg_or = float(np.mean(or_list)) if or_list else -1
        runner['ORvsRaceAvg'] = curr_or - race_avg_or if curr_or != -1 and race_avg_or != -1 else -99
        
        # --- Rating Trends ---
        # Get historical ORs
        hist_ors = []
        for d, r in all_prev_runs:
            try:
                or_val = int(r.get('OfficialRating')) if r.get('OfficialRating') and str(r.get('OfficialRating')).isdigit() else None
                if or_val is not None:
                    hist_ors.append(or_val)
            except:
                pass
        
        # OR Trend (slope over last 5 runs)
        if len(hist_ors) >= 5:
            recent_5_ors = hist_ors[-5:]
            x = np.arange(len(recent_5_ors))
            coeffs = np.polyfit(x, recent_5_ors, 1)
            runner['ORTrend5'] = float(coeffs[0])  # Slope
        else:
            runner['ORTrend5'] = 0.0
        
        # OR Volatility (std dev over last 10 runs)
        if len(hist_ors) >= 2:
            recent_10_ors = hist_ors[-10:]
            runner['ORVolatility'] = float(np.std(recent_10_ors))
        else:
            runner['ORVolatility'] = -1
        
        # Days since peak OR
        if hist_ors and curr_or > 0:
            peak_or = max(hist_ors)
            if peak_or == curr_or:
                runner['DaysSincePeakOR'] = 0
            else:
                # Find the date of peak OR
                for d, r in reversed(all_prev_runs):
                    try:
                        or_val = int(r.get('OfficialRating')) if r.get('OfficialRating') and str(r.get('OfficialRating')).isdigit() else None
                        if or_val == peak_or:
                            runner['DaysSincePeakOR'] = (race_date - d).days
                            break
                    except:
                        pass
                else:
                    runner['DaysSincePeakOR'] = -1
        else:
            runner['DaysSincePeakOR'] = -1
        
        # Class move frequency (% of runs with class change)
        if len(all_prev_runs) >= 2:
            class_changes = 0
            prev_class = None
            for d, r in all_prev_runs:
                run_class = extract_classgrade_num(r.get('ClassGrade'))
                if prev_class is not None and run_class > 0 and run_class != prev_class:
                    class_changes += 1
                prev_class = run_class if run_class > 0 else prev_class
            runner['ClassMoveFrequency'] = class_changes / len(all_prev_runs) if len(all_prev_runs) > 0 else 0.0
        else:
            runner['ClassMoveFrequency'] = 0.0

    # --- Second pass: Race-level features (after all runners processed) ---
    # Market/Betting Features
    sp_decimals = [(i, r.get('SP_Decimal')) for i, r in enumerate(race['Runners']) if r.get('SP_Decimal') is not None]
    if sp_decimals:
        # Sort by SP_Decimal (ascending = lower odds = favorite)
        sp_decimals_sorted = sorted(sp_decimals, key=lambda x: x[1])
        sp_rank_map = {idx: rank+1 for rank, (idx, _) in enumerate(sp_decimals_sorted)}
        avg_sp = float(np.mean([sp for _, sp in sp_decimals]))
        
        for idx, runner in enumerate(race['Runners']):
            runner['SP_Rank'] = sp_rank_map.get(idx, -1)
            runner['IsFavorite'] = (sp_rank_map.get(idx) == 1) if idx in sp_rank_map else False
            runner['IsSecondFavorite'] = (sp_rank_map.get(idx) == 2) if idx in sp_rank_map else False
            runner['SP_Percentile'] = sp_rank_map.get(idx) / len(sp_decimals) if idx in sp_rank_map else -1
            runner['SPvsRaceAvg'] = runner.get('SP_Decimal', 0) - avg_sp if runner.get('SP_Decimal') is not None else -99
    else:
        for runner in race['Runners']:
            runner['SP_Rank'] = -1
            runner['IsFavorite'] = False
            runner['IsSecondFavorite'] = False
            runner['SP_Percentile'] = -1
            runner['SPvsRaceAvg'] = -99

    # Field Composition Features
    field_size = len(race['Runners'])
    or_values = [int(r.get('OfficialRating')) for r in race['Runners'] 
                 if r.get('OfficialRating') and str(r.get('OfficialRating')).isdigit()]
    field_quality_avg_or = float(np.mean(or_values)) if or_values else -1
    field_quality_std_or = float(np.std(or_values)) if or_values else -1
    
    # Create OR rank map
    or_ranked = [(i, int(r.get('OfficialRating'))) for i, r in enumerate(race['Runners'])
                  if r.get('OfficialRating') and str(r.get('OfficialRating')).isdigit()]
    or_ranked_sorted = sorted(or_ranked, key=lambda x: x[1], reverse=True)
    or_rank_map = {idx: rank+1 for rank, (idx, _) in enumerate(or_ranked_sorted)}
    
    for idx, runner in enumerate(race['Runners']):
        runner['FieldSize'] = field_size
        runner['FieldQualityAvgOR'] = field_quality_avg_or
        runner['FieldQualityStdOR'] = field_quality_std_or
        runner['ORRankInField'] = or_rank_map.get(idx, -1)
        
        curr_or = int(runner.get('OfficialRating')) if runner.get('OfficialRating') and str(runner.get('OfficialRating')).isdigit() else -1
        if curr_or > 0 and or_values:
            lower_ors = [o for o in or_values if o < curr_or]
            runner['PercentageWithLowerOR'] = len(lower_ors) / len(or_values) if or_values else 0
        else:
            runner['PercentageWithLowerOR'] = -1

    # Draw Analysis Features
    for runner in race['Runners']:
        draw = runner.get('Draw')
        if draw is not None and field_size > 0:
            runner['DrawPercentile'] = draw / field_size
            if draw / field_size <= 0.33:
                runner['DrawPosition'] = 'Inside'
            elif draw / field_size <= 0.67:
                runner['DrawPosition'] = 'Middle'
            else:
                runner['DrawPosition'] = 'Outside'
            runner['DrawInTopQuartile'] = (draw / field_size <= 0.25)
            runner['DrawInBottomQuartile'] = (draw / field_size >= 0.75)
        else:
            runner['DrawPercentile'] = -1
            runner['DrawPosition'] = 'Unknown'
            runner['DrawInTopQuartile'] = False
            runner['DrawInBottomQuartile'] = False
    
    # Weight & Age Context Features
    weights = [r.get('WeightNum') for r in race['Runners'] if r.get('WeightNum') and not np.isnan(r.get('WeightNum'))]
    avg_weight = float(np.mean(weights)) if weights else -1
    
    # Optimal ages by distance (in furlongs)
    def get_optimal_age_for_distance(distance_f):
        if distance_f <= 7:  # 5-7f: sprint
            return 4
        elif distance_f <= 12:  # 1m-1m4f: mile
            return 5
        else:  # 1m6f+: staying
            return 6
    
    optimal_age = get_optimal_age_for_distance(total_f)
    
    for idx, runner in enumerate(race['Runners']):
        weight_num = runner.get('WeightNum')
        age = runner.get('Age')
        
        # Weight vs race average
        if weight_num and not np.isnan(weight_num) and avg_weight > 0:
            runner['WeightVsRaceAvg'] = float(weight_num - avg_weight)
            # Weight percentile
            lower_weights = [w for w in weights if w < weight_num]
            runner['WeightPercentile'] = len(lower_weights) / len(weights) if weights else -1
        else:
            runner['WeightVsRaceAvg'] = -99
            runner['WeightPercentile'] = -1
        
        # Age vs optimal
        if age:
            runner['AgeVsOptimalForDistance'] = float(age - optimal_age)
            # Weight per age
            if weight_num and not np.isnan(weight_num):
                runner['WeightPerAge'] = float(weight_num / age)
            else:
                runner['WeightPerAge'] = -1
        else:
            runner['AgeVsOptimalForDistance'] = -99
            runner['WeightPerAge'] = -1
    
    # Running Style Features (from Notes)
    def parse_running_style(notes):
        if not notes:
            return {
                'RunStyle_FrontRunner': False,
                'RunStyle_HoldUp': False,
                'RunStyle_Closer': False,
                'TroubledTrip': False,
                'WideTrip': False,
                'ClearRun': False
            }
        notes_lower = notes.lower()
        return {
            'RunStyle_FrontRunner': any(keyword in notes_lower for keyword in ['led', 'prominent', 'always prominent', 'made all']),
            'RunStyle_HoldUp': any(keyword in notes_lower for keyword in ['held up', 'rear', 'waited', 'towards rear']),
            'RunStyle_Closer': any(keyword in notes_lower for keyword in ['headway late', 'stayed on', 'ran on', 'finished well', 'strong finish']),
            'TroubledTrip': any(keyword in notes_lower for keyword in ['hampered', 'short of room', 'checked', 'interfered', 'squeezed', 'impeded']),
            'WideTrip': any(keyword in notes_lower for keyword in ['raced wide', 'wide throughout', 'wide on']),
            'ClearRun': any(keyword in notes_lower for keyword in ['smooth', 'travelled well', 'good position', 'travelled strongly'])
        }
    
    front_runner_count = 0
    closer_count = 0
    
    for runner in race['Runners']:
        style_features = parse_running_style(runner.get('Notes'))
        for key, value in style_features.items():
            runner[key] = value
        
        if style_features['RunStyle_FrontRunner']:
            front_runner_count += 1
        if style_features['RunStyle_Closer']:
            closer_count += 1
    
    # Pace Context Features
    for runner in race['Runners']:
        runner['FrontRunnerCount'] = front_runner_count
        runner['CloserCount'] = closer_count
        
        # Pace advantage calculation
        # High front runners + this is closer = advantage
        # Low front runners + this is front runner = advantage
        pace_advantage = 0.0
        if runner.get('RunStyle_Closer') and front_runner_count >= 3:
            pace_advantage = 1.0
        elif runner.get('RunStyle_FrontRunner') and front_runner_count <= 2:
            pace_advantage = 1.0
        elif runner.get('RunStyle_HoldUp') and closer_count >= 3:
            pace_advantage = 0.5
        runner['PaceAdvantage'] = pace_advantage

    # --- Third pass: Add to history (must be after all features calculated) ---
    for runner in race['Runners']:
        name = normalize(runner.get('Name'))
        trainer = normalize(runner.get('Trainer'))
        jockey = normalize(runner.get('Jockey'))
        
        # After hydration, add this run to history for future lookups
        # Always insert in sorted order by date
        if name:
            horse_history.setdefault(name, [])
            insert_list = horse_history[name]
            idx = bisect.bisect_right([d for d, _ in insert_list], race_date)
            insert_list.insert(idx, (race_date, runner))
        if trainer:
            trainer_history.setdefault(trainer, [])
            insert_list = trainer_history[trainer]
            idx = bisect.bisect_right([d for d, _ in insert_list], race_date)
            insert_list.insert(idx, (race_date, runner))
        if jockey:
            jockey_history.setdefault(jockey, [])
            insert_list = jockey_history[jockey]
            idx = bisect.bisect_right([d for d, _ in insert_list], race_date)
            insert_list.insert(idx, (race_date, runner))

# 4. Save back to new directory
for race in tqdm(all_races, desc='Saving hydrated races'):
    file = race['__file']
    del race['__file']
    # Map from output/... to output_hydrated/...
    new_file = file.replace('output/', 'output_hydrated/', 1)
    ensure_dir(os.path.dirname(new_file))
    with open(new_file, 'w') as f:
        json.dump(race, f, indent=2)

print("Hydration complete! Saved to output_hydrated/")
