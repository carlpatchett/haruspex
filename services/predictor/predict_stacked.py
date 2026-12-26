import os
import glob
import json
import numpy as np
import pandas as pd
import joblib
from features import feature_cols
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder, StandardScaler

import sys
# --- CONFIG ---
if len(sys.argv) > 1:
    RACE_DIR = sys.argv[1]
else:
    RACE_DIR = 'todays_runners'  # default directory
RF_PATH = 'models/horse_racing_model_random_forest.pkl'
LGBM_PATH = 'models/horse_racing_model_lightgbm.pkl'
KERAS_PATH = 'models/horse_racing_model_keras.h5'
META_PATH = 'models/stacked_meta_model.joblib'

# --- LOAD MODELS ---
rf = joblib.load(RF_PATH)
if isinstance(rf, dict) and 'model' in rf:
    rf = rf['model']
lgbm = joblib.load(LGBM_PATH)
if isinstance(lgbm, dict) and 'model' in lgbm:
    lgbm = lgbm['model']
keras_model = load_model(KERAS_PATH)
meta_model = joblib.load(META_PATH)

# --- COLLECT RACE FILES (recursive) ---
race_files = sorted(glob.glob(os.path.join(RACE_DIR, '**', '*.json'), recursive=True))
all_race_results = []
locks = []

import re
from collections import defaultdict

def parse_race_info(race_file, race_json):
    # Try to extract date, track, and time from the path
    # Example: 2025_04_26/2025-04-26/Doncaster/16:40.json
    path_parts = os.path.normpath(race_file).split(os.sep)
    date, track, time = None, None, None
    # Look for YYYY-MM-DD or YYYY_MM_DD in path
    for part in path_parts:
        if re.match(r'\d{4}[-_]\d{2}[-_]\d{2}', part):
            date = part.replace('_', '-')
    # Track is likely the folder before the file (if not a date)
    if len(path_parts) >= 2:
        maybe_track = path_parts[-2]
        if not re.match(r'\d{4}[-_]\d{2}[-_]\d{2}', maybe_track):
            track = maybe_track
    # Time from filename
    base = os.path.basename(race_file)
    time = os.path.splitext(base)[0]
    # Fallbacks from JSON
    if not date:
        date = race_json.get('RaceDate', None)
    if not track:
        track = race_json.get('Track', None)
    if not time:
        time = race_json.get('RaceTime', None)
    # Compose race_id
    race_id = f"{date or 'unknown'}_{track or 'unknown'}_{time or 'unknown'}"
    return date or 'unknown', track or 'unknown', time or 'unknown', race_id

all_race_results = []
locks = []
locks_by_date = defaultdict(list)

for race_file in race_files:
    with open(race_file) as f:
        race_json = json.load(f)
    runners = race_json['Runners']
    df = pd.DataFrame(runners)
    # Ensure all feature_cols are present
    for col in feature_cols:
        if col not in df.columns:
            if col.lower().startswith('notes_') or col in ['Track', 'Going', 'RaceType', 'ClassGrade', 'AgeRange', 'PrizeMoney', 'LayoffBucket']:
                df[col] = ''
            else:
                df[col] = -1
    X = df[feature_cols].copy()
    # Label encode object columns
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    # Predict with base models
    rf_probs = rf.predict_proba(X_scaled)[:, 1]
    lgbm_probs = lgbm.predict_proba(X_scaled)[:, 1]
    keras_probs = keras_model.predict(X_scaled).reshape(-1)
    # Stack for meta-model
    stacked_X = np.column_stack([rf_probs, lgbm_probs, keras_probs])
    if np.isnan(stacked_X).any():
        print(f"Warning: NaNs found in stacked features for {race_file}. Imputing with 0.5.")
        stacked_X = np.nan_to_num(stacked_X, nan=0.5)
    win_probs = meta_model.predict_proba(stacked_X)[:, 1]
    # Sort horses by win_probs
    horses = df['Name'].tolist() if 'Name' in df.columns else [f'Horse{i}' for i in range(len(win_probs))]
    sorted_idx = np.argsort(-win_probs)
    sorted_horses = [(horses[i], win_probs[i]) for i in sorted_idx]
    date, track, time, race_id = parse_race_info(race_file, race_json)
    all_race_results.append({
        'race_id': race_id,
        'date': date,
        'track': track,
        'time': time,
        'sorted_horses': sorted_horses
    })
    # Lock candidate
    if len(sorted_horses) >= 2:
        top, second = sorted_horses[0], sorted_horses[1]
        margin = top[1] - second[1]
        lock = {'race_id': race_id, 'date': date, 'track': track, 'time': time, 'horse': top[0], 'prob': top[1], 'margin': margin}
        locks.append(lock)
        locks_by_date[date].append(lock)

# --- OUTPUT ---
for result in all_race_results:
    print(f"Race: {result['race_id']}")
    for name, prob in result['sorted_horses']:
        print(f"  {name}: {prob:.2%}")
    print()

# Top 5 locks per day
locks_top5_per_day = {}
for date, locklist in locks_by_date.items():
    top5 = sorted(locklist, key=lambda x: -x['margin'])[:5]
    locks_top5_per_day[date] = top5

print("Top 5 Locks Per Day:")
for date, top5 in locks_top5_per_day.items():
    print(f"{date}:")
    for lock in top5:
        print(f"  {lock['horse']} in {lock['race_id']}: {lock['prob']:.2%} (margin: {lock['margin']:.2%})")

import json
import os

def safe_filename(s):
    return s.replace(':', '_').replace(' ', '_').replace('-', '_').replace('/', '_')

# Save each race's predictions to predictions/YYYY_MM_DD/Track/HH_MM.json
for result in all_race_results:
    date = safe_filename(result['date'])
    track = safe_filename(result['track'])
    time = safe_filename(result['time'])
    outdir = os.path.join('predictions', date, track)
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f'{time}.json')
    race_obj = {
        'race_id': result['race_id'],
        'date': result['date'],
        'track': result['track'],
        'time': result['time'],
        'sorted_horses': [
            {'name': name, 'prob': prob}
            for name, prob in result['sorted_horses']
        ]
    }
    with open(outpath, 'w') as f:
        json.dump(race_obj, f, indent=2)

# Save top 5 picks per day to predictions/YYYY_MM_DD/top_predictions.json
for date, top5 in locks_top5_per_day.items():
    outdir = os.path.join('predictions', safe_filename(date))
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, 'top_predictions.json')
    with open(outpath, 'w') as f:
        json.dump({'top_5_locks': top5}, f, indent=2)

# Also save the global summary as before
output = {
    'races': [
        {
            'race_id': result['race_id'],
            'date': result['date'],
            'track': result['track'],
            'time': result['time'],
            'sorted_horses': [
                {'name': name, 'prob': prob}
                for name, prob in result['sorted_horses']
            ]
        }
        for result in all_race_results
    ],
    'top_5_locks_per_day': locks_top5_per_day
}
with open('stacked_predictions.json', 'w') as f:
    json.dump(output, f, indent=2)
print("\nSaved all predictions to per-race and per-day files in ./predictions, and summary to stacked_predictions.json")
