#!/usr/bin/env python3
"""
Incremental Hydration Script
Only hydrates files that haven't been hydrated yet by checking if output file exists
"""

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
            return datetime.fromisoformat(date_str)
        except Exception:
            return None

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# Get input/output directories from environment or use defaults
INPUT_DIR = os.getenv('INPUT_DIR', '../../data/raw')
OUTPUT_DIR = os.getenv('OUTPUT_DIR', 'output_hydrated')

print(f"Checking for unhydrated files in: {INPUT_DIR}")
print(f"Output directory: {OUTPUT_DIR}")

# Find files that need hydration
files_to_hydrate = []
already_hydrated = 0

for file in glob.glob(f'{INPUT_DIR}/**/*.json', recursive=True):
    # Calculate what the output file path would be
    output_file = file.replace(INPUT_DIR, OUTPUT_DIR)
    
    if os.path.exists(output_file):
        already_hydrated += 1
    else:
        files_to_hydrate.append(file)

print(f"\n📊 Status:")
print(f"  ✓ Already hydrated: {already_hydrated} files")
print(f"  🔄 Need hydration: {len(files_to_hydrate)} files")

if len(files_to_hydrate) == 0:
    print("\n✨ All files already hydrated!")
    exit(0)

print(f"\n🚀 Starting hydration of {len(files_to_hydrate)} files...")

# Load all races (including already hydrated ones for lookback)
all_races = []
for file in glob.glob(f'{INPUT_DIR}/**/*.json', recursive=True):
    with open(file) as f:
        race = json.load(f)
        race['__file'] = file
        all_races.append(race)

# Load and execute the hydration logic from hydrate_output.py
# (All the feature engineering logic)
exec(open('hydrate_output.py').read().replace(
    "for file in glob.glob('output/**/*.json', recursive=True):",
    "pass  # Skip - we loaded files above"
).replace(
    "all_races = []",
    "# all_races already loaded above"
))

print(f"\n✅ Hydration complete!")
print(f"   Hydrated {len(files_to_hydrate)} new files")
print(f"   Total hydrated files: {already_hydrated + len(files_to_hydrate)}")

