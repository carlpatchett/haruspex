import json
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import sys
import argparse
import os
import glob

# --- Load model and preprocessing objects ---
model = tf.keras.models.load_model('models/horse_racing_model_keras.h5')
with open('models/encoders/keras_label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)
with open('models/encoders/keras_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('models/encoders/keras_feature_cols.pkl', 'rb') as f:
    feature_cols = pickle.load(f)

import os
import glob

def process_race_file(race_json):
    with open(race_json, 'r') as f:
        race = json.load(f)
    df = pd.DataFrame(race['Runners'])
    print(f"\n===== {race_json} DataFrame after loading =====")
    print(df.head())
    print(f"Columns after loading: {list(df.columns)}")
    # --- Ensure Name, Jockey, Trainer columns exist ---
    for col in ['Name', 'Jockey', 'Trainer']:
        if col not in df.columns:
            df[col] = ''
    # --- Store original string values before encoding ---
    for col in ['Name', 'Jockey', 'Trainer']:
        df[col + '_orig'] = df[col]
    # --- Ensure all required features are present ---
    missing = [col for col in feature_cols if col not in df.columns]
    for col in missing:
        df[col] = '' if col in label_encoders else -1
    # --- Always encode columns in label_encoders ---
    for col, le in label_encoders.items():
        if col not in df.columns:
            df[col] = ''
        # Convert to string for encoding
        df[col] = df[col].astype(str)
        known_classes = set(le.classes_)
        df[col] = df[col].apply(lambda x: x if x in known_classes else '<UNK>')
        if '<UNK>' not in le.classes_:
            le.classes_ = np.append(le.classes_, '<UNK>')
        df[col] = le.transform(df[col])
    # --- Fill missing numeric values for non-categorical feature columns only ---
    for col in feature_cols:
        if col not in label_encoders:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1)
    # --- Ensure correct feature order and type ---
    X = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(-1).astype(np.float32).to_numpy()
    # --- Scale features ---
    X = scaler.transform(X)
    # --- Predict ---
    preds = model.predict(X).flatten()
    df['prediction'] = preds
    sum_preds = preds.sum()
    if sum_preds > 0:
        probabilities = preds / sum_preds
    else:
        probabilities = np.full_like(preds, 1.0 / len(preds))  # fallback: uniform
    df['probability'] = probabilities
    winner = df.loc[df['prediction'].idxmax()]
    print(f"===== Winner row for {race_json} =====")
    print(winner)
    print("====================================\n")
    print(f"{race_json}: Predicted winner: {winner['Name_orig']} (score: {winner['prediction']:.4f})")
    # Collect winner info for JSON output
    winner_info = {
        'race_file': race_json,
        'winner_name': str(winner['Name_orig']),
        'winner_prediction': float(winner['prediction']),
        'jockey': str(winner['Jockey_orig']) if 'Jockey_orig' in winner else None,
        'trainer': str(winner['Trainer_orig']) if 'Trainer_orig' in winner else None
    }
    # Collect all runners' probabilities (as percentages)
    runners_probs = []
    for _, row in df.iterrows():
        runners_probs.append({
            'name': str(row['Name_orig']),
            'jockey': str(row['Jockey_orig']),
            'trainer': str(row['Trainer_orig']),
            'probability': round(float(row['probability']) * 100, 1)
        })
    # Sort runners descending by probability
    runners_probs.sort(key=lambda x: x['probability'], reverse=True)
    return winner_info, {
        'race_file': race_json,
        'runners': runners_probs
    }

if __name__ == "__main__":
    import json as pyjson
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Race JSON file or directory')
    args = parser.parse_args()

    if os.path.isdir(args.input):
        race_files = glob.glob(f'{args.input}/**/*.json', recursive=True)
    else:
        race_files = [args.input]

    winners = []
    all_probs = []
    for race_json in race_files:
        try:
            winner, probs = process_race_file(race_json)
            winners.append(winner)
            all_probs.append(probs)
        except Exception as e:
            print(f'Error processing {race_json}: {e}')

    with open('tf_prediction.json', 'w') as f:
        pyjson.dump(winners, f, indent=2)
    print(f'All predicted winners written to tf_prediction.json ({len(winners)} races)')

    # --- Compute summary: 5 best bets by confidence gap ---
    summary = []
    for race in all_probs:
        runners = race['runners']
        if len(runners) < 2:
            continue
        top = runners[0]
        second = runners[1]
        confidence_gap = round(top['probability'] - second['probability'], 1)
        summary.append({
            'race_file': race['race_file'],
            'winner': top['name'],
            'probability': top['probability'],
            'runner_up': second['name'],
            'runner_up_probability': second['probability'],
            'confidence_gap': confidence_gap,
            'jockey': top['jockey'],
            'trainer': top['trainer']
        })
    # Sort summary by confidence_gap descending and take top 5
    summary = sorted(summary, key=lambda x: x['confidence_gap'], reverse=True)[:5]
    # Output combined JSON with summary and all races
    output_json = {
        'summary': summary,
        'races': all_probs
    }
    with open('tf_probabilities.json', 'w') as f:
        pyjson.dump(output_json, f, indent=2)
    print(f'All runner probabilities written to tf_probabilities.json ({len(all_probs)} races, with summary)')
