import sys
import json
import os
import pandas as pd
import joblib

# Import your model and any necessary encoders or utilities
from features import feature_cols

def predict_race(race_json_path, model, label_encoders, save_csv=False):
    print("=== DEBUG: predict_winners.py is up to date ===")
    with open(race_json_path, 'r') as f:
        race = json.load(f)
    df = pd.DataFrame(race['Runners'])
    # Ensure all required features are present
    missing = [col for col in feature_cols if col not in df.columns]
    for col in missing:
        if col in label_encoders:
            df[col] = ''  # Use empty string for categorical columns
        else:
            df[col] = -1  # Use -1 for numeric columns
    X = df[feature_cols].copy()
    # --- CatBoost: ensure categorical features are string and handle missing/placeholder values ---
    cat_features = [
        'Track', 'Distance', 'Going', 'Name', 'Jockey', 'Trainer', 'Gear', 'GearRaw', 'ClassGrade', 'RaceType', 'AgeRange', 'PrizeMoney',
        'Notes_RanOn', 'Notes_Led', 'Notes_StayedOn', 'Notes_Weakened', 'Notes_Prominent', 'Notes_HeldUp', 'Notes_SlowlyAway', 'Notes_Improved',
        'Notes_KeptOn', 'Notes_OnePace', 'Notes_Headway', 'Notes_StayedOnWell', 'Notes_TravelledWell', 'Notes_NeverNearer', 'Notes_AlwaysProminent',
        'Notes_TrackedLeaders', 'LayoffBucket'
    ]
    print("X columns (before conversion):", list(X.columns))
    print("cat_features:", cat_features)
    present_cat_features = [col for col in cat_features if col in X.columns]
    print("cat_features present in X:", present_cat_features)
    # Force exit after debug prints to ensure we see this output
    import sys
    sys.exit(0)

def main():
    if len(sys.argv) < 3:
        print("Usage: python predict_winners.py <todays_runners_dir> <model_path> [--save]")
        sys.exit(1)
    input_dir = sys.argv[1]
    model_path = sys.argv[2]
    save_csv = '--save' in sys.argv
    def load_any_model(model_path):
        import os
        ext = os.path.splitext(model_path)[1]
        if ext in ['.h5', '.keras']:
            from tensorflow.keras.models import load_model
            model = load_model(model_path)
            return model, {}
        elif ext == '.cbm':
            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(model_path)
            return model, {}
        else:
            import joblib
            model_bundle = joblib.load(model_path)
            if isinstance(model_bundle, dict) and 'model' in model_bundle:
                return model_bundle['model'], model_bundle.get('label_encoders', {})
            else:
                return model_bundle, {}

    model, label_encoders = load_any_model(model_path)
    all_preds = []
    for root, _, files in os.walk(input_dir):
        for fname in files:
            if fname.endswith('.json'):
                race_json_path = os.path.join(root, fname)
                with open(race_json_path, 'r') as f:
                    race = json.load(f)
                df = pd.DataFrame(race['Runners'])
                missing = [col for col in feature_cols if col not in df.columns]
                for col in missing:
                    if col in label_encoders:
                        df[col] = ''
                    else:
                        df[col] = -1
                X = df[feature_cols].copy()
                # CatBoost: Use explicit always_numeric and always_categorical lists
                always_numeric = [
                    'HasSectionalData', 'Track', 'Distance', 'Going', 'OfficialRating', 'Age', 'ClassGrade', 'RaceType', 'AgeRange', 'PrizeMoney',
                    'Notes_RanOn', 'Notes_Led', 'Notes_StayedOn', 'Notes_Weakened', 'Notes_Prominent', 'Notes_HeldUp', 'Notes_SlowlyAway',
                    'Notes_Improved', 'Notes_KeptOn', 'Notes_OnePace', 'Notes_Headway', 'Notes_StayedOnWell', 'Notes_TravelledWell',
                    'Notes_NeverNearer', 'Notes_AlwaysProminent', 'Notes_TrackedLeaders', 'SectionalAverageSpeed', 'SectionalMaxSpeed',
                    'SectionalMinSpeed', 'SectionalSpeedStd', 'LatePace', 'EarlyPace', 'LateVsEarlyPace', 'OverallAverageSpeed',
                    'SectionalAccelerations_mean', 'SectionalAccelerations_std', 'SectionalAccelerations_min', 'SectionalAccelerations_max',
                    'SectionalSpeeds_mean', 'SectionalSpeeds_std', 'SectionalSpeeds_min', 'SectionalSpeeds_max', 'WeightLbs', 'Claim'
                ]
                always_categorical = [col for col in feature_cols if col not in always_numeric]
                print('Treating as categorical columns:', always_categorical)
                print('Treating as numeric columns:', always_numeric)
                # Handle numeric features FIRST
                for col in always_numeric:
                    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(-1)
                # Handle categorical features
                for col in always_categorical:
                    X[col] = X[col].map(lambda v: 'Unknown' if pd.isna(v) or str(v) in ['-1.0', '-1', 'nan', 'None', 'NaN', '', 'unknown', 'UNKNOWN'] else str(v))
                X[always_categorical] = X[always_categorical].astype(str)
                # FINAL ENFORCEMENT: Guarantee all numeric columns are numeric and have no lingering 'Unknown' or non-numeric values
                for col in always_numeric:
                    X[col] = X[col].astype(str)
                    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(-1)
                # Diagnostics after preprocessing
                print('After preprocessing:')
                print('Dtypes:', X.dtypes)
                if not X.empty:
                    first_row = X.iloc[0].to_dict()
                    print('First row:', first_row)
                    unknown_cols = [k for k, v in first_row.items() if v == 'Unknown']
                    print('Columns with "Unknown" in first row:', unknown_cols)
                    print('Feature order:', list(X.columns))
                if 'Track' in X.columns:
                    print('Sample values for Track:', X['Track'].unique())
                print('Any NaNs in X?', X.isnull().any().any())
                # Predict
                if hasattr(model, 'predict_proba'):
                    preds = model.predict_proba(X)[:, 1]
                else:
                    # Assume Keras model
                    preds = model.predict(X).flatten()
                print('Predictions:', preds)
                for col, le in label_encoders.items():
                    if col in X.columns:
                        default_value = le.classes_[0]
                        X[col] = X[col].apply(lambda v: v if v in le.classes_ else default_value)
                        X[col] = le.transform(X[col])
                X = X.apply(pd.to_numeric, errors='coerce')
                preds = preds * 100
                preds = preds.round(1)
                df['WinProb'] = preds
                preds = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else model.predict(X)
                df['WinProb'] = preds * 100
                df['WinProb'] = df['WinProb'].round(1)
                # Try to get track name from JSON, otherwise from directory
                track = race.get('Track')
                if not track:
                    # Parse from path: .../<track>/<time>.json
                    track = os.path.basename(os.path.dirname(race_json_path))
                df['Track'] = track
                df['Race'] = race.get('RaceTitle', fname)
                df['RaceTime'] = race.get('RaceTime', fname)
                df['RaceFile'] = fname
                all_preds.append(df[['Track','Race','RaceTime','Name','WinProb','RaceFile']])
                # Print and save as before
                print(f"Predictions for {race.get('RaceTitle', race_json_path)}:")
                print(df[['Name', 'WinProb']].assign(WinProb=lambda d: d['WinProb'].astype(str) + '%').sort_values('WinProb', ascending=False))
                # Save to predictions.json in hierarchical format
                if save_csv:
                    model_name = sys.argv[sys.argv.index('--save') + 1] if '--save' in sys.argv else 'UnknownModel'
                    json_path = os.path.join(os.path.dirname(__file__), 'predictions.json')
                    if os.path.exists(json_path):
                        with open(json_path, 'r') as f:
                            pred_json = json.load(f)
                    else:
                        pred_json = {}
                    # Extract track and race time from race_json_path or df
                    track = df['Track'].iloc[0] if 'Track' in df.columns else 'UnknownTrack'
                    race_time = df['RaceTime'].iloc[0] if 'RaceTime' in df.columns else 'UnknownTime'
                    # Ensure keys exist
                    if track not in pred_json:
                        pred_json[track] = {}
                    if race_time not in pred_json[track]:
                        pred_json[track][race_time] = {}
                    # For each horse, update predictions
                    for idx, row in df.iterrows():
                        horse = row['Name']
                        # Always use WinProb (already in percentage) for all models
                        prob = float(row['WinProb']) if not pd.isnull(row['WinProb']) else None
                        if horse not in pred_json[track][race_time]:
                            pred_json[track][race_time][horse] = {'Predictions': {}, 'Avg': None}
                        # Store as percentage (0-100, rounded to two decimals)
                        pred_json[track][race_time][horse]['Predictions'][model_name] = f"{prob:.2f}" if prob is not None else None
                        # Recalculate average as percentage
                        preds = [float(v) for v in pred_json[track][race_time][horse]['Predictions'].values() if v is not None]
                        pred_json[track][race_time][horse]['Avg'] = f"{sum(preds)/len(preds):.2f}" if preds else None
                    # Add a 'Summary' section for each race
                    for race_track in pred_json:
                        for race_time in pred_json[race_track]:
                            horses = pred_json[race_track][race_time]
                            summary = []
                            for horse, info in horses.items():
                                if horse == 'Summary':
                                    continue
                                avg = info.get('Avg')
                                if avg is not None:
                                    summary.append({'Horse': horse, 'Avg': float(avg)})
                            summary_sorted = sorted(summary, key=lambda x: x['Avg'], reverse=True)
                            # Store as list of {Horse, Avg} dicts
                            pred_json[race_track][race_time]['Summary'] = summary_sorted
                    with open(json_path, 'w') as f:
                        json.dump(pred_json, f, indent=4)
                    print(f"Updated predictions in {json_path}")

if __name__ == "__main__":
    main()
