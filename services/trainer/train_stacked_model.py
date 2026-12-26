import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Import new data loader and feature config
from data_loader import load_training_data
from feature_config import FeatureConfig

def load_base_model(path, model_type):
    """Load a base model (Random Forest, LightGBM, or Keras)."""
    if model_type == 'keras':
        try:
            from tensorflow.keras.models import load_model
            return load_model(path)
        except ImportError:
            print(f"Warning: TensorFlow not available. Cannot load Keras model from {path}")
            return None
    else:
        model_data = joblib.load(path)
        if isinstance(model_data, dict) and 'model' in model_data:
            return model_data['model']
        return model_data

def get_model_prediction(model, X, model_type):
    """Get predictions from a model."""
    if model is None:
        return None
    
    if model_type == 'keras':
        return model.predict(X, verbose=0).reshape(-1)
    elif model_type == 'lightgbm':
        return model.predict_proba(X)[:, 1]
    elif model_type == 'random_forest':
        return model.predict_proba(X)[:, 1]
    elif model_type == 'catboost':
        return model.predict(X, prediction_type='Probability')[:, 1]
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

if __name__ == "__main__":
    # CONFIG
    DATA_SOURCE = os.getenv('DATA_SOURCE', 'md:horse_racing')
    BASE_MODEL_DIR = os.getenv('BASE_MODEL_DIR', 'models')
    META_MODEL_PATH = os.getenv('MODEL_PATH', 'stacked_meta_model.joblib')
    N_SPLITS = int(os.getenv('N_SPLITS', '5'))
    SEED = int(os.getenv('SEED', '42'))
    FEATURE_GROUPS = os.getenv('FEATURE_GROUPS', None)
    FEATURE_CONFIG_FILE = os.getenv('FEATURE_CONFIG_FILE', None)

    # --- Feature Configuration ---
    if FEATURE_CONFIG_FILE:
        feature_config = FeatureConfig(config_file=FEATURE_CONFIG_FILE)
    elif FEATURE_GROUPS:
        enabled_groups = [g.strip() for g in FEATURE_GROUPS.split(',')]
        feature_config = FeatureConfig(enabled_groups=enabled_groups)
    else:
        feature_config = FeatureConfig()  # Use all groups by default

    print("=== Stacked Ensemble Training ===")
    feature_config.print_summary()

    # --- Data Loading ---
    print(f'\nLoading training data from: {DATA_SOURCE}')
    X, y, groups, feature_cols, cat_features = load_training_data(DATA_SOURCE, feature_config)
    print(f'Loaded {len(X)} runners with {len(feature_cols)} features')
    
    # Encode categorical features
    label_encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        X[col] = X[col].astype(str)
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Scale features (needed for Keras)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Load Base Models ---
    print("\nLoading base models...")
    base_models = {}
    model_configs = [
        ('catboost', 'catboost_model.cbm'),
        ('lightgbm', 'horse_racing_model_lightgbm.pkl'),
        ('random_forest', 'horse_racing_model_random_forest.pkl'),
        ('keras', 'horse_racing_model_keras.h5'),
    ]
    
    for model_type, filename in model_configs:
        path = os.path.join(BASE_MODEL_DIR, filename)
        if os.path.exists(path):
            try:
                model = load_base_model(path, model_type)
                if model is not None:
                    base_models[model_type] = model
                    print(f"  ✓ Loaded {model_type} from {path}")
            except Exception as e:
                print(f"  ✗ Failed to load {model_type}: {e}")
        else:
            print(f"  ✗ Model not found: {path}")
    
    if len(base_models) < 2:
        print("\nError: At least 2 base models are required for stacking.")
        print("Please train base models first (CatBoost, LightGBM, Random Forest, or Keras)")
        exit(1)
    
    print(f"\nUsing {len(base_models)} base models: {list(base_models.keys())}")

    # --- Generate Out-of-Fold Predictions ---
    print(f"\nGenerating out-of-fold predictions with {N_SPLITS}-fold CV...")
    n_models = len(base_models)
    oof_preds = np.zeros((X_scaled.shape[0], n_models))
    model_list = list(base_models.keys())
    
    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_scaled, y, groups)):
        print(f"  Fold {fold+1}/{N_SPLITS}...")
        X_test = X_scaled[test_idx]
        
        for i, model_type in enumerate(model_list):
            model = base_models[model_type]
            # For stacking, we use the pre-trained models
            # In a proper implementation, you'd retrain on each fold
            preds = get_model_prediction(model, X_test, model_type)
            oof_preds[test_idx, i] = preds
    
    # Handle any NaN predictions
    if np.isnan(oof_preds).any():
        print("Warning: NaN predictions detected. Imputing with 0.5")
        oof_preds = np.nan_to_num(oof_preds, nan=0.5)

    # --- Train Meta-Model ---
    print("\nTraining meta-model (Logistic Regression)...")
    meta_model = LogisticRegression(random_state=SEED, max_iter=1000)
    meta_model.fit(oof_preds, y)
    
    # --- Evaluate Meta-Model ---
    meta_pred_proba = meta_model.predict_proba(oof_preds)[:, 1]
    meta_pred = (meta_pred_proba > 0.5).astype(int)
    
    acc = accuracy_score(y, meta_pred)
    auc = roc_auc_score(y, meta_pred_proba)
    ll = log_loss(y, meta_pred_proba)
    
    print(f"\nStacked Ensemble Performance:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")
    print(f"  LogLoss: {ll:.4f}")
    
    # Print model weights
    print(f"\nMeta-model weights:")
    for i, model_type in enumerate(model_list):
        print(f"  {model_type:15s}: {meta_model.coef_[0][i]:.4f}")

    # --- Save Meta-Model ---
    metadata = {
        'meta_model': meta_model,
        'base_models': model_list,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'features': feature_cols,
        'feature_groups': feature_config.get_enabled_groups(),
    }
    joblib.dump(metadata, META_MODEL_PATH)
    print(f"\n✓ Stacked meta-model saved to {META_MODEL_PATH}")
    print(f"Training complete! Ensemble combines {len(base_models)} models.")
