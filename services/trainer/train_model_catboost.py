import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import joblib
import os

# Import new data loader and feature config
from data_loader import load_training_data
from feature_config import FeatureConfig

# CONFIG
DATA_SOURCE = os.getenv('DATA_SOURCE', 'md:horse_racing')  # DuckDB path or JSON directory
MODEL_PATH = os.getenv('MODEL_PATH', 'catboost_model.cbm')
N_SPLITS = int(os.getenv('N_SPLITS', '5'))
SEED = int(os.getenv('SEED', '42'))
FEATURE_GROUPS = os.getenv('FEATURE_GROUPS', None)  # Comma-separated list or None for all
FEATURE_CONFIG_FILE = os.getenv('FEATURE_CONFIG_FILE', None)  # Path to config file

# --- Feature Configuration ---
if FEATURE_CONFIG_FILE:
    feature_config = FeatureConfig(config_file=FEATURE_CONFIG_FILE)
elif FEATURE_GROUPS:
    enabled_groups = [g.strip() for g in FEATURE_GROUPS.split(',')]
    feature_config = FeatureConfig(enabled_groups=enabled_groups)
else:
    feature_config = FeatureConfig()  # Use all groups by default

feature_config.print_summary()

# --- Data Loading ---
print(f'Loading training data from: {DATA_SOURCE}')
X, y, groups, features, cat_features = load_training_data(DATA_SOURCE, feature_config)
print(f'Loaded {len(X)} runners with {len(features)} features')
print(f'Categorical features: {len(cat_features)}')

# --- CatBoost Training with Cross-Validation ---
print(f"\nStarting {N_SPLITS}-fold cross-validation...")
accs, aucs, loglosses = [], [], []
gkf = GroupKFold(n_splits=N_SPLITS)

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=SEED,
        verbose=0
    )
    model.fit(train_pool, eval_set=test_pool, early_stopping_rounds=30)
    y_pred = (model.predict(test_pool) > 0.5).astype(int)
    y_proba = model.predict_proba(test_pool)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    ll = log_loss(y_test, y_proba)
    accs.append(acc)
    aucs.append(auc)
    loglosses.append(ll)
    print(f"Fold {fold+1}: Accuracy={acc:.4f}, ROC-AUC={auc:.4f}, LogLoss={ll:.4f}")
print(f"\nMean CV Results:")
print(f"  Accuracy: {np.mean(accs):.4f} (±{np.std(accs):.4f})")
print(f"  ROC-AUC: {np.mean(aucs):.4f} (±{np.std(aucs):.4f})")
print(f"  LogLoss: {np.mean(loglosses):.4f} (±{np.std(loglosses):.4f})")

# --- Train Final Model on All Data ---
print("\nTraining final model on all data...")
final_pool = Pool(X, y, cat_features=cat_features)
final_model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    loss_function='Logloss',
    eval_metric='AUC',
    random_seed=SEED,
    verbose=100
)
final_model.fit(final_pool)
final_model.save_model(MODEL_PATH)
print(f"\n✓ CatBoost model saved to {MODEL_PATH}")

# Save with joblib for consistency with other scripts and predictor compatibility
metadata = {
    'model': final_model,
    'cat_features': cat_features,
    'features': features,
    'feature_groups': feature_config.get_enabled_groups(),
    'n_features': len(features),
}
joblib_path = os.path.splitext(MODEL_PATH)[0] + '.joblib'
joblib.dump(metadata, joblib_path)
print(f"✓ Model metadata saved to {joblib_path}")
print(f"\nTraining complete! Model uses {len(features)} features from {len(feature_config.get_enabled_groups())} groups.")
