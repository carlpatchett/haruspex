import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import joblib
import os

# Import new data loader and feature config
from data_loader import load_training_data
from feature_config import FeatureConfig

if __name__ == "__main__":
    # CONFIG
    DATA_SOURCE = os.getenv('DATA_SOURCE', 'md:horse_racing')  # DuckDB path or JSON directory
    MODEL_PATH = os.getenv('MODEL_PATH', 'horse_racing_model_random_forest.pkl')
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

    feature_config.print_summary()

    # --- Data Loading ---
    print(f'Loading training data from: {DATA_SOURCE}')
    X, y, groups, feature_cols, cat_features = load_training_data(DATA_SOURCE, feature_config)
    print(f'Loaded {len(X)} runners with {len(feature_cols)} features')
    
    # Random Forest requires encoding of categorical features
    label_encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        X[col] = X[col].astype(str)
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    # --- Random Forest Training with Cross-Validation ---
    print(f"\nStarting {N_SPLITS}-fold cross-validation...")
    gkf = GroupKFold(n_splits=N_SPLITS)
    accs = []
    aucs = []
    loglosses = []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=SEED,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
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
    final_model = RandomForestClassifier(
        n_estimators=200,
        random_state=SEED,
        class_weight='balanced',
        n_jobs=-1
    )
    final_model.fit(X, y)
    
    metadata = {
        'model': final_model,
        'label_encoders': label_encoders,
        'features': feature_cols,
        'feature_groups': feature_config.get_enabled_groups(),
        'n_features': len(feature_cols),
    }
    joblib.dump(metadata, MODEL_PATH)
    print(f"\n✓ Random Forest model saved to {MODEL_PATH}")
    
    # Print top feature importances
    print("\nTop 20 Feature Importances:")
    importances = final_model.feature_importances_
    feature_importance_pairs = list(zip(feature_cols, importances))
    feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)
    for i, (feat, importance) in enumerate(feature_importance_pairs[:20], 1):
        print(f"  {i:2d}. {feat:40s} {importance:.4f}")
    
    print(f"\nTraining complete! Model uses {len(feature_cols)} features from {len(feature_config.get_enabled_groups())} groups.")
