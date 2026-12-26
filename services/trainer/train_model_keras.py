import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import os

# TensorFlow/Keras imports (optional, only if tensorflow is installed)
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Install with: pip install tensorflow")

# Import new data loader and feature config
from data_loader import load_training_data
from feature_config import FeatureConfig

if __name__ == "__main__":
    if not TF_AVAILABLE:
        print("Error: TensorFlow is required for Keras training.")
        print("Install with: pip install tensorflow>=2.15.0")
        exit(1)
    
    # CONFIG
    DATA_SOURCE = os.getenv('DATA_SOURCE', 'md:horse_racing')  # DuckDB path or JSON directory
    MODEL_PATH = os.getenv('MODEL_PATH', 'horse_racing_model_keras.h5')
    ENCODER_PATH = os.getenv('ENCODER_PATH', 'encoders')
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
    
    # Keras requires encoding of categorical features and scaling
    label_encoders = {}
    for col in cat_features:
        le = LabelEncoder()
        X[col] = X[col].astype(str)
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Scale features for neural network
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X = pd.DataFrame(X_scaled, columns=feature_cols)

    # --- Keras Neural Network Training with Cross-Validation ---
    print(f"\nStarting {N_SPLITS}-fold cross-validation...")
    gkf = GroupKFold(n_splits=N_SPLITS)
    accs = []
    aucs = []
    loglosses = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Build neural network
        model = keras.Sequential([
            keras.layers.Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC()]
        )
        
        # Train with early stopping
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        model.fit(
            X_train, y_train,
            validation_split=0.1,
            epochs=100,
            batch_size=32,
            callbacks=[early_stop],
            verbose=0
        )
        
        y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
        y_proba = model.predict(X_test).flatten()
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
    final_model = keras.Sequential([
        keras.layers.Dense(256, activation='relu', input_shape=(X.shape[1],)),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    final_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC()]
    )
    
    final_model.fit(
        X, y,
        validation_split=0.1,
        epochs=100,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            )
        ],
        verbose=1
    )
    
    final_model.save(MODEL_PATH)
    print(f"\n✓ Keras model saved to {MODEL_PATH}")
    
    # Save encoders and scaler
    os.makedirs(ENCODER_PATH, exist_ok=True)
    import joblib
    metadata = {
        'label_encoders': label_encoders,
        'scaler': scaler,
        'features': feature_cols,
        'feature_groups': feature_config.get_enabled_groups(),
        'n_features': len(feature_cols),
    }
    joblib.dump(metadata, os.path.join(ENCODER_PATH, 'metadata.joblib'))
    print(f"✓ Encoders and metadata saved to {ENCODER_PATH}/metadata.joblib")
    print(f"\nTraining complete! Model uses {len(feature_cols)} features from {len(feature_config.get_enabled_groups())} groups.")
