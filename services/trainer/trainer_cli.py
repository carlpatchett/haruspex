#!/usr/bin/env python3
"""
Horse Trainer CLI

Unified command-line interface for training machine learning models
on horse racing data.
"""

import argparse
import sys
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Horse Racing Model Trainer - Train ML models from hydrated data'
    )
    
    parser.add_argument(
        '--model-type',
        choices=['catboost', 'lightgbm', 'keras', 'random_forest', 'stacked', 'all'],
        default=os.getenv('MODEL_TYPE', 'catboost'),
        help='Model type to train (default: catboost). Use "all" to train and compare all models'
    )
    
    parser.add_argument(
        '--duckdb-path',
        type=str,
        default=os.getenv('DUCKDB_PATH', 'md:horse_racing'),
        help='Path to DuckDB database (default: md:horse_racing for MotherDuck, or local .duckdb file)'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=os.getenv('DATA_DIR', ''),
        help='Directory containing hydrated JSON files (fallback if no DuckDB)'
    )
    
    parser.add_argument(
        '--model-output-dir',
        type=str,
        default=os.getenv('MODEL_OUTPUT_DIR', 'models'),
        help='Output directory for trained models (default: models)'
    )
    
    parser.add_argument(
        '--n-splits',
        type=int,
        default=int(os.getenv('N_SPLITS', '5')),
        help='Number of cross-validation splits (default: 5)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=int(os.getenv('SEED', '42')),
        help='Random seed for reproducibility (default: 42)'
    )
    
    parser.add_argument(
        '--feature-groups',
        type=str,
        default=os.getenv('FEATURE_GROUPS', ''),
        help='Comma-separated list of feature groups to enable (e.g., core,form,market). Default: all groups'
    )
    
    parser.add_argument(
        '--features-config',
        type=str,
        default=os.getenv('FEATURE_CONFIG_FILE', ''),
        help='Path to feature configuration YAML/JSON file'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Determine data source (prioritize DuckDB over JSON)
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    if not data_source:
        print("Error: Either --duckdb-path or --data-dir must be specified", file=sys.stderr)
        return 1
    
    # Validate data source exists (unless it's MotherDuck)
    if not data_source.startswith('md:'):
        if not data_source.endswith('.duckdb') and not os.path.exists(data_source):
            print(f"Error: Data source '{data_source}' does not exist", file=sys.stderr)
            return 1
    
    # Create output directory if it doesn't exist
    os.makedirs(args.model_output_dir, exist_ok=True)
    
    # Train the selected model
    try:
        print(f"=== Horse Trainer ===")
        print(f"Model type: {args.model_type}")
        print(f"Data source: {data_source}")
        print(f"Output directory: {args.model_output_dir}")
        if args.feature_groups:
            print(f"Feature groups: {args.feature_groups}")
        if args.features_config:
            print(f"Feature config: {args.features_config}")
        print()
        
        if args.model_type == 'catboost':
            return train_catboost(args)
        elif args.model_type == 'lightgbm':
            return train_lightgbm(args)
        elif args.model_type == 'keras':
            return train_keras(args)
        elif args.model_type == 'random_forest':
            return train_random_forest(args)
        elif args.model_type == 'stacked':
            return train_stacked(args)
        elif args.model_type == 'all':
            return train_all(args)
        else:
            print(f"Error: Unknown model type '{args.model_type}'", file=sys.stderr)
            return 1
            
    except Exception as e:
        print(f"Error during training: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def train_catboost(args):
    """Train CatBoost model"""
    script_path = Path(__file__).parent / 'train_model_catboost.py'
    
    # Determine data source
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    # Set environment variables for the script
    os.environ['DATA_SOURCE'] = data_source
    os.environ['MODEL_PATH'] = os.path.join(args.model_output_dir, 'catboost_model.cbm')
    os.environ['N_SPLITS'] = str(args.n_splits)
    os.environ['SEED'] = str(args.seed)
    if args.feature_groups:
        os.environ['FEATURE_GROUPS'] = args.feature_groups
    if args.features_config:
        os.environ['FEATURE_CONFIG_FILE'] = args.features_config
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        print(f"✓ CatBoost model saved to {args.model_output_dir}/catboost_model.cbm")
        return 0
    except SystemExit as e:
        return e.code if e.code else 0


def train_lightgbm(args):
    """Train LightGBM model"""
    script_path = Path(__file__).parent / 'train_model_lightgbm.py'
    
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    os.environ['DATA_SOURCE'] = data_source
    os.environ['MODEL_PATH'] = os.path.join(args.model_output_dir, 'horse_racing_model_lightgbm.pkl')
    os.environ['N_SPLITS'] = str(args.n_splits)
    os.environ['SEED'] = str(args.seed)
    if args.feature_groups:
        os.environ['FEATURE_GROUPS'] = args.feature_groups
    if args.features_config:
        os.environ['FEATURE_CONFIG_FILE'] = args.features_config
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        print(f"✓ LightGBM model saved to {args.model_output_dir}/horse_racing_model_lightgbm.pkl")
        return 0
    except SystemExit as e:
        return e.code if e.code else 0


def train_keras(args):
    """Train Keras/TensorFlow model"""
    script_path = Path(__file__).parent / 'train_model_keras.py'
    
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    os.environ['DATA_SOURCE'] = data_source
    os.environ['MODEL_PATH'] = os.path.join(args.model_output_dir, 'horse_racing_model_keras.h5')
    os.environ['ENCODER_PATH'] = os.path.join(args.model_output_dir, 'encoders')
    os.environ['N_SPLITS'] = str(args.n_splits)
    os.environ['SEED'] = str(args.seed)
    if args.feature_groups:
        os.environ['FEATURE_GROUPS'] = args.feature_groups
    if args.features_config:
        os.environ['FEATURE_CONFIG_FILE'] = args.features_config
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        print(f"✓ Keras model saved to {args.model_output_dir}/horse_racing_model_keras.h5")
        return 0
    except SystemExit as e:
        return e.code if e.code else 0


def train_random_forest(args):
    """Train Random Forest model"""
    script_path = Path(__file__).parent / 'train_model_random_forest.py'
    
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    os.environ['DATA_SOURCE'] = data_source
    os.environ['MODEL_PATH'] = os.path.join(args.model_output_dir, 'horse_racing_model_random_forest.pkl')
    os.environ['N_SPLITS'] = str(args.n_splits)
    os.environ['SEED'] = str(args.seed)
    if args.feature_groups:
        os.environ['FEATURE_GROUPS'] = args.feature_groups
    if args.features_config:
        os.environ['FEATURE_CONFIG_FILE'] = args.features_config
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        print(f"✓ Random Forest model saved to {args.model_output_dir}/horse_racing_model_random_forest.pkl")
        return 0
    except SystemExit as e:
        return e.code if e.code else 0


def train_stacked(args):
    """Train stacked ensemble model"""
    script_path = Path(__file__).parent / 'train_stacked_model.py'
    
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    os.environ['DATA_SOURCE'] = data_source
    os.environ['MODEL_PATH'] = os.path.join(args.model_output_dir, 'stacked_meta_model.joblib')
    os.environ['BASE_MODEL_DIR'] = args.model_output_dir
    os.environ['N_SPLITS'] = str(args.n_splits)
    os.environ['SEED'] = str(args.seed)
    if args.feature_groups:
        os.environ['FEATURE_GROUPS'] = args.feature_groups
    if args.features_config:
        os.environ['FEATURE_CONFIG_FILE'] = args.features_config
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        print(f"✓ Stacked model saved to {args.model_output_dir}/stacked_meta_model.joblib")
        return 0
    except SystemExit as e:
        return e.code if e.code else 0


def train_all(args):
    """Train all models and compare their performance"""
    script_path = Path(__file__).parent / 'train_all_models.py'
    
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    # Build command-line arguments for train_all_models.py
    new_argv = [str(script_path)]
    
    if args.duckdb_path:
        new_argv.extend(['--duckdb-path', args.duckdb_path])
    elif args.data_dir:
        new_argv.extend(['--data-dir', args.data_dir])
    
    new_argv.extend(['--model-output-dir', args.model_output_dir])
    new_argv.extend(['--n-splits', str(args.n_splits)])
    new_argv.extend(['--seed', str(args.seed)])
    
    if args.feature_groups:
        new_argv.extend(['--feature-groups', args.feature_groups])
    if args.features_config:
        new_argv.extend(['--features-config', args.features_config])
    if args.verbose:
        new_argv.append('--verbose')
    
    # Replace sys.argv temporarily
    old_argv = sys.argv
    sys.argv = new_argv
    
    import runpy
    try:
        runpy.run_path(str(script_path), run_name='__main__')
        return 0
    except SystemExit as e:
        return e.code if e.code else 0
    finally:
        sys.argv = old_argv


if __name__ == '__main__':
    sys.exit(main())

