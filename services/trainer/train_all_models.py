#!/usr/bin/env python3
"""
Train All Models and Compare Performance

This script trains all available ML models on horse racing data and compares
their performance to identify the best model for prediction.
"""

import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np


class ModelTrainer:
    """Orchestrates training of all models and comparison of results"""
    
    def __init__(self, data_source, model_output_dir='models', n_splits=5, seed=42, 
                 feature_groups=None, features_config=None, verbose=False):
        self.data_source = data_source
        self.model_output_dir = model_output_dir
        self.n_splits = n_splits
        self.seed = seed
        self.feature_groups = feature_groups
        self.features_config = features_config
        self.verbose = verbose
        self.results = {}
        
        # Ensure output directory exists
        os.makedirs(model_output_dir, exist_ok=True)
    
    def train_model(self, model_type):
        """Train a single model and capture its performance metrics"""
        print(f"\n{'='*80}")
        print(f"Training {model_type.upper()} Model")
        print(f"{'='*80}")
        
        start_time = time.time()
        
        try:
            # Set environment variables for the training script
            os.environ['DATA_SOURCE'] = self.data_source
            os.environ['N_SPLITS'] = str(self.n_splits)
            os.environ['SEED'] = str(self.seed)
            
            if self.feature_groups:
                os.environ['FEATURE_GROUPS'] = self.feature_groups
            if self.features_config:
                os.environ['FEATURE_CONFIG_FILE'] = self.features_config
            
            # Get the appropriate script path and model path
            script_info = self._get_script_info(model_type)
            os.environ['MODEL_PATH'] = os.path.join(self.model_output_dir, script_info['output_file'])
            
            if model_type == 'keras':
                os.environ['ENCODER_PATH'] = os.path.join(self.model_output_dir, 'encoders')
            elif model_type == 'stacked':
                os.environ['BASE_MODEL_DIR'] = self.model_output_dir
            
            # Run the training script
            import runpy
            script_path = Path(__file__).parent / script_info['script']
            
            # Capture stdout to extract metrics
            from io import StringIO
            old_stdout = sys.stdout
            sys.stdout = captured_output = StringIO()
            
            try:
                runpy.run_path(str(script_path), run_name='__main__')
            finally:
                sys.stdout = old_stdout
            
            output = captured_output.getvalue()
            print(output)  # Print the captured output
            
            # Parse metrics from output
            metrics = self._parse_metrics(output)
            
            training_time = time.time() - start_time
            
            result = {
                'model_type': model_type,
                'status': 'success',
                'training_time_seconds': training_time,
                'training_time_formatted': self._format_time(training_time),
                **metrics
            }
            
            print(f"\n✓ {model_type.upper()} training completed in {result['training_time_formatted']}")
            
            return result
            
        except Exception as e:
            training_time = time.time() - start_time
            print(f"\n✗ {model_type.upper()} training failed: {str(e)}")
            if self.verbose:
                import traceback
                traceback.print_exc()
            
            return {
                'model_type': model_type,
                'status': 'failed',
                'error': str(e),
                'training_time_seconds': training_time,
                'training_time_formatted': self._format_time(training_time),
                'mean_accuracy': 0.0,
                'mean_roc_auc': 0.0,
                'mean_logloss': 999.0
            }
    
    def _get_script_info(self, model_type):
        """Get training script and output file for a model type"""
        scripts = {
            'catboost': {
                'script': 'train_model_catboost.py',
                'output_file': 'catboost_model.cbm'
            },
            'lightgbm': {
                'script': 'train_model_lightgbm.py',
                'output_file': 'horse_racing_model_lightgbm.pkl'
            },
            'random_forest': {
                'script': 'train_model_random_forest.py',
                'output_file': 'horse_racing_model_random_forest.pkl'
            },
            'keras': {
                'script': 'train_model_keras.py',
                'output_file': 'horse_racing_model_keras.h5'
            },
            'stacked': {
                'script': 'train_stacked_model.py',
                'output_file': 'stacked_meta_model.joblib'
            }
        }
        return scripts.get(model_type, {})
    
    def _parse_metrics(self, output):
        """Parse cross-validation metrics from training output"""
        metrics = {
            'mean_accuracy': 0.0,
            'std_accuracy': 0.0,
            'mean_roc_auc': 0.0,
            'std_roc_auc': 0.0,
            'mean_logloss': 0.0,
            'std_logloss': 0.0
        }
        
        lines = output.split('\n')
        for line in lines:
            if 'Accuracy:' in line and '±' in line:
                # Parse: "  Accuracy: 0.3456 (±0.0123)"
                parts = line.split('Accuracy:')[1].strip()
                mean_part = parts.split('(±')[0].strip()
                std_part = parts.split('(±')[1].replace(')', '').strip()
                metrics['mean_accuracy'] = float(mean_part)
                metrics['std_accuracy'] = float(std_part)
            elif 'ROC-AUC:' in line and '±' in line:
                parts = line.split('ROC-AUC:')[1].strip()
                mean_part = parts.split('(±')[0].strip()
                std_part = parts.split('(±')[1].replace(')', '').strip()
                metrics['mean_roc_auc'] = float(mean_part)
                metrics['std_roc_auc'] = float(std_part)
            elif 'LogLoss:' in line and '±' in line:
                parts = line.split('LogLoss:')[1].strip()
                mean_part = parts.split('(±')[0].strip()
                std_part = parts.split('(±')[1].replace(')', '').strip()
                metrics['mean_logloss'] = float(mean_part)
                metrics['std_logloss'] = float(std_part)
        
        return metrics
    
    def _format_time(self, seconds):
        """Format time duration"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"
    
    def train_all_base_models(self):
        """Train all base models (non-stacked)"""
        base_models = ['catboost', 'lightgbm', 'random_forest']
        
        # Only include Keras if TensorFlow is available
        try:
            import tensorflow
            base_models.append('keras')
            print("✓ TensorFlow detected - Keras model will be trained")
        except ImportError:
            print("⚠ TensorFlow not available - Keras model will be skipped")
        
        for model_type in base_models:
            result = self.train_model(model_type)
            self.results[model_type] = result
    
    def train_stacked_model(self):
        """Train stacked ensemble model using base models"""
        print("\n" + "="*80)
        print("Training Stacked Ensemble Model")
        print("="*80)
        print("Note: Stacked model requires base models to be trained first")
        
        # Check if base models exist
        required_models = ['catboost_model.cbm', 'horse_racing_model_lightgbm.pkl', 
                          'horse_racing_model_random_forest.pkl']
        missing_models = []
        for model_file in required_models:
            if not os.path.exists(os.path.join(self.model_output_dir, model_file)):
                missing_models.append(model_file)
        
        if missing_models:
            print(f"⚠ Missing required base models: {', '.join(missing_models)}")
            print("Stacked model training will be skipped")
            return
        
        result = self.train_model('stacked')
        self.results['stacked'] = result
    
    def generate_comparison_report(self):
        """Generate a comprehensive comparison report"""
        print("\n" + "="*80)
        print("MODEL COMPARISON REPORT")
        print("="*80)
        
        # Sort results by ROC-AUC (primary metric)
        sorted_results = sorted(
            [(k, v) for k, v in self.results.items() if v['status'] == 'success'],
            key=lambda x: x[1]['mean_roc_auc'],
            reverse=True
        )
        
        if not sorted_results:
            print("No models trained successfully!")
            return None
        
        # Print summary table
        print(f"\n{'Model':<15} {'Accuracy':<12} {'ROC-AUC':<12} {'LogLoss':<12} {'Time':<10} {'Status':<10}")
        print("-" * 80)
        
        for model_type, result in sorted_results:
            accuracy = f"{result['mean_accuracy']:.4f} ±{result.get('std_accuracy', 0):.4f}"
            roc_auc = f"{result['mean_roc_auc']:.4f} ±{result.get('std_roc_auc', 0):.4f}"
            logloss = f"{result['mean_logloss']:.4f} ±{result.get('std_logloss', 0):.4f}"
            time_str = result['training_time_formatted']
            status = result['status']
            
            print(f"{model_type:<15} {accuracy:<12} {roc_auc:<12} {logloss:<12} {time_str:<10} {status:<10}")
        
        # Print failed models
        failed_results = [(k, v) for k, v in self.results.items() if v['status'] == 'failed']
        if failed_results:
            print("\nFailed Models:")
            for model_type, result in failed_results:
                print(f"  ✗ {model_type}: {result.get('error', 'Unknown error')}")
        
        # Identify best model
        best_model_type, best_result = sorted_results[0]
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {best_model_type.upper()}")
        print(f"{'='*80}")
        print(f"  Accuracy:  {best_result['mean_accuracy']:.4f} (±{best_result.get('std_accuracy', 0):.4f})")
        print(f"  ROC-AUC:   {best_result['mean_roc_auc']:.4f} (±{best_result.get('std_roc_auc', 0):.4f})")
        print(f"  LogLoss:   {best_result['mean_logloss']:.4f} (±{best_result.get('std_logloss', 0):.4f})")
        print(f"  Time:      {best_result['training_time_formatted']}")
        
        # Save detailed results to JSON
        results_file = os.path.join(self.model_output_dir, 'model_comparison.json')
        comparison_data = {
            'timestamp': datetime.now().isoformat(),
            'data_source': self.data_source,
            'n_splits': self.n_splits,
            'seed': self.seed,
            'feature_groups': self.feature_groups,
            'best_model': best_model_type,
            'results': self.results
        }
        
        with open(results_file, 'w') as f:
            json.dump(comparison_data, f, indent=2)
        
        print(f"\n✓ Detailed results saved to {results_file}")
        
        return best_model_type
    
    def run(self, include_stacked=True):
        """Run the complete training and comparison pipeline"""
        print("="*80)
        print("HORSE TRAINER - TRAIN ALL MODELS")
        print("="*80)
        print(f"Data source:    {self.data_source}")
        print(f"Output dir:     {self.model_output_dir}")
        print(f"CV splits:      {self.n_splits}")
        print(f"Random seed:    {self.seed}")
        if self.feature_groups:
            print(f"Feature groups: {self.feature_groups}")
        if self.features_config:
            print(f"Feature config: {self.features_config}")
        print()
        
        start_time = time.time()
        
        # Train all base models
        self.train_all_base_models()
        
        # Train stacked model if requested
        if include_stacked:
            self.train_stacked_model()
        
        # Generate comparison report
        best_model = self.generate_comparison_report()
        
        total_time = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Total training time: {self._format_time(total_time)}")
        print(f"{'='*80}")
        
        return best_model


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Train all horse racing models and compare performance'
    )
    
    parser.add_argument(
        '--duckdb-path',
        type=str,
        default=os.getenv('DUCKDB_PATH', 'md:horse_racing'),
        help='Path to DuckDB database (default: md:horse_racing)'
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
        help='Comma-separated list of feature groups (e.g., core,form,market)'
    )
    
    parser.add_argument(
        '--features-config',
        type=str,
        default=os.getenv('FEATURE_CONFIG_FILE', ''),
        help='Path to feature configuration YAML/JSON file'
    )
    
    parser.add_argument(
        '--no-stacked',
        action='store_true',
        help='Skip training the stacked ensemble model'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Determine data source
    data_source = args.duckdb_path if args.duckdb_path else args.data_dir
    
    if not data_source:
        print("Error: Either --duckdb-path or --data-dir must be specified", file=sys.stderr)
        return 1
    
    # Validate data source exists (unless it's MotherDuck)
    if not data_source.startswith('md:'):
        if not data_source.endswith('.duckdb') and not os.path.exists(data_source):
            print(f"Error: Data source '{data_source}' does not exist", file=sys.stderr)
            return 1
    
    # Create trainer and run
    trainer = ModelTrainer(
        data_source=data_source,
        model_output_dir=args.model_output_dir,
        n_splits=args.n_splits,
        seed=args.seed,
        feature_groups=args.feature_groups if args.feature_groups else None,
        features_config=args.features_config if args.features_config else None,
        verbose=args.verbose
    )
    
    best_model = trainer.run(include_stacked=not args.no_stacked)
    
    if best_model:
        print(f"\n🏆 Recommended model for predictions: {best_model.upper()}")
        return 0
    else:
        print("\n✗ No models trained successfully")
        return 1


if __name__ == '__main__':
    sys.exit(main())

