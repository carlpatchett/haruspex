#!/usr/bin/env python3
"""
Horse Predictor CLI

Unified command-line interface for generating horse racing predictions.
"""

import argparse
import sys
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Horse Racing Predictor - Generate predictions using trained models'
    )
    
    parser.add_argument(
        '--input-dir',
        type=str,
        default=os.getenv('INPUT_DIR', 'output'),
        help='Directory containing race JSON files to predict (default: output)'
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        default=os.getenv('MODEL_PATH', 'models/catboost_model.cbm'),
        help='Path to trained model file'
    )
    
    parser.add_argument(
        '--output-path',
        type=str,
        default=os.getenv('OUTPUT_PATH', 'predictions/predictions.json'),
        help='Output path for predictions JSON (default: predictions/predictions.json)'
    )
    
    parser.add_argument(
        '--model-type',
        choices=['catboost', 'lightgbm', 'keras', 'stacked', 'auto'],
        default='auto',
        help='Model type (auto-detected from file extension by default)'
    )
    
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save predictions to JSON file'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist", file=sys.stderr)
        return 1
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file '{args.model_path}' does not exist", file=sys.stderr)
        return 1
    
    # Create output directory if needed
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Auto-detect model type if needed
    if args.model_type == 'auto':
        args.model_type = detect_model_type(args.model_path)
        print(f"Auto-detected model type: {args.model_type}")
    
    # Run prediction
    try:
        print(f"Generating predictions...")
        print(f"Input: {args.input_dir}")
        print(f"Model: {args.model_path} ({args.model_type})")
        print(f"Output: {args.output_path}")
        
        return run_prediction(args)
        
    except Exception as e:
        print(f"Error during prediction: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


def detect_model_type(model_path):
    """Auto-detect model type from file extension"""
    ext = os.path.splitext(model_path)[1]
    
    if ext == '.cbm':
        return 'catboost'
    elif ext in ['.h5', '.keras']:
        return 'keras'
    elif 'stacked' in model_path.lower():
        return 'stacked'
    elif 'lightgbm' in model_path.lower():
        return 'lightgbm'
    else:
        # Default to generic sklearn-compatible
        return 'catboost'


def run_prediction(args):
    """Run prediction using predict_winners.py"""
    script_path = Path(__file__).parent / 'predict_winners.py'
    
    # Build command line args for the script
    cmd_args = [str(args.input_dir), str(args.model_path)]
    if args.save:
        cmd_args.append('--save')
    
    # Run the script
    import sys
    old_argv = sys.argv
    try:
        sys.argv = ['predict_winners.py'] + cmd_args
        
        import runpy
        runpy.run_path(str(script_path), run_name='__main__')
        
        print(f"\n✓ Predictions generated")
        if args.save:
            print(f"✓ Saved to {args.output_path}")
        
        return 0
        
    except SystemExit as e:
        return e.code if e.code else 0
    finally:
        sys.argv = old_argv


if __name__ == '__main__':
    sys.exit(main())

