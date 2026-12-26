#!/usr/bin/env python3
"""
View Model Comparison Results

Utility script to view and analyze saved model comparison results.
"""

import json
import sys
import os
from pathlib import Path


def load_comparison_results(results_path='models/model_comparison.json'):
    """Load comparison results from JSON file"""
    if not os.path.exists(results_path):
        print(f"Error: Results file not found at {results_path}")
        print("Run 'python trainer_cli.py --model-type all' first to generate results")
        return None
    
    with open(results_path, 'r') as f:
        return json.load(f)


def display_results(results):
    """Display comparison results in a formatted table"""
    print("\n" + "="*80)
    print("MODEL COMPARISON RESULTS")
    print("="*80)
    print(f"Timestamp: {results['timestamp']}")
    print(f"Data source: {results['data_source']}")
    print(f"CV splits: {results['n_splits']}")
    print(f"Random seed: {results['seed']}")
    if results.get('feature_groups'):
        print(f"Feature groups: {results['feature_groups']}")
    
    # Sort by ROC-AUC
    sorted_models = sorted(
        [(k, v) for k, v in results['results'].items() if v.get('status') == 'success'],
        key=lambda x: x[1].get('mean_roc_auc', 0),
        reverse=True
    )
    
    print(f"\n{'Model':<15} {'Accuracy':<12} {'ROC-AUC':<12} {'LogLoss':<12} {'Time':<10}")
    print("-" * 80)
    
    for model_name, model_results in sorted_models:
        acc = f"{model_results.get('mean_accuracy', 0):.4f}"
        if 'std_accuracy' in model_results:
            acc += f" ±{model_results['std_accuracy']:.4f}"
        
        auc = f"{model_results.get('mean_roc_auc', 0):.4f}"
        if 'std_roc_auc' in model_results:
            auc += f" ±{model_results['std_roc_auc']:.4f}"
        
        ll = f"{model_results.get('mean_logloss', 0):.4f}"
        if 'std_logloss' in model_results:
            ll += f" ±{model_results['std_logloss']:.4f}"
        
        time_str = model_results.get('training_time_formatted', 'N/A')
        
        print(f"{model_name:<15} {acc:<12} {auc:<12} {ll:<12} {time_str:<10}")
    
    # Show failed models if any
    failed_models = [(k, v) for k, v in results['results'].items() if v.get('status') == 'failed']
    if failed_models:
        print("\nFailed Models:")
        for model_name, model_results in failed_models:
            print(f"  ✗ {model_name}: {model_results.get('error', 'Unknown error')}")
    
    # Best model
    best_model = results.get('best_model')
    if best_model and best_model in results['results']:
        best_results = results['results'][best_model]
        print(f"\n{'='*80}")
        print(f"BEST MODEL: {best_model.upper()}")
        print(f"{'='*80}")
        print(f"  Accuracy:  {best_results.get('mean_accuracy', 0):.4f} (±{best_results.get('std_accuracy', 0):.4f})")
        print(f"  ROC-AUC:   {best_results.get('mean_roc_auc', 0):.4f} (±{best_results.get('std_roc_auc', 0):.4f})")
        print(f"  LogLoss:   {best_results.get('mean_logloss', 0):.4f} (±{best_results.get('std_logloss', 0):.4f})")
        print(f"  Time:      {best_results.get('training_time_formatted', 'N/A')}")
    
    print("\n" + "="*80)


def compare_metrics(results, metric='mean_roc_auc'):
    """Compare models by a specific metric"""
    print(f"\nRanking by {metric}:")
    print("-" * 50)
    
    sorted_models = sorted(
        [(k, v) for k, v in results['results'].items() if v.get('status') == 'success'],
        key=lambda x: x[1].get(metric, 0),
        reverse=(metric != 'mean_logloss')  # Lower is better for logloss
    )
    
    for i, (model_name, model_results) in enumerate(sorted_models, 1):
        value = model_results.get(metric, 0)
        std = model_results.get(metric.replace('mean_', 'std_'), 0)
        print(f"{i}. {model_name:<15} {value:.4f} (±{std:.4f})")


def export_to_csv(results, output_path='models/model_comparison.csv'):
    """Export results to CSV format"""
    import csv
    
    with open(output_path, 'w', newline='') as csvfile:
        fieldnames = ['model', 'status', 'mean_accuracy', 'std_accuracy', 'mean_roc_auc', 
                     'std_roc_auc', 'mean_logloss', 'std_logloss', 'training_time_seconds']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for model_name, model_results in results['results'].items():
            row = {'model': model_name}
            row.update({k: model_results.get(k, '') for k in fieldnames[1:]})
            writer.writerow(row)
    
    print(f"✓ Results exported to {output_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='View and analyze model comparison results'
    )
    
    parser.add_argument(
        '--results-file',
        type=str,
        default='models/model_comparison.json',
        help='Path to comparison results JSON file'
    )
    
    parser.add_argument(
        '--metric',
        choices=['mean_accuracy', 'mean_roc_auc', 'mean_logloss', 'training_time_seconds'],
        help='Show ranking by specific metric'
    )
    
    parser.add_argument(
        '--export-csv',
        action='store_true',
        help='Export results to CSV format'
    )
    
    parser.add_argument(
        '--csv-output',
        type=str,
        default='models/model_comparison.csv',
        help='Output path for CSV export'
    )
    
    args = parser.parse_args()
    
    # Load results
    results = load_comparison_results(args.results_file)
    if not results:
        return 1
    
    # Display main results
    display_results(results)
    
    # Show metric ranking if requested
    if args.metric:
        compare_metrics(results, args.metric)
    
    # Export to CSV if requested
    if args.export_csv:
        export_to_csv(results, args.csv_output)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

