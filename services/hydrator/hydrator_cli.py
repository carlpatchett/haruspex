#!/usr/bin/env python3
"""
Horse Hydrator CLI

Unified command-line interface for hydrating scraped horse racing data.
"""

import argparse
import sys
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Horse Racing Data Hydrator - Enrich scraped data with features'
    )
    
    parser.add_argument(
        '--mode',
        choices=['hydrate', 'duckdb', 'both', 'incremental'],
        default='both',
        help='Hydration mode: hydrate (JSON only), duckdb (DuckDB only), both, or incremental (default: both)'
    )
    
    parser.add_argument(
        '--input-dir',
        type=str,
        default=os.getenv('INPUT_DIR', 'output'),
        help='Input directory containing scraped JSON files (default: output)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=os.getenv('OUTPUT_DIR', 'output_hydrated'),
        help='Output directory for hydrated JSON files (default: output_hydrated)'
    )
    
    parser.add_argument(
        '--duckdb-path',
        type=str,
        default=os.getenv('DUCKDB_PATH', 'hydrated_races.duckdb'),
        help='Path to DuckDB database file (default: hydrated_races.duckdb)'
    )
    
    parser.add_argument(
        '--incremental-race',
        type=str,
        help='Path to single race JSON for incremental hydration'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Validate input directory exists
    if not os.path.exists(args.input_dir) and args.mode != 'incremental':
        print(f"Error: Input directory '{args.input_dir}' does not exist", file=sys.stderr)
        return 1
    
    # Execute appropriate hydration mode
    try:
        if args.mode == 'hydrate':
            print(f"Hydrating JSON files from {args.input_dir} to {args.output_dir}...")
            return run_hydrate_output(args)
        
        elif args.mode == 'duckdb':
            print(f"Loading hydrated JSON into DuckDB at {args.duckdb_path}...")
            return run_hydrate_to_duckdb(args)
        
        elif args.mode == 'both':
            print(f"Hydrating JSON and loading into DuckDB...")
            result = run_hydrate_output(args)
            if result != 0:
                return result
            return run_hydrate_to_duckdb(args)
        
        elif args.mode == 'incremental':
            if not args.incremental_race:
                print("Error: --incremental-race required for incremental mode", file=sys.stderr)
                return 1
            print(f"Incrementally hydrating race: {args.incremental_race}...")
            return run_incremental_hydration(args)
        
    except Exception as e:
        print(f"Error during hydration: {e}", file=sys.stderr)
        return 1
    
    return 0


def run_hydrate_output(args):
    """Run the hydrate_output.py script"""
    script_path = Path(__file__).parent / 'hydrate_output.py'
    
    # Temporarily modify the script's globals before execution
    import runpy
    
    # Set global variables that the script expects
    os.environ['INPUT_GLOB'] = f"{args.input_dir}/**/*.json"
    os.environ['OUTPUT_DIR'] = args.output_dir
    
    try:
        # Run the script
        runpy.run_path(str(script_path), run_name='__main__')
        return 0
    except SystemExit as e:
        return e.code if e.code else 0
    except Exception as e:
        print(f"Error running hydrate_output.py: {e}", file=sys.stderr)
        return 1


def run_hydrate_to_duckdb(args):
    """Run the hydrate_to_duckdb_v2.py script (V2 wide-table schema)"""
    script_path = Path(__file__).parent / 'hydrate_to_duckdb_v2.py'
    
    # Set global variables that the script expects
    os.environ['HYDRATED_GLOB'] = f"{args.output_dir}/**/*.json"
    os.environ['DUCKDB_PATH'] = args.duckdb_path
    
    try:
        import runpy
        runpy.run_path(str(script_path), run_name='__main__')
        return 0
    except SystemExit as e:
        return e.code if e.code else 0
    except Exception as e:
        print(f"Error running hydrate_to_duckdb_v2.py: {e}", file=sys.stderr)
        return 1


def run_incremental_hydration(args):
    """Run incremental hydration for a single race"""
    script_path = Path(__file__).parent / 'hydrate_incremental_duckdb.py'
    
    os.environ['RACE_JSON'] = args.incremental_race
    os.environ['DUCKDB_PATH'] = args.duckdb_path
    
    try:
        import runpy
        runpy.run_path(str(script_path), run_name='__main__')
        return 0
    except SystemExit as e:
        return e.code if e.code else 0
    except Exception as e:
        print(f"Error running incremental hydration: {e}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())

