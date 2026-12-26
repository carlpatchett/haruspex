"""Haruspex Multi-Sport Predictor CLI."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .engine import run_prediction_pipeline


def _resolve_model_paths(raw_path: str) -> list[str]:
    paths: list[str] = []
    for part in raw_path.split(","):
        p = Path(part.strip())
        if p.is_dir():
            paths.extend(str(f) for f in sorted(p.glob("*.joblib")))
        elif p.exists():
            paths.append(str(p))
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Haruspex Multi-Sport Predictor - DuckDB-backed calibrated probabilities & market-odds value edges"
    )
    parser.add_argument(
        "--duckdb-path",
        type=str,
        default=os.getenv("DUCKDB_PATH", ""),
        help="DuckDB feature store path (enables O(upcoming) direct feature reads or state snapshot hydration)",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=os.getenv("INPUT_DIR", ""),
        help="Optional directory containing raw or hydrated SportEvent JSON files",
    )
    parser.add_argument(
        "--history-dir",
        type=str,
        default=os.getenv("HISTORY_DIR", ""),
        help="Optional historical raw event directory (only needed if --duckdb-path is omitted)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.getenv("MODEL_PATH", "data/models/football_stacked.joblib"),
        help="Path to .joblib model bundle, comma-separated list, or directory of bundles",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=os.getenv("OUTPUT_PATH", "data/predictions/predictions.json"),
        help="Output path for schema-validated predictions JSON",
    )
    parser.add_argument(
        "--status-filter",
        choices=["all", "scheduled", "completed"],
        default=os.getenv("STATUS_FILTER", "scheduled"),
        help="Which events to emit predictions for (default: scheduled)",
    )
    parser.add_argument(
        "--min-edge",
        type=float,
        default=0.0,
        help="Minimum edge percentage to include in value_edges summary (default: 0.0)",
    )
    args = parser.parse_args()

    model_paths = _resolve_model_paths(args.model_path)
    if not model_paths:
        print(f"Error: No .joblib model bundle found at '{args.model_path}'", file=sys.stderr)
        return 1

    duckdb_path = args.duckdb_path or None
    input_dir = args.input_dir or None
    if not duckdb_path and not input_dir:
        print("Error: specify --duckdb-path and/or --input-dir", file=sys.stderr)
        return 1
    if input_dir and not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist", file=sys.stderr)
        return 1

    payload = run_prediction_pipeline(
        model_paths=model_paths,
        input_dir=input_dir,
        duckdb_path=duckdb_path,
        output_path=args.output_path,
        status_filter=args.status_filter,
        history_dir=args.history_dir or None,
        min_edge_pct=args.min_edge,
    )
    print(
        f"Predicted {len(payload['events'])} '{payload['sport']}' events using {payload['models']} "
        f"-> {args.output_path} ({len(payload['value_edges'])} positive value edges)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
