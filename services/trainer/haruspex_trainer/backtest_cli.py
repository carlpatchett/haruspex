"""Haruspex Walk-Forward Historical Backtester CLI."""

from __future__ import annotations

import argparse
import os
import sys

from haruspex_shared.features import SPORT_CONFIGS

from .backtester import run_walk_forward_backtest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Haruspex Walk-Forward Backtester - Out-of-sample calibration & staking simulation"
    )
    parser.add_argument(
        "--sport",
        choices=sorted(SPORT_CONFIGS.keys()),
        default=os.getenv("SPORT", "football"),
        help="Sport to backtest (default: football)",
    )
    parser.add_argument(
        "--model-type",
        choices=["catboost", "lightgbm", "random_forest"],
        default=os.getenv("MODEL_TYPE", "random_forest"),
        help="Model type to evaluate walk-forward (default: random_forest)",
    )
    parser.add_argument(
        "--odds-mode",
        choices=["fundamental", "blended"],
        default=os.getenv("ODDS_MODE", "fundamental"),
        help="Feature odds mode (default: fundamental for non-circular edge testing)",
    )
    parser.add_argument(
        "--duckdb-path",
        type=str,
        default=os.getenv("DUCKDB_PATH", "data/duckdb/haruspex.duckdb"),
        help="DuckDB database path",
    )
    parser.add_argument("--n-splits", type=int, default=4, help="Number of walk-forward test windows (default: 4)")
    parser.add_argument("--min-edge", type=float, default=2.0, help="Minimum edge percentage to bet (default: 2.0)")
    parser.add_argument("--kelly-fraction", type=float, default=0.25, help="Fractional Kelly multiplier (default: 0.25)")
    parser.add_argument("--max-odds", type=float, default=15.0, help="Maximum decimal odds to stake on (default: 15.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Output path for JSON backtest report (default: data/reports/<sport>_backtest.json)",
    )
    parser.add_argument(
        "--output-markdown",
        type=str,
        default="",
        help="Output path for Markdown scorecard (default: data/reports/<sport>_backtest.md)",
    )
    args = parser.parse_args()

    out_json = args.output_json or f"data/reports/{args.sport}_backtest.json"
    out_md = args.output_markdown or f"data/reports/{args.sport}_backtest.md"

    report = run_walk_forward_backtest(
        sport=args.sport,
        model_type=args.model_type,
        source=args.duckdb_path,
        odds_mode=args.odds_mode,
        n_splits=args.n_splits,
        min_edge_pct=args.min_edge,
        kelly_fraction=args.kelly_fraction,
        max_odds=args.max_odds,
        seed=args.seed,
        output_json=out_json,
        output_markdown=out_md,
    )
    m = report["metrics"]
    flat = report["staking"]["flat"]
    print(
        f"[{args.sport}] Backtest ({args.model_type}, {args.odds_mode}, {report['total_events']} events): "
        f"LogLoss={m['model_log_loss']:.4f} (Mkt={m['market_log_loss']}), ECE={m['ece']:.4f}, "
        f"Flat={flat['total_bets']} bets ({flat['roi_pct']:+.2f}% ROI) -> {out_md}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
