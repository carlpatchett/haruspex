"""Haruspex Multi-Sport Model Trainer CLI."""

from __future__ import annotations

import argparse
import os
import sys

from haruspex_shared.features import SPORT_CONFIGS

from .feature_config import FeatureConfig
from .pipeline import train_all_models, train_model


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Haruspex Multi-Sport Trainer - Chronological walk-forward CV, calibration & stacking"
    )
    parser.add_argument(
        "--sport",
        choices=sorted(SPORT_CONFIGS.keys()),
        default=os.getenv("SPORT", "horse_racing"),
        help="Sport to train (default: horse_racing)",
    )
    parser.add_argument(
        "--model-type",
        choices=["catboost", "lightgbm", "random_forest", "stacked", "all"],
        default=os.getenv("MODEL_TYPE", "catboost"),
        help="Model type to train (default: catboost)",
    )
    parser.add_argument(
        "--cv-strategy",
        choices=["walk_forward", "group_kfold"],
        default=os.getenv("CV_STRATEGY", "walk_forward"),
        help="Cross-validation strategy (default: walk_forward)",
    )
    parser.add_argument(
        "--odds-mode",
        choices=["blended", "fundamental"],
        default=os.getenv("ODDS_MODE", "blended"),
        help="Include market odds features ('blended') or train pure fundamental model ('fundamental')",
    )
    parser.add_argument(
        "--duckdb-path",
        type=str,
        default=os.getenv("DUCKDB_PATH", "data/duckdb/haruspex.duckdb"),
        help="DuckDB file path or md:<database> (default: data/duckdb/haruspex.duckdb)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.getenv("DATA_DIR", ""),
        help="Optional hydrated JSON directory (used if --duckdb-path is empty)",
    )
    parser.add_argument(
        "--model-output-dir",
        type=str,
        default=os.getenv("MODEL_OUTPUT_DIR", "data/models"),
        help="Output directory for trained .joblib model bundles",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=int(os.getenv("N_SPLITS", "5")),
        help="Number of CV folds (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.getenv("SEED", "42")),
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--feature-groups",
        type=str,
        default=os.getenv("FEATURE_GROUPS", ""),
        help="Comma-separated feature groups to enable (default: all for sport)",
    )
    parser.add_argument(
        "--features-config",
        type=str,
        default=os.getenv("FEATURE_CONFIG_FILE", ""),
        help="Optional YAML/JSON feature config file",
    )
    args = parser.parse_args()

    source = args.duckdb_path if args.duckdb_path else args.data_dir
    if not source:
        print("Error: specify --duckdb-path or --data-dir", file=sys.stderr)
        return 1

    enabled_groups = [g.strip() for g in args.feature_groups.split(",") if g.strip()] if args.feature_groups else None
    fc = FeatureConfig(
        sport=args.sport,
        enabled_groups=enabled_groups,
        config_file=args.features_config or None,
        odds_mode=args.odds_mode,
    )

    if args.model_type == "all":
        results = train_all_models(
            sport=args.sport,
            source=source,
            output_dir=args.model_output_dir,
            n_splits=args.n_splits,
            seed=args.seed,
            feature_config=fc,
            cv_strategy=args.cv_strategy,
        )
        for mtype, res in results.items():
            print(
                f"[{args.sport}] {mtype:14s} (T={res['bundle']['temperature']:.2f}) -> "
                f"{res['model_path']} | CV={res['cv_metrics']}"
            )
    else:
        res = train_model(
            sport=args.sport,
            model_type=args.model_type,
            source=source,
            output_dir=args.model_output_dir,
            n_splits=args.n_splits,
            seed=args.seed,
            feature_config=fc,
            cv_strategy=args.cv_strategy,
        )
        print(
            f"[{args.sport}] {args.model_type} (T={res['bundle']['temperature']:.2f}) -> "
            f"{res['model_path']} | CV={res['cv_metrics']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
