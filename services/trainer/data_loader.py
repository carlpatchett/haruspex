"""Multi-sport training data loader with strict event_id grouping and settled-row filtering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from haruspex_shared.features import get_sport_config

from feature_config import FeatureConfig


def load_training_data(
    source: str,
    sport: str,
    feature_config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str], list[str], pd.DataFrame]:
    """Load settled training data for a sport from DuckDB/MotherDuck or hydrated JSON.

    Returns:
        (X, y, groups, feature_cols, cat_features, meta_df)
        where `groups` is strictly `event_id` so entrants from the same event never split across CV folds.
    """
    cfg = get_sport_config(sport)
    fc = feature_config or FeatureConfig(sport=sport)
    selected_features = fc.get_selected_features()
    target_col = cfg["target_column"]

    is_duckdb = source.startswith("md:") or source.endswith(".duckdb")
    if is_duckdb:
        df = _load_duckdb_table(source, cfg["table_name"])
    else:
        df = _load_hydrated_json_dir(source, sport)

    if df.empty:
        raise ValueError(f"No rows found for sport '{sport}' in '{source}'")

    # Strictly filter to settled completed events with non-null targets
    if "status" in df.columns:
        df = df[df["status"] == "completed"].copy()
    df = df[df[target_col].notna()].copy()
    if df.empty:
        raise ValueError(f"No completed/settled training rows found for sport '{sport}' in '{source}'")

    # Chronological ordering
    sort_cols = [c for c in ("event_date", "start_time", "event_id", "row_id") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    # Ensure every configured feature column exists
    for col in selected_features:
        if col not in df.columns:
            df[col] = None

    X = df[selected_features].copy()
    y = df[target_col].astype(int).reset_index(drop=True)
    groups = df["event_id"].astype(str).reset_index(drop=True)

    configured_cats = set(fc.get_categorical_features())
    cat_features = [
        col for col in selected_features
        if col in configured_cats or X[col].dtype == "object" or str(X[col].dtype) == "string"
    ]
    meta_cols = [c for c in ("row_id", "event_id", "event_date", "venue", "status", "selection", "winning_outcome") if c in df.columns]
    meta_df = df[meta_cols].reset_index(drop=True)

    return X.reset_index(drop=True), y, groups, selected_features, cat_features, meta_df


def _load_duckdb_table(source: str, table_name: str) -> pd.DataFrame:
    con = duckdb.connect(source, read_only=not source.startswith("md:"))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table_name not in tables:
            raise ValueError(f"Table '{table_name}' not found in DuckDB '{source}'. Available: {sorted(tables)}")
        return con.execute(f"SELECT * FROM {table_name}").df()
    finally:
        con.close()


def _load_hydrated_json_dir(source: str, sport: str) -> pd.DataFrame:
    root = Path(source)
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        env = json.loads(path.read_text(encoding="utf-8"))
        if str(env.get("sport", "")).lower() != sport.lower():
            continue
        for row in env.get("rows", []):
            rec = {
                "row_id": row["row_id"],
                "event_id": env["event_id"],
                "sport": env["sport"],
                "event_date": env["date"],
                "start_time": env.get("start_time"),
                "venue": env.get("venue"),
                "status": env.get("status"),
                "selection": row.get("selection"),
                "winning_outcome": row.get("winning_outcome"),
                "target_win": row.get("target_win"),
                "outcome_label": row.get("outcome_label"),
                **(row.get("features") or {}),
            }
            records.append(rec)
    return pd.DataFrame(records)
