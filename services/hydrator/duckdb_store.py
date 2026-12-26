"""Multi-sport DuckDB / MotherDuck persistence for hydrated feature tables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from haruspex_shared.features import get_sport_config


def envelopes_to_dataframe(envelopes: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten hydrated event envelopes into a wide tabular DataFrame ready for DuckDB."""
    records: list[dict[str, Any]] = []
    for env in envelopes:
        base_meta = {
            "event_id": env["event_id"],
            "sport": env["sport"],
            "event_date": env["date"],
            "start_time": env.get("start_time"),
            "venue": env.get("venue"),
            "competition": env.get("competition"),
            "status": env.get("status"),
        }
        for row in env.get("rows", []):
            rec = {
                "row_id": int(row["row_id"]),
                **base_meta,
                "selection": row.get("selection"),
                "winning_outcome": row.get("winning_outcome"),
            }
            if "target_win" in row:
                rec["target_win"] = row["target_win"]
            if "outcome_label" in row:
                rec["outcome_label"] = row["outcome_label"]
            if "home_team" in row:
                rec["home_team"] = row["home_team"]
                rec["away_team"] = row["away_team"]
                rec["home_goals"] = row.get("home_goals")
                rec["away_goals"] = row.get("away_goals")
            if "market_odds_decimal" in row:
                rec["market_odds_decimal"] = row.get("market_odds_decimal")
            for k, v in (row.get("features") or {}).items():
                rec[k] = v
            records.append(rec)
    return pd.DataFrame(records)


def save_hydrated_to_duckdb(
    sport: str,
    envelopes: list[dict[str, Any]],
    duckdb_path: str,
) -> int:
    """Persist hydrated envelopes into the sport's DuckDB table (with two-stage MotherDuck support)."""
    if not envelopes:
        return 0
    cfg = get_sport_config(sport)
    table_name = cfg["table_name"]
    df = envelopes_to_dataframe(envelopes)
    if df.empty:
        return 0

    is_motherduck = duckdb_path.startswith("md:")
    local_path = f"temp_{table_name}.duckdb" if is_motherduck else duckdb_path

    if not is_motherduck:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    elif os.path.exists(local_path):
        os.remove(local_path)

    con = duckdb.connect(local_path)
    try:
        con.register("hydrated_batch", df)
        existing_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table_name not in existing_tables:
            con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM hydrated_batch")
            con.execute(f"CREATE INDEX idx_{table_name}_date ON {table_name}(event_date)")
            con.execute(f"CREATE INDEX idx_{table_name}_event ON {table_name}(event_id)")
        else:
            # Upsert idempotently by row_id
            con.execute(f"DELETE FROM {table_name} WHERE row_id IN (SELECT row_id FROM hydrated_batch)")
            con.execute(f"INSERT INTO {table_name} BY NAME SELECT * FROM hydrated_batch")
        row_count = int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    finally:
        con.close()

    if is_motherduck:
        sync_table_to_motherduck(local_path, duckdb_path, table_name)
        if os.path.exists(local_path):
            os.remove(local_path)

    return row_count


def sync_table_to_motherduck(local_path: str, motherduck_path: str, table_name: str) -> int:
    """Two-stage sync of a local DuckDB table into MotherDuck."""
    md_con = duckdb.connect(motherduck_path)
    try:
        md_con.execute(f"ATTACH '{local_path}' AS local_db")
        existing = {r[0] for r in md_con.execute("SHOW TABLES").fetchall()}
        if table_name not in existing:
            md_con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM local_db.{table_name}")
        else:
            md_con.execute(
                f"DELETE FROM {table_name} WHERE row_id IN (SELECT row_id FROM local_db.{table_name})"
            )
            md_con.execute(f"INSERT INTO {table_name} BY NAME SELECT * FROM local_db.{table_name}")
        return int(md_con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    finally:
        md_con.close()
