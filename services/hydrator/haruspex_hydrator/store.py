"""Multi-sport DuckDB / MotherDuck persistence with incremental watermarks, snapshots, and lineage."""

from __future__ import annotations

import os
import pickle
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from haruspex_shared.catalog import ensure_catalog_tables
from haruspex_shared.features import get_sport_config

METADATA_COLS = {
    "row_id",
    "event_id",
    "sport",
    "event_date",
    "start_time",
    "venue",
    "competition",
    "status",
    "selection",
    "winning_outcome",
    "target_win",
    "outcome_label",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "market_odds_decimal",
}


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
            rec: dict[str, Any] = {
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
                rec["market_odds_decimal"] = row["market_odds_decimal"]
            for k, v in (row.get("features") or {}).items():
                rec[k] = v
            records.append(rec)
    return pd.DataFrame(records)


def load_processed_event_ids(duckdb_path: str, sport: str) -> set[str]:
    """Return event_ids whose settled outcomes were already applied to lookback state."""
    sport_key = sport.strip().lower()
    if not duckdb_path.startswith("md:") and not os.path.exists(duckdb_path):
        return set()
    con = duckdb.connect(duckdb_path, read_only=not duckdb_path.startswith("md:"))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "processed_events" not in tables:
            return set()
        rows = con.execute(
            "SELECT event_id FROM processed_events WHERE sport = ? AND applied_to_state = TRUE",
            [sport_key],
        ).fetchall()
        return {str(r[0]) for r in rows}
    finally:
        con.close()


def load_snapshot_metadata(duckdb_path: str, sport: str) -> dict[str, Any] | None:
    """Return prior snapshot state + watermark metadata for incremental hydration."""
    sport_key = sport.strip().lower()
    if not duckdb_path.startswith("md:") and not os.path.exists(duckdb_path):
        return None
    con = duckdb.connect(duckdb_path, read_only=not duckdb_path.startswith("md:"))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "hydration_state_snapshots" not in tables:
            return None
        row = con.execute(
            """
            SELECT last_completed_date, completed_events, state_pickle
            FROM hydration_state_snapshots
            WHERE sport = ?
            """,
            [sport_key],
        ).fetchone()
        if row is None or row[2] is None:
            return None
        return {
            "last_completed_date": str(row[0] or ""),
            "completed_events": int(row[1] or 0),
            "state": pickle.loads(bytes(row[2])),
        }
    finally:
        con.close()


def save_hydrated_to_duckdb(
    sport: str,
    envelopes: list[dict[str, Any]],
    duckdb_path: str,
    state: Any | None = None,
    duration_ms: float | None = None,
    rejected_events: int = 0,
    incremental: bool = False,
    prior_completed_events: int = 0,
    prior_last_completed_date: str = "",
) -> int:
    """Persist hydrated envelopes, incremental watermarks/snapshots, and pipeline lineage into DuckDB."""
    t0 = time.perf_counter()
    sport_key = sport.strip().lower()
    cfg = get_sport_config(sport_key)
    table_name = cfg["table_name"]
    df = envelopes_to_dataframe(envelopes) if envelopes else pd.DataFrame()

    completed_envs = [e for e in envelopes if e.get("status") == "completed"]
    scheduled_envs = [e for e in envelopes if e.get("status") == "scheduled"]
    batch_max_date = max((str(e.get("date") or "") for e in completed_envs), default="")
    last_completed_date = max(prior_last_completed_date, batch_max_date) if incremental else batch_max_date
    total_completed = (prior_completed_events + len(completed_envs)) if incremental else len(completed_envs)

    is_motherduck = duckdb_path.startswith("md:")
    local_path = f"temp_{table_name}.duckdb" if is_motherduck else duckdb_path

    if not is_motherduck:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    elif os.path.exists(local_path):
        os.remove(local_path)

    con = duckdb.connect(local_path)
    try:
        ensure_catalog_tables(con)
        if not df.empty:
            con.register("hydrated_batch", df)
            existing_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if table_name not in existing_tables:
                con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM hydrated_batch")
                con.execute(f"CREATE INDEX idx_{table_name}_date ON {table_name}(event_date)")
                con.execute(f"CREATE INDEX idx_{table_name}_event ON {table_name}(event_id)")
            else:
                con.execute(f"DELETE FROM {table_name} WHERE row_id IN (SELECT row_id FROM hydrated_batch)")
                con.execute(f"INSERT INTO {table_name} BY NAME SELECT * FROM hydrated_batch")

        now_iso = datetime.now(UTC).isoformat()
        if not incremental:
            con.execute("DELETE FROM processed_events WHERE sport = ?", [sport_key])

        if completed_envs:
            con.executemany(
                """
                INSERT OR REPLACE INTO processed_events
                (event_id, sport, event_date, applied_to_state, processed_at)
                VALUES (?, ?, ?, TRUE, ?)
                """,
                [(e["event_id"], sport_key, str(e.get("date") or "")[:10], now_iso) for e in completed_envs],
            )

        if state is not None:
            blob = pickle.dumps(state)
            con.execute(
                """
                INSERT OR REPLACE INTO hydration_state_snapshots
                (sport, last_completed_date, completed_events, state_pickle, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [sport_key, last_completed_date, total_completed, blob, now_iso],
            )

        elapsed_ms = duration_ms if duration_ms is not None else (time.perf_counter() - t0) * 1000.0
        con.execute(
            """
            INSERT INTO pipeline_runs
            (run_id, stage, sport, rows_written, completed_events, scheduled_events, rejected_events, duration_ms, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                uuid.uuid4().hex,
                "hydrate_incremental" if incremental else "hydrate",
                sport_key,
                len(df),
                len(completed_envs),
                len(scheduled_envs),
                int(rejected_events),
                round(elapsed_ms, 2),
                now_iso,
            ],
        )
        existing_after = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table_name in existing_after:
            res = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
            row_count = int(res[0]) if res is not None else 0
        else:
            row_count = 0
    finally:
        con.close()

    if is_motherduck and not df.empty:
        sync_table_to_motherduck(local_path, duckdb_path, table_name)
        if os.path.exists(local_path):
            os.remove(local_path)

    return row_count


def load_state_snapshot(duckdb_path: str, sport: str) -> Any | None:
    """Load the persisted chronological lookback state snapshot for a sport from DuckDB."""
    meta = load_snapshot_metadata(duckdb_path, sport)
    return meta["state"] if meta is not None else None


def load_envelopes_from_duckdb(
    duckdb_path: str,
    sport: str,
    status_filter: str = "all",
) -> list[dict[str, Any]]:
    """Reconstruct hydrated event envelopes directly from DuckDB without scanning raw JSON."""
    sport_key = sport.strip().lower()
    cfg = get_sport_config(sport_key)
    table_name = cfg["table_name"]
    task_type = cfg["task_type"]

    con = duckdb.connect(duckdb_path, read_only=not duckdb_path.startswith("md:"))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table_name not in tables:
            raise ValueError(f"Table '{table_name}' not found in DuckDB '{duckdb_path}'")
        if status_filter == "all":
            df = con.execute(f"SELECT * FROM {table_name} ORDER BY event_date, start_time, event_id, row_id").df()
        else:
            df = con.execute(
                f"SELECT * FROM {table_name} WHERE status = ? ORDER BY event_date, start_time, event_id, row_id",
                [status_filter],
            ).df()
    finally:
        con.close()

    if df.empty:
        return []

    feature_cols = [c for c in df.columns if c not in METADATA_COLS]
    envelopes: list[dict[str, Any]] = []
    for event_id, grp in df.groupby("event_id", sort=False):
        first = grp.iloc[0]
        rows: list[dict[str, Any]] = []
        for _, r in grp.iterrows():
            feats: dict[str, Any] = {}
            for col in feature_cols:
                val = r[col]
                feats[col] = None if pd.isna(val) else val.item() if hasattr(val, "item") else val
            row_dict: dict[str, Any] = {
                "row_id": int(r["row_id"]),
                "event_id": str(event_id),
                "sport": sport_key,
                "selection": None if pd.isna(r.get("selection")) else str(r["selection"]),
                "winning_outcome": None if pd.isna(r.get("winning_outcome")) else str(r["winning_outcome"]),
                "features": feats,
            }
            if "home_team" in grp.columns:
                row_dict["home_team"] = None if pd.isna(r["home_team"]) else str(r["home_team"])
                row_dict["away_team"] = None if pd.isna(r["away_team"]) else str(r["away_team"])
            if "market_odds_decimal" in grp.columns and not pd.isna(r["market_odds_decimal"]):
                row_dict["market_odds_decimal"] = float(r["market_odds_decimal"])
            rows.append(row_dict)

        envelopes.append(
            {
                "event_id": str(event_id),
                "sport": sport_key,
                "date": str(first["event_date"])[:10],
                "start_time": None if pd.isna(first.get("start_time")) else str(first["start_time"]),
                "venue": str(first["venue"]),
                "competition": None if pd.isna(first.get("competition")) else str(first["competition"]),
                "status": str(first["status"]),
                "task_type": task_type,
                "rows": rows,
            }
        )
    return envelopes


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
        res = md_con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return int(res[0]) if res is not None else 0
    finally:
        md_con.close()
