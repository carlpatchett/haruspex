"""Unified DuckDB platform catalog: lineage, incremental watermarks, and model registry."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb


def ensure_catalog_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure all platform metadata tables exist (and migrate older DuckDB schemas forward)."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS hydration_state_snapshots (
            sport VARCHAR PRIMARY KEY,
            last_completed_date VARCHAR,
            completed_events BIGINT,
            state_pickle BLOB,
            updated_at VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_events (
            event_id VARCHAR PRIMARY KEY,
            sport VARCHAR NOT NULL,
            event_date VARCHAR NOT NULL,
            applied_to_state BOOLEAN NOT NULL,
            processed_at VARCHAR NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            run_id VARCHAR PRIMARY KEY,
            stage VARCHAR,
            sport VARCHAR,
            rows_written BIGINT,
            completed_events BIGINT,
            scheduled_events BIGINT,
            rejected_events BIGINT DEFAULT 0,
            duration_ms DOUBLE,
            recorded_at VARCHAR
        )
        """
    )
    # Forward-compatible migration for existing DuckDB files created before rejected_events existed
    con.execute("ALTER TABLE pipeline_runs ADD COLUMN IF NOT EXISTS rejected_events BIGINT DEFAULT 0")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id VARCHAR PRIMARY KEY,
            sport VARCHAR NOT NULL,
            model_type VARCHAR NOT NULL,
            odds_mode VARCHAR NOT NULL,
            cv_strategy VARCHAR NOT NULL,
            temperature DOUBLE NOT NULL,
            log_loss DOUBLE,
            brier_score DOUBLE,
            ece DOUBLE,
            accuracy DOUBLE,
            market_log_loss DOUBLE,
            artifact_path VARCHAR NOT NULL,
            trained_at VARCHAR NOT NULL
        )
        """
    )


def record_pipeline_run(
    duckdb_path: str,
    stage: str,
    sport: str,
    rows_written: int,
    completed_events: int = 0,
    scheduled_events: int = 0,
    rejected_events: int = 0,
    duration_ms: float = 0.0,
) -> str:
    """Record a pipeline execution row into DuckDB `pipeline_runs`."""
    if not duckdb_path.startswith("md:"):
        Path(duckdb_path).parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    now_iso = datetime.now(UTC).isoformat()
    con = duckdb.connect(duckdb_path)
    try:
        ensure_catalog_tables(con)
        con.execute(
            """
            INSERT INTO pipeline_runs
            (run_id, stage, sport, rows_written, completed_events, scheduled_events, rejected_events, duration_ms, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                run_id,
                stage,
                sport.strip().lower(),
                int(rows_written),
                int(completed_events),
                int(scheduled_events),
                int(rejected_events),
                round(float(duration_ms), 2),
                now_iso,
            ],
        )
    finally:
        con.close()
    return run_id


def register_model_bundle(
    duckdb_path: str,
    bundle: dict[str, Any],
    artifact_path: str,
) -> str:
    """Register or update a trained ModelBundle in DuckDB `model_registry`."""
    sport = str(bundle["sport"]).strip().lower()
    model_type = str(bundle["model_type"]).strip().lower()
    odds_mode = str(bundle.get("odds_mode", "blended")).strip().lower()
    cv_strategy = str(bundle.get("cv_strategy", "walk_forward")).strip().lower()
    temperature = float(bundle.get("temperature", 1.0))
    metrics = bundle.get("cv_metrics") or {}
    trained_at = str(bundle.get("trained_at") or datetime.now(UTC).isoformat())
    model_id = f"{sport}:{model_type}:{odds_mode}"

    if not duckdb_path.startswith("md:"):
        Path(duckdb_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(duckdb_path)
    try:
        ensure_catalog_tables(con)
        con.execute(
            """
            INSERT OR REPLACE INTO model_registry
            (model_id, sport, model_type, odds_mode, cv_strategy, temperature,
             log_loss, brier_score, ece, accuracy, market_log_loss, artifact_path, trained_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                model_id,
                sport,
                model_type,
                odds_mode,
                cv_strategy,
                round(temperature, 4),
                metrics.get("log_loss"),
                metrics.get("brier_score"),
                metrics.get("ece"),
                metrics.get("event_top1_accuracy", metrics.get("accuracy")),
                metrics.get("market_log_loss"),
                str(artifact_path),
                trained_at,
            ],
        )
    finally:
        con.close()
    return model_id


def get_catalog_summary(duckdb_path: str, recent_limit: int = 12) -> dict[str, Any]:
    """Inspect DuckDB platform metadata using a concurrent-safe read-only connection."""
    is_md = duckdb_path.startswith("md:")
    if not is_md and not os.path.exists(duckdb_path):
        return {
            "duckdb_path": duckdb_path,
            "exists": False,
            "feature_tables": [],
            "snapshots": [],
            "models": [],
            "recent_runs": [],
        }

    con = duckdb.connect(duckdb_path, read_only=not is_md)
    try:
        tables = sorted(r[0] for r in con.execute("SHOW TABLES").fetchall())

        feature_tables: list[dict[str, Any]] = []
        for tbl in tables:
            if not tbl.startswith("hydrated_"):
                continue
            row = con.execute(
                f"""
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(DISTINCT event_id) AS total_events,
                    COUNT(DISTINCT CASE WHEN status = 'completed' THEN event_id END) AS completed_events,
                    COUNT(DISTINCT CASE WHEN status = 'scheduled' THEN event_id END) AS scheduled_events,
                    MIN(event_date) AS min_date,
                    MAX(event_date) AS max_date
                FROM {tbl}
                """
            ).fetchone()
            if row is not None:
                feature_tables.append(
                    {
                        "table_name": tbl,
                        "sport": tbl.removeprefix("hydrated_"),
                        "total_rows": int(row[0]),
                        "total_events": int(row[1]),
                        "completed_events": int(row[2]),
                        "scheduled_events": int(row[3]),
                        "min_date": str(row[4])[:10] if row[4] is not None else None,
                        "max_date": str(row[5])[:10] if row[5] is not None else None,
                    }
                )

        snapshots: list[dict[str, Any]] = []
        if "hydration_state_snapshots" in tables:
            for r in con.execute(
                """
                SELECT sport, last_completed_date, completed_events, octet_length(state_pickle), updated_at
                FROM hydration_state_snapshots
                ORDER BY sport
                """
            ).fetchall():
                snapshots.append(
                    {
                        "sport": str(r[0]),
                        "last_completed_date": str(r[1]),
                        "completed_events": int(r[2]),
                        "snapshot_bytes": int(r[3]) if r[3] is not None else 0,
                        "updated_at": str(r[4]),
                    }
                )

        models: list[dict[str, Any]] = []
        if "model_registry" in tables:
            for r in con.execute(
                """
                SELECT model_id, sport, model_type, odds_mode, cv_strategy, temperature,
                       log_loss, brier_score, ece, accuracy, market_log_loss, artifact_path, trained_at
                FROM model_registry
                ORDER BY sport, log_loss ASC NULLS LAST
                """
            ).fetchall():
                models.append(
                    {
                        "model_id": str(r[0]),
                        "sport": str(r[1]),
                        "model_type": str(r[2]),
                        "odds_mode": str(r[3]),
                        "cv_strategy": str(r[4]),
                        "temperature": float(r[5]),
                        "log_loss": float(r[6]) if r[6] is not None else None,
                        "brier_score": float(r[7]) if r[7] is not None else None,
                        "ece": float(r[8]) if r[8] is not None else None,
                        "accuracy": float(r[9]) if r[9] is not None else None,
                        "market_log_loss": float(r[10]) if r[10] is not None else None,
                        "artifact_path": str(r[11]),
                        "trained_at": str(r[12]),
                    }
                )

        recent_runs: list[dict[str, Any]] = []
        if "pipeline_runs" in tables:
            cols = {c[0] for c in con.execute("DESCRIBE pipeline_runs").fetchall()}
            rej_expr = "COALESCE(rejected_events, 0)" if "rejected_events" in cols else "0"
            for r in con.execute(
                f"""
                SELECT run_id, stage, sport, rows_written, completed_events, scheduled_events,
                       {rej_expr} AS rejected_events, duration_ms, recorded_at
                FROM pipeline_runs
                ORDER BY recorded_at DESC
                LIMIT ?
                """,
                [recent_limit],
            ).fetchall():
                recent_runs.append(
                    {
                        "run_id": str(r[0]),
                        "stage": str(r[1]),
                        "sport": str(r[2]),
                        "rows_written": int(r[3]),
                        "completed_events": int(r[4]),
                        "scheduled_events": int(r[5]),
                        "rejected_events": int(r[6]),
                        "duration_ms": float(r[7]),
                        "recorded_at": str(r[8]),
                    }
                )

        return {
            "duckdb_path": duckdb_path,
            "exists": True,
            "feature_tables": feature_tables,
            "snapshots": snapshots,
            "models": models,
            "recent_runs": recent_runs,
        }
    finally:
        con.close()


def format_catalog_markdown(summary: dict[str, Any]) -> str:
    """Format catalog summary as a readable Markdown observability table."""
    lines = [
        f"# Haruspex Platform Catalog (`{summary['duckdb_path']}`)",
        "",
    ]
    if not summary.get("exists"):
        lines.append("_DuckDB catalog does not exist yet. Run `make demo-football` or `haruspex-hydrate` first._")
        return "\n".join(lines)

    lines.extend(
        [
            "## Feature Tables",
            "",
            "| Table | Rows | Completed Events | Scheduled Events | Date Range |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for t in summary["feature_tables"]:
        lines.append(
            f"| `{t['table_name']}` | {t['total_rows']} | {t['completed_events']} | "
            f"{t['scheduled_events']} | {t['min_date']} .. {t['max_date']} |"
        )

    lines.extend(
        [
            "",
            "## Incremental State Snapshots",
            "",
            "| Sport | Completed Events | Watermark Date | Snapshot Size |",
            "| :--- | ---: | :--- | ---: |",
        ]
    )
    for s in summary["snapshots"]:
        lines.append(
            f"| `{s['sport']}` | {s['completed_events']} | {s['last_completed_date']} | {s['snapshot_bytes']:,} B |"
        )

    if summary["models"]:
        lines.extend(
            [
                "",
                "## Registered Models",
                "",
                "| Model ID | CV | Temp `T` | LogLoss | Market LL | ECE | Accuracy |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in summary["models"]:
            ll = f"{m['log_loss']:.4f}" if m["log_loss"] is not None else "—"
            mll = f"{m['market_log_loss']:.4f}" if m["market_log_loss"] is not None else "—"
            ece = f"{m['ece']:.4f}" if m["ece"] is not None else "—"
            acc = f"{m['accuracy'] * 100:.1f}%" if m["accuracy"] is not None else "—"
            lines.append(
                f"| `{m['model_id']}` | `{m['cv_strategy']}` | {m['temperature']:.2f} | {ll} | {mll} | {ece} | {acc} |"
            )

    if summary["recent_runs"]:
        lines.extend(
            [
                "",
                "## Recent Pipeline Runs",
                "",
                "| Stage | Sport | Rows | Rejected | Duration | Timestamp |",
                "| :--- | :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for r in summary["recent_runs"][:10]:
            lines.append(
                f"| `{r['stage']}` | `{r['sport']}` | {r['rows_written']} | "
                f"{r['rejected_events']} | {r['duration_ms']:.1f} ms | `{r['recorded_at'][:19]}Z` |"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Haruspex Platform Catalog & Lineage Status")
    parser.add_argument(
        "--duckdb-path",
        type=str,
        default=os.getenv("DUCKDB_PATH", "data/duckdb/haruspex.duckdb"),
        help="Path to DuckDB catalog file",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit raw JSON instead of Markdown")
    args = parser.parse_args()

    summary = get_catalog_summary(args.duckdb_path)
    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(format_catalog_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
