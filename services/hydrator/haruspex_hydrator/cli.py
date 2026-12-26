"""Haruspex Multi-Sport Hydrator CLI with contract validation, quarantine, and incremental mode."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from haruspex_shared.features import SPORT_CONFIGS
from haruspex_shared.hydration.engine import HydrationEngine
from haruspex_shared.models import normalize_raw_event, validate_event_dict, validate_hydrated_dict

from .store import load_processed_event_ids, load_snapshot_metadata, save_hydrated_to_duckdb


def load_and_validate_raw_events(
    input_dir: str,
    quarantine_dir: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Load raw JSON events, enforcing event_schema.json and routing invalid payloads to quarantine."""
    root = Path(input_dir)
    events: list[dict[str, Any]] = []
    rejected = 0
    q_root = Path(quarantine_dir) if quarantine_dir else None

    for path in sorted(root.rglob("*.json")):
        raw_text = ""
        try:
            raw_text = path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
            if not isinstance(raw, dict):
                raise ValueError("Top-level JSON value must be an object")
            normalized = normalize_raw_event(raw)
            validate_event_dict(normalized)
            events.append(normalized)
        except Exception as exc:
            rejected += 1
            if q_root is not None:
                q_root.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
                dest = q_root / f"{path.stem}_{digest}.quarantine.json"
                dest.write_text(
                    json.dumps(
                        {
                            "source_file": str(path),
                            "rejected_at": datetime.now(UTC).isoformat(),
                            "reason": str(exc),
                            "raw_payload": raw_text,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            else:
                print(f"Warning: skipping invalid event JSON {path}: {exc}", file=sys.stderr)
    return events, rejected


def load_raw_events(input_dir: str) -> list[dict[str, Any]]:
    """Load and validate raw JSON events from input_dir."""
    events, _ = load_and_validate_raw_events(input_dir)
    return events


def write_hydrated_json(envelopes: list[dict[str, Any]], output_dir: str) -> int:
    out_root = Path(output_dir)
    written = 0
    for env in envelopes:
        sport = env["sport"]
        date_str = env["date"]
        venue = str(env.get("venue") or "Unknown").replace("/", "_")
        slug = env["event_id"].split(":")[-1].replace("/", "_").replace(":", "-")
        dest = out_root / sport / date_str / venue / f"{slug}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(env, indent=2), encoding="utf-8")
        written += 1
    return written


def hydrate_directory(
    input_dir: str,
    output_dir: str,
    duckdb_path: str,
    sport: str = "all",
    mode: str = "both",
    incremental: bool = False,
    quarantine_dir: str | None = None,
) -> dict[str, int]:
    """Hydrate raw SportEvent JSON into feature envelopes and DuckDB with optional incremental resume."""
    raw_events, rejected_count = load_and_validate_raw_events(input_dir, quarantine_dir=quarantine_dir)
    if not raw_events:
        return {}

    if sport == "all":
        sports_found = sorted({str(e.get("sport", "")).lower() for e in raw_events} & set(SPORT_CONFIGS.keys()))
    else:
        sports_found = [sport.strip().lower()]

    counts: dict[str, int] = {}
    for sp in sports_found:
        t0 = time.perf_counter()
        sp_events = [e for e in raw_events if str(e.get("sport", "")).lower() == sp]
        if not sp_events:
            continue

        initial_state = None
        prior_completed = 0
        prior_last_date = ""
        if incremental and mode in {"duckdb", "both"}:
            snap_meta = load_snapshot_metadata(duckdb_path, sp)
            if snap_meta is not None:
                initial_state = snap_meta["state"]
                prior_completed = snap_meta["completed_events"]
                prior_last_date = snap_meta["last_completed_date"]
            already_applied = load_processed_event_ids(duckdb_path, sp)
            # Exactly-once semantics: skip completed events already applied to state
            sp_events = [
                e
                for e in sp_events
                if not (e.get("status") == "completed" and e.get("event_id") in already_applied)
            ]

        engine = HydrationEngine(sp)
        envelopes, final_state = engine.hydrate_events_with_state(sp_events, initial_state=initial_state)
        for env in envelopes:
            validate_hydrated_dict(env)

        if mode in {"hydrate", "both"} and envelopes:
            write_hydrated_json(envelopes, output_dir)
        if mode in {"duckdb", "both"}:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_rows = save_hydrated_to_duckdb(
                sp,
                envelopes,
                duckdb_path,
                state=final_state,
                duration_ms=elapsed_ms,
                rejected_events=rejected_count,
                incremental=incremental,
                prior_completed_events=prior_completed,
                prior_last_completed_date=prior_last_date,
            )
            counts[sp] = total_rows
        else:
            counts[sp] = sum(len(e["rows"]) for e in envelopes)
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Haruspex Multi-Sport Hydrator - Chronological anti-leakage feature engineering"
    )
    parser.add_argument(
        "--sport",
        choices=[*sorted(SPORT_CONFIGS.keys()), "all"],
        default=os.getenv("SPORT", "all"),
        help="Sport to hydrate (default: all discovered sports)",
    )
    parser.add_argument(
        "--mode",
        choices=["hydrate", "duckdb", "both"],
        default="both",
        help="Output mode: hydrate (JSON only), duckdb (DuckDB only), or both (default: both)",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=os.getenv("INPUT_DIR", "data/raw"),
        help="Directory containing raw SportEvent JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.getenv("OUTPUT_DIR", "data/hydrated"),
        help="Directory for hydrated JSON envelopes",
    )
    parser.add_argument(
        "--duckdb-path",
        type=str,
        default=os.getenv("DUCKDB_PATH", "data/duckdb/haruspex.duckdb"),
        help="Path to local DuckDB file or md:<database> for MotherDuck",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Resume from DuckDB state snapshot and skip already-applied completed event_ids (exactly-once)",
    )
    parser.add_argument(
        "--quarantine-dir",
        type=str,
        default=os.getenv("QUARANTINE_DIR", "data/quarantine"),
        help="Directory for schema-invalid / malformed raw event dead-letter files",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist", file=sys.stderr)
        return 1

    counts = hydrate_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        duckdb_path=args.duckdb_path,
        sport=args.sport,
        mode=args.mode,
        incremental=args.incremental,
        quarantine_dir=args.quarantine_dir or None,
    )
    if not counts:
        print(f"No matching valid events found in '{args.input_dir}' for sport='{args.sport}'.")
        return 0

    for sp, row_count in counts.items():
        target = args.duckdb_path if args.mode != "hydrate" else args.output_dir
        mode_tag = " (incremental)" if args.incremental else ""
        print(f"Hydrated sport '{sp}'{mode_tag}: {row_count} rows -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
