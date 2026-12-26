"""Haruspex Multi-Sport Hydrator CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from haruspex_shared.features import SPORT_CONFIGS
from haruspex_shared.hydration.engine import HydrationEngine
from haruspex_shared.models import normalize_raw_event

from .store import save_hydrated_to_duckdb


def load_raw_events(input_dir: str) -> list[dict[str, Any]]:
    root = Path(input_dir)
    events: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            events.append(normalize_raw_event(raw))
        except Exception as exc:
            print(f"Warning: skipping unreadable JSON {path}: {exc}", file=sys.stderr)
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
) -> dict[str, int]:
    raw_events = load_raw_events(input_dir)
    if not raw_events:
        return {}

    if sport == "all":
        sports_found = sorted({str(e.get("sport", "")).lower() for e in raw_events} & set(SPORT_CONFIGS.keys()))
    else:
        sports_found = [sport.strip().lower()]

    counts: dict[str, int] = {}
    for sp in sports_found:
        t0 = time.perf_counter()
        engine = HydrationEngine(sp)
        envelopes, final_state = engine.hydrate_events_with_state(raw_events)
        if not envelopes:
            continue
        if mode in {"hydrate", "both"}:
            write_hydrated_json(envelopes, output_dir)
        if mode in {"duckdb", "both"}:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_rows = save_hydrated_to_duckdb(
                sp,
                envelopes,
                duckdb_path,
                state=final_state,
                duration_ms=elapsed_ms,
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
    )
    if not counts:
        print(f"No matching events found in '{args.input_dir}' for sport='{args.sport}'.")
        return 0

    for sp, row_count in counts.items():
        target = args.duckdb_path if args.mode != "hydrate" else args.output_dir
        print(f"Hydrated sport '{sp}': {row_count} rows -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
