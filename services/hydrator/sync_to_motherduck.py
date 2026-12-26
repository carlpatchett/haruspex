#!/usr/bin/env python3
"""Sync local Haruspex DuckDB tables to MotherDuck."""

from __future__ import annotations

import argparse
import os
import sys

import duckdb

from duckdb_store import sync_table_to_motherduck


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync local Haruspex DuckDB hydrated tables to MotherDuck")
    parser.add_argument("local_file", nargs="?", default="data/duckdb/haruspex.duckdb")
    parser.add_argument("motherduck_path", nargs="?", default="md:haruspex")
    args = parser.parse_args()

    if not os.path.exists(args.local_file):
        print(f"Error: Local DuckDB file not found: {args.local_file}", file=sys.stderr)
        return 1

    con = duckdb.connect(args.local_file, read_only=True)
    tables = [r[0] for r in con.execute("SHOW TABLES").fetchall() if r[0].startswith("hydrated_")]
    con.close()

    if not tables:
        print("No hydrated_* tables found in local DuckDB.")
        return 0

    for table in tables:
        count = sync_table_to_motherduck(args.local_file, args.motherduck_path, table)
        print(f"Synced {table}: {count} rows -> {args.motherduck_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
