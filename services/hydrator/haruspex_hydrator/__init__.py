"""Haruspex Hydrator package: chronological hydration CLI, DuckDB feature store, and state snapshots."""

from .cli import hydrate_directory, load_raw_events, write_hydrated_json
from .store import (
    envelopes_to_dataframe,
    load_envelopes_from_duckdb,
    load_state_snapshot,
    save_hydrated_to_duckdb,
    sync_table_to_motherduck,
)

__all__ = [
    "hydrate_directory",
    "load_raw_events",
    "write_hydrated_json",
    "envelopes_to_dataframe",
    "load_envelopes_from_duckdb",
    "load_state_snapshot",
    "save_hydrated_to_duckdb",
    "sync_table_to_motherduck",
]
