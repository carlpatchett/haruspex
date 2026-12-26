"""Haruspex Hydrator package: chronological hydration CLI, DuckDB feature store, and state snapshots."""

from __future__ import annotations

from typing import Any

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


def __getattr__(name: str) -> Any:
    """Lazily expose CLI helpers so `python -m haruspex_hydrator.cli` emits no runpy warning."""
    if name in {"hydrate_directory", "load_raw_events", "write_hydrated_json"}:
        from . import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
