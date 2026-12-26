"""Chronological anti-leakage multi-sport feature hydration engine."""

from .engine import HydrationEngine, SportHydrationPlugin, strip_outcome_for_hydration
from .football import FootballHydrationPlugin
from .horse_racing import HorseRacingHydrationPlugin

__all__ = [
    "HydrationEngine",
    "SportHydrationPlugin",
    "strip_outcome_for_hydration",
    "HorseRacingHydrationPlugin",
    "FootballHydrationPlugin",
]
