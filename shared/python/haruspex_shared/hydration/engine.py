"""Core chronological anti-leakage hydration engine."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

from ..features import get_sport_config
from ..models import normalize_raw_event
from ..utils import parse_date


def strip_outcome_for_hydration(event: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied pre-event view with all outcome and post-event stats wiped.

    Guarantees structurally that no sport plugin can read current-event outcomes,
    finishing positions, scores, notes, sectionals, or match stats while computing
    pre-event features.
    """
    sanitized = copy.deepcopy(event)
    sanitized["winning_outcome"] = None
    for p in sanitized.get("participants", []):
        p["outcome_rank"] = None
        p["outcome_status"] = None
        p["won"] = None
        p["score"] = None
        p["post_event_stats"] = {}
    return sanitized


class SportHydrationPlugin(ABC):
    """Abstract base class for sport-specific chronological feature hydration plugins."""

    sport: str

    @abstractmethod
    def create_state(self) -> Any:
        """Create a fresh chronological lookback state."""

    @abstractmethod
    def extract_features(self, sanitized_event: dict[str, Any], state: Any) -> list[dict[str, Any]]:
        """Extract pre-event feature rows from a sanitized event and strictly prior state."""

    @abstractmethod
    def attach_targets(self, rows: list[dict[str, Any]], raw_event: dict[str, Any]) -> list[dict[str, Any]]:
        """Attach ground-truth target labels from raw_event AFTER pre-event features are computed."""

    @abstractmethod
    def update_state(self, raw_event: dict[str, Any], state: Any) -> None:
        """Update lookback state with a settled completed event AFTER feature extraction."""


class HydrationEngine:
    """Chronological anti-leakage hydration coordinator."""

    def __init__(self, sport: str, plugin: SportHydrationPlugin | None = None):
        self.sport = sport.strip().lower()
        self.config = get_sport_config(self.sport)
        if plugin is not None:
            self.plugin = plugin
        else:
            self.plugin = _create_default_plugin(self.sport)

    def hydrate_events(self, raw_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Hydrate a collection of events strictly chronologically with structural anti-leakage."""
        envelopes, _ = self.hydrate_events_with_state(raw_events)
        return envelopes

    def hydrate_events_with_state(
        self,
        raw_events: list[dict[str, Any]],
        initial_state: Any | None = None,
    ) -> tuple[list[dict[str, Any]], Any]:
        """Hydrate events chronologically starting from optional persisted state, returning (envelopes, final_state)."""
        normalized = [normalize_raw_event(ev, default_sport=self.sport) for ev in raw_events]
        filtered = [ev for ev in normalized if str(ev.get("sport", "")).lower() == self.sport]

        filtered.sort(
            key=lambda ev: (
                parse_date(ev.get("date")) or datetime.min,
                str(ev.get("start_time") or ""),
                str(ev.get("event_id") or ""),
            )
        )

        state = copy.deepcopy(initial_state) if initial_state is not None else self.plugin.create_state()
        hydrated_envelopes: list[dict[str, Any]] = []

        # Process date-by-date so same-day events never see earlier same-day settlements
        idx = 0
        n = len(filtered)
        while idx < n:
            day_str = str(filtered[idx].get("date") or "")[:10]
            day_batch: list[dict[str, Any]] = []
            while idx < n and str(filtered[idx].get("date") or "")[:10] == day_str:
                day_batch.append(filtered[idx])
                idx += 1

            # Pass 1: Extract pre-event features for every event on this date using strictly prior dates
            for raw_event in day_batch:
                sanitized = strip_outcome_for_hydration(raw_event)
                rows = self.plugin.extract_features(sanitized, state)
                rows = self.plugin.attach_targets(rows, raw_event)
                hydrated_envelopes.append(
                    {
                        "event_id": raw_event["event_id"],
                        "sport": self.sport,
                        "date": str(raw_event.get("date") or "")[:10],
                        "start_time": raw_event.get("start_time"),
                        "venue": raw_event.get("venue") or "Unknown",
                        "competition": raw_event.get("competition"),
                        "status": raw_event.get("status") or "scheduled",
                        "task_type": self.config["task_type"],
                        "rows": rows,
                    }
                )

            # Pass 2: Update lookback state with completed events from this date
            for raw_event in day_batch:
                if raw_event.get("status") == "completed" and raw_event.get("winning_outcome") is not None:
                    self.plugin.update_state(raw_event, state)

        return hydrated_envelopes, state


def _create_default_plugin(sport: str) -> SportHydrationPlugin:
    if sport == "horse_racing":
        from .horse_racing import HorseRacingHydrationPlugin

        return HorseRacingHydrationPlugin()
    if sport == "football":
        from .football import FootballHydrationPlugin

        return FootballHydrationPlugin()
    if sport == "tennis":
        from .tennis import TennisHydrationPlugin

        return TennisHydrationPlugin()
    raise ValueError(f"No hydration plugin registered for sport '{sport}'")
