"""Canonical SportEvent normalization, ID hashing, and JSON Schema validation."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema

from .utils import safe_int, sp_to_decimal

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"


@lru_cache(maxsize=8)
def _load_schema(filename: str) -> dict[str, Any]:
    try:
        res = resources.files("haruspex_shared.schemas").joinpath(filename)
        if res.is_file():
            return json.loads(res.read_text(encoding="utf-8"))
    except (ModuleNotFoundError, FileNotFoundError):
        pass
    path = SCHEMAS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def validate_event_dict(event: dict[str, Any]) -> None:
    """Validate a canonical SportEvent dict against shared/schemas/event_schema.json."""
    jsonschema.validate(instance=event, schema=_load_schema("event_schema.json"))


def validate_hydrated_dict(envelope: dict[str, Any]) -> None:
    """Validate a hydrated event envelope against shared/schemas/hydrated_event_schema.json."""
    jsonschema.validate(instance=envelope, schema=_load_schema("hydrated_event_schema.json"))


def validate_prediction_dict(prediction: dict[str, Any]) -> None:
    """Validate prediction output against shared/schemas/prediction_schema.json."""
    jsonschema.validate(instance=prediction, schema=_load_schema("prediction_schema.json"))


def validate_backtest_dict(report: dict[str, Any]) -> None:
    """Validate walk-forward backtest report against shared/schemas/backtest_schema.json."""
    jsonschema.validate(instance=report, schema=_load_schema("backtest_schema.json"))


def make_row_id(*parts: Any) -> int:
    """Deterministic positive 63-bit integer primary key for DuckDB rows."""
    key = "|".join(str(p or "").strip().lower() for p in parts)
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF


def normalize_raw_event(raw: dict[str, Any], default_sport: str = "horse_racing") -> dict[str, Any]:
    """Normalize either canonical SportEvent JSON or legacy PascalCase Race JSON into SportEvent."""
    if "sport" in raw and "participants" in raw:
        # Ensure optional dicts exist so downstream code can access them safely
        event = dict(raw)
        event.setdefault("metadata", {})
        event.setdefault("status", "completed" if event.get("winning_outcome") else "scheduled")
        normalized_participants = []
        for p in event.get("participants", []):
            p_copy = dict(p)
            p_copy.setdefault("connections", {})
            p_copy.setdefault("pre_event_attributes", {})
            p_copy.setdefault("post_event_stats", {})
            if p_copy.get("market_odds_decimal") is None and p_copy.get("market_odds_raw"):
                p_copy["market_odds_decimal"] = sp_to_decimal(p_copy["market_odds_raw"])
            normalized_participants.append(p_copy)
        event["participants"] = normalized_participants
        return event

    # Legacy PascalCase Race JSON -> canonical horse_racing SportEvent
    venue = str(raw.get("Track") or "Unknown").strip()
    date_str = str(raw.get("Date") or "")[:10]
    race_time = str(raw.get("RaceTime") or "00:00").strip()
    venue_slug = venue.lower().replace(" ", "_")
    event_id = f"{default_sport}:{date_str}:{venue_slug}:{race_time}"

    runners = raw.get("Runners") or []
    has_results = any(r.get("Result") or r.get("Winner") for r in runners)
    participants = []
    market_odds: dict[str, float] = {}
    winning_outcome: str | None = None

    for r in runners:
        name = str(r.get("Name") or "Unknown").strip()
        sp_raw = r.get("SP")
        sp_dec = sp_to_decimal(sp_raw)
        if sp_dec is not None:
            market_odds[name] = sp_dec

        is_winner = bool(r.get("Winner")) or str(r.get("Result") or "").strip() == "1"
        if has_results and is_winner:
            winning_outcome = name

        post_stats: dict[str, Any] = {}
        if has_results:
            if r.get("DistanceBeaten") is not None:
                post_stats["distance_beaten"] = r.get("DistanceBeaten")
            if r.get("Notes"):
                post_stats["notes"] = r.get("Notes")
            if r.get("SectionalTimesByLabel"):
                post_stats["sectional_times"] = r.get("SectionalTimesByLabel")

        participants.append(
            {
                "name": name,
                "role": "runner",
                "slot": safe_int(r.get("Draw")),
                "market_odds_raw": sp_raw,
                "market_odds_decimal": sp_dec,
                "connections": {
                    "jockey": r.get("Jockey"),
                    "trainer": r.get("Trainer"),
                },
                "pre_event_attributes": {
                    "age": safe_int(r.get("Age")),
                    "weight": r.get("Weight"),
                    "official_rating": r.get("OfficialRating"),
                    "form": r.get("Form"),
                    "gear": r.get("Gear"),
                    "gear_raw": r.get("GearRaw"),
                    "claim": safe_int(r.get("Claim")),
                    "form_sum1": safe_int(r.get("FormSum1")),
                    "form_sum2": safe_int(r.get("FormSum2")),
                    "form_sum4": safe_int(r.get("FormSum4")),
                    "form_sum8": safe_int(r.get("FormSum8")),
                },
                "outcome_rank": safe_int(r.get("Result")) if has_results else None,
                "outcome_status": str(r.get("Result")) if has_results and r.get("Result") is not None else None,
                "won": is_winner if has_results else None,
                "score": None,
                "post_event_stats": post_stats,
            }
        )

    return {
        "event_id": event_id,
        "sport": default_sport,
        "competition": "UK Racing",
        "season": date_str[:4] if len(date_str) >= 4 else None,
        "venue": venue,
        "date": date_str,
        "start_time": race_time,
        "status": "completed" if has_results else "scheduled",
        "outcome_mode": "participant_win",
        "possible_outcomes": [p["name"] for p in participants],
        "winning_outcome": winning_outcome,
        "market_odds": market_odds or None,
        "metadata": {
            "distance": raw.get("Distance"),
            "going": raw.get("Going"),
            "class_grade": raw.get("ClassGrade"),
            "race_type": raw.get("RaceType"),
            "age_range": raw.get("AgeRange"),
            "prize_money": raw.get("PrizeMoney"),
            "start_type": raw.get("Start"),
            "weather": raw.get("Weather"),
            "wind": raw.get("Wind"),
            "rainfall": raw.get("Rainfall"),
            "draw_advantage": raw.get("DrawAdvantage"),
        },
        "participants": participants,
    }
