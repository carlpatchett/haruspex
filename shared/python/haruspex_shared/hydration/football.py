"""Leak-free Football (3-way Home/Draw/Away) hydration plugin with dynamic Elo and rolling form."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from ..models import make_row_id
from ..utils import normalize, parse_date, safe_float, safe_int
from .engine import SportHydrationPlugin

OUTCOME_TO_LABEL = {"home": 0, "draw": 1, "away": 2}
INITIAL_ELO = 1500.0
HOME_ELO_ADV = 65.0
ELO_K = 24.0


@dataclass
class TeamMatchRecord:
    event_date: datetime
    opponent: str
    is_home: bool
    goals_for: float
    goals_against: float
    points: int
    won: bool
    drew: bool
    shots: float | None
    shots_on_target: float | None
    corners: float | None


@dataclass
class H2HRecord:
    event_date: datetime
    home_team: str
    away_team: str
    home_goals: float
    away_goals: float
    winning_outcome: str


@dataclass
class FootballState:
    elo: dict[str, float] = field(default_factory=dict)
    team_history: dict[str, list[TeamMatchRecord]] = field(default_factory=dict)
    h2h_history: dict[tuple[str, str], list[H2HRecord]] = field(default_factory=dict)


def _mean_or_default(vals: list[float], default: float = 0.0) -> float:
    return float(np.mean(vals)) if vals else default


def _team_rolling(records: list[TeamMatchRecord], window: int) -> dict[str, float]:
    recent = records[-window:]
    if not recent:
        return {
            "pts_avg": 1.35,
            "win_rate": 0.38,
            "draw_rate": 0.25,
            "gf_avg": 1.30,
            "ga_avg": 1.30,
            "gd_avg": 0.0,
            "shots_avg": 11.0,
            "sot_avg": 4.0,
            "shot_conv": 0.11,
            "corners_avg": 5.0,
        }
    shots = [r.shots for r in recent if r.shots is not None]
    sot = [r.shots_on_target for r in recent if r.shots_on_target is not None]
    corners = [r.corners for r in recent if r.corners is not None]
    total_goals = sum(r.goals_for for r in recent)
    total_shots = sum(shots) if shots else 0.0
    return {
        "pts_avg": _mean_or_default([float(r.points) for r in recent], 1.35),
        "win_rate": sum(1 for r in recent if r.won) / len(recent),
        "draw_rate": sum(1 for r in recent if r.drew) / len(recent),
        "gf_avg": _mean_or_default([r.goals_for for r in recent], 1.30),
        "ga_avg": _mean_or_default([r.goals_against for r in recent], 1.30),
        "gd_avg": _mean_or_default([r.goals_for - r.goals_against for r in recent], 0.0),
        "shots_avg": _mean_or_default(shots, 11.0),
        "sot_avg": _mean_or_default(sot, 4.0),
        "shot_conv": (total_goals / total_shots) if total_shots > 0 else 0.11,
        "corners_avg": _mean_or_default(corners, 5.0),
    }


class FootballHydrationPlugin(SportHydrationPlugin):
    sport = "football"

    def create_state(self) -> FootballState:
        return FootballState()

    def _split_sides(self, event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        participants = event.get("participants") or []
        home = next((p for p in participants if str(p.get("role", "")).lower() == "home"), participants[0])
        away = next((p for p in participants if str(p.get("role", "")).lower() == "away"), participants[1])
        return home, away

    def extract_features(self, sanitized_event: dict[str, Any], state: FootballState) -> list[dict[str, Any]]:
        event_id = sanitized_event["event_id"]
        match_date = parse_date(sanitized_event.get("date")) or datetime.min
        home_p, away_p = self._split_sides(sanitized_event)
        home_name = str(home_p.get("name") or "Home").strip()
        away_name = str(away_p.get("name") or "Away").strip()
        h_key = normalize(home_name) or "home"
        a_key = normalize(away_name) or "away"

        home_elo = state.elo.get(h_key, INITIAL_ELO)
        away_elo = state.elo.get(a_key, INITIAL_ELO)
        elo_diff = home_elo - away_elo
        elo_home_win_exp = 1.0 / (1.0 + 10.0 ** (-((home_elo + HOME_ELO_ADV) - away_elo) / 400.0))

        h_hist = [r for r in state.team_history.get(h_key, []) if r.event_date < match_date]
        a_hist = [r for r in state.team_history.get(a_key, []) if r.event_date < match_date]

        h_rest = float((match_date - h_hist[-1].event_date).days) if h_hist else 14.0
        a_rest = float((match_date - a_hist[-1].event_date).days) if a_hist else 14.0

        h3 = _team_rolling(h_hist, 3)
        a3 = _team_rolling(a_hist, 3)
        h5 = _team_rolling(h_hist, 5)
        a5 = _team_rolling(a_hist, 5)
        h10 = _team_rolling(h_hist, 10)
        a10 = _team_rolling(a_hist, 10)

        h_home_hist = [r for r in h_hist if r.is_home]
        a_away_hist = [r for r in a_hist if not r.is_home]
        h_venue_5 = _team_rolling(h_home_hist, 5)
        a_venue_5 = _team_rolling(a_away_hist, 5)

        pair_key = (min(h_key, a_key), max(h_key, a_key))
        h2h_hist = [r for r in state.h2h_history.get(pair_key, []) if r.event_date < match_date]
        if h2h_hist:
            h2h_home_wins = 0
            h2h_draws = 0
            h2h_gd = []
            for rec in h2h_hist:
                if rec.home_team == h_key:
                    gd = rec.home_goals - rec.away_goals
                    if rec.winning_outcome == "home":
                        h2h_home_wins += 1
                    elif rec.winning_outcome == "draw":
                        h2h_draws += 1
                else:
                    gd = rec.away_goals - rec.home_goals
                    if rec.winning_outcome == "away":
                        h2h_home_wins += 1
                    elif rec.winning_outcome == "draw":
                        h2h_draws += 1
                h2h_gd.append(gd)
            h2h_meetings = len(h2h_hist)
            h2h_home_win_rate = h2h_home_wins / h2h_meetings
            h2h_draw_rate = h2h_draws / h2h_meetings
            h2h_gd_avg = float(np.mean(h2h_gd))
        else:
            h2h_meetings = 0
            h2h_home_win_rate = 0.40
            h2h_draw_rate = 0.25
            h2h_gd_avg = 0.0

        # Fair bookmaker probabilities (overround removed) if odds exist
        odds = sanitized_event.get("market_odds") or {}
        oh = safe_float(odds.get("home"))
        od = safe_float(odds.get("draw"))
        oa = safe_float(odds.get("away"))
        if oh and od and oa and oh >= 1.0 and od >= 1.0 and oa >= 1.0:
            raw_sum = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
            mp_h = (1.0 / oh) / raw_sum
            mp_d = (1.0 / od) / raw_sum
            mp_a = (1.0 / oa) / raw_sum
            overround = raw_sum - 1.0
        else:
            oh, od, oa = -1.0, -1.0, -1.0
            mp_h, mp_d, mp_a, overround = -1.0, -1.0, -1.0, -1.0

        meta = sanitized_event.get("metadata") or {}
        division = str(meta.get("division") or sanitized_event.get("competition") or "Unknown").strip()

        features: dict[str, Any] = {
            # Elo
            "home_elo": round(home_elo, 4),
            "away_elo": round(away_elo, 4),
            "elo_diff": round(elo_diff, 4),
            "elo_home_win_exp": round(elo_home_win_exp, 6),
            # Form
            "home_rest_days": h_rest,
            "away_rest_days": a_rest,
            "rest_days_diff": h_rest - a_rest,
            "home_matches_played": len(h_hist),
            "away_matches_played": len(a_hist),
            "home_pts_avg_3": h3["pts_avg"],
            "away_pts_avg_3": a3["pts_avg"],
            "home_pts_avg_5": h5["pts_avg"],
            "away_pts_avg_5": a5["pts_avg"],
            "pts_avg_diff_5": h5["pts_avg"] - a5["pts_avg"],
            "home_pts_avg_10": h10["pts_avg"],
            "away_pts_avg_10": a10["pts_avg"],
            "home_venue_pts_avg_5": h_venue_5["pts_avg"],
            "away_venue_pts_avg_5": a_venue_5["pts_avg"],
            "home_win_rate_5": h5["win_rate"],
            "away_win_rate_5": a5["win_rate"],
            "home_draw_rate_5": h5["draw_rate"],
            "away_draw_rate_5": a5["draw_rate"],
            "combined_draw_rate_5": 0.5 * (h5["draw_rate"] + a5["draw_rate"]),
            # Attack / Defense
            "home_gf_avg_5": h5["gf_avg"],
            "home_ga_avg_5": h5["ga_avg"],
            "home_gd_avg_5": h5["gd_avg"],
            "away_gf_avg_5": a5["gf_avg"],
            "away_ga_avg_5": a5["ga_avg"],
            "away_gd_avg_5": a5["gd_avg"],
            "home_shots_avg_5": h5["shots_avg"],
            "away_shots_avg_5": a5["shots_avg"],
            "home_sot_avg_5": h5["sot_avg"],
            "away_sot_avg_5": a5["sot_avg"],
            "home_shot_conv_5": h5["shot_conv"],
            "away_shot_conv_5": a5["shot_conv"],
            "home_corners_avg_5": h5["corners_avg"],
            "away_corners_avg_5": a5["corners_avg"],
            # Head-to-head
            "h2h_meetings": h2h_meetings,
            "h2h_home_win_rate": h2h_home_win_rate,
            "h2h_draw_rate": h2h_draw_rate,
            "h2h_goal_diff_avg": h2h_gd_avg,
            # Context & Market
            "division": division,
            "market_odds_home": oh,
            "market_odds_draw": od,
            "market_odds_away": oa,
            "market_prob_home": mp_h,
            "market_prob_draw": mp_d,
            "market_prob_away": mp_a,
            "market_overround": overround,
        }

        return [
            {
                "row_id": make_row_id(event_id, home_name, away_name),
                "event_id": event_id,
                "sport": self.sport,
                "selection": f"{home_name} vs {away_name}",
                "home_team": home_name,
                "away_team": away_name,
                "outcome_label": None,
                "winning_outcome": None,
                "home_goals": None,
                "away_goals": None,
                "features": features,
            }
        ]

    def attach_targets(self, rows: list[dict[str, Any]], raw_event: dict[str, Any]) -> list[dict[str, Any]]:
        if raw_event.get("status") != "completed":
            return rows
        winning = str(raw_event.get("winning_outcome") or "").lower()
        if winning not in OUTCOME_TO_LABEL:
            return rows
        home_p, away_p = self._split_sides(raw_event)
        for row in rows:
            row["winning_outcome"] = winning
            row["outcome_label"] = OUTCOME_TO_LABEL[winning]
            row["home_goals"] = safe_int(home_p.get("score"))
            row["away_goals"] = safe_int(away_p.get("score"))
        return rows

    def update_state(self, raw_event: dict[str, Any], state: FootballState) -> None:
        match_date = parse_date(raw_event.get("date"))
        if match_date is None:
            return
        winning = str(raw_event.get("winning_outcome") or "").lower()
        if winning not in OUTCOME_TO_LABEL:
            return

        home_p, away_p = self._split_sides(raw_event)
        h_key = normalize(home_p.get("name")) or "home"
        a_key = normalize(away_p.get("name")) or "away"
        hg = safe_float(home_p.get("score"))
        ag = safe_float(away_p.get("score"))
        if hg is None or ag is None:
            return

        # Update Elo with goal-difference scaling
        home_elo = state.elo.get(h_key, INITIAL_ELO)
        away_elo = state.elo.get(a_key, INITIAL_ELO)
        exp_home = 1.0 / (1.0 + 10.0 ** (-((home_elo + HOME_ELO_ADV) - away_elo) / 400.0))
        actual_home = 1.0 if winning == "home" else (0.5 if winning == "draw" else 0.0)
        gd_mult = 1.0 + 0.5 * math.log1p(abs(hg - ag))
        delta = ELO_K * gd_mult * (actual_home - exp_home)
        state.elo[h_key] = home_elo + delta
        state.elo[a_key] = away_elo - delta

        h_post = home_p.get("post_event_stats") or {}
        a_post = away_p.get("post_event_stats") or {}

        state.team_history.setdefault(h_key, []).append(
            TeamMatchRecord(
                event_date=match_date,
                opponent=a_key,
                is_home=True,
                goals_for=hg,
                goals_against=ag,
                points=3 if winning == "home" else (1 if winning == "draw" else 0),
                won=winning == "home",
                drew=winning == "draw",
                shots=safe_float(h_post.get("shots")),
                shots_on_target=safe_float(h_post.get("shots_on_target")),
                corners=safe_float(h_post.get("corners")),
            )
        )
        state.team_history.setdefault(a_key, []).append(
            TeamMatchRecord(
                event_date=match_date,
                opponent=h_key,
                is_home=False,
                goals_for=ag,
                goals_against=hg,
                points=3 if winning == "away" else (1 if winning == "draw" else 0),
                won=winning == "away",
                drew=winning == "draw",
                shots=safe_float(a_post.get("shots")),
                shots_on_target=safe_float(a_post.get("shots_on_target")),
                corners=safe_float(a_post.get("corners")),
            )
        )

        pair_key = (min(h_key, a_key), max(h_key, a_key))
        state.h2h_history.setdefault(pair_key, []).append(
            H2HRecord(
                event_date=match_date,
                home_team=h_key,
                away_team=a_key,
                home_goals=hg,
                away_goals=ag,
                winning_outcome=winning,
            )
        )
