"""Leak-free Tennis (2-way match_2way) hydration plugin with overall + surface-specific Elo."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from ..models import make_row_id
from ..utils import normalize, parse_date, safe_float, safe_int
from .engine import SportHydrationPlugin

OUTCOME_TO_LABEL = {"home": 0, "away": 1}
INITIAL_ELO = 1500.0
ELO_K_OVERALL = 28.0
ELO_K_SURFACE = 32.0


@dataclass
class PlayerMatchRecord:
    event_date: datetime
    opponent: str
    surface: str
    won: bool
    sets_for: float
    sets_against: float
    aces: float | None
    double_faults: float | None
    first_serve_won_pct: float | None


@dataclass
class TennisH2HRecord:
    event_date: datetime
    player1: str
    player2: str
    winning_outcome: str


@dataclass
class TennisState:
    elo: dict[str, float] = field(default_factory=dict)
    surface_elo: dict[tuple[str, str], float] = field(default_factory=dict)
    player_history: dict[str, list[PlayerMatchRecord]] = field(default_factory=dict)
    h2h_history: dict[tuple[str, str], list[TennisH2HRecord]] = field(default_factory=dict)


def _mean_or_default(vals: list[float], default: float = 0.0) -> float:
    return float(np.mean(vals)) if vals else default


def _player_rolling(records: list[PlayerMatchRecord], window: int) -> dict[str, float]:
    recent = records[-window:]
    if not recent:
        return {
            "win_rate": 0.50,
            "aces_avg": 7.0,
            "df_avg": 2.5,
            "first_serve_won_avg": 72.0,
            "set_diff_avg": 0.0,
        }
    aces = [r.aces for r in recent if r.aces is not None]
    dfs = [r.double_faults for r in recent if r.double_faults is not None]
    fsw = [r.first_serve_won_pct for r in recent if r.first_serve_won_pct is not None]
    return {
        "win_rate": sum(1 for r in recent if r.won) / len(recent),
        "aces_avg": _mean_or_default(aces, 7.0),
        "df_avg": _mean_or_default(dfs, 2.5),
        "first_serve_won_avg": _mean_or_default(fsw, 72.0),
        "set_diff_avg": _mean_or_default([r.sets_for - r.sets_against for r in recent], 0.0),
    }


class TennisHydrationPlugin(SportHydrationPlugin):
    sport = "tennis"

    def create_state(self) -> TennisState:
        return TennisState()

    def _split_players(self, event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        participants = event.get("participants") or []
        p1 = next((p for p in participants if str(p.get("role", "")).lower() == "home"), participants[0])
        p2 = next((p for p in participants if str(p.get("role", "")).lower() == "away"), participants[1])
        return p1, p2

    def extract_features(self, sanitized_event: dict[str, Any], state: TennisState) -> list[dict[str, Any]]:
        event_id = sanitized_event["event_id"]
        match_date = parse_date(sanitized_event.get("date")) or datetime.min
        p1, p2 = self._split_players(sanitized_event)
        p1_name = str(p1.get("name") or "Player 1").strip()
        p2_name = str(p2.get("name") or "Player 2").strip()
        k1 = normalize(p1_name) or "player1"
        k2 = normalize(p2_name) or "player2"

        meta = sanitized_event.get("metadata") or {}
        surface = str(meta.get("surface") or "Hard").strip()
        surf_key = surface.lower()
        rnd = str(meta.get("round") or "Unknown").strip()
        tournament = str(sanitized_event.get("competition") or sanitized_event.get("venue") or "Unknown").strip()
        best_of = safe_int(meta.get("best_of")) or 3

        h_elo = state.elo.get(k1, INITIAL_ELO)
        a_elo = state.elo.get(k2, INITIAL_ELO)
        h_s_elo = state.surface_elo.get((k1, surf_key), INITIAL_ELO)
        a_s_elo = state.surface_elo.get((k2, surf_key), INITIAL_ELO)
        blended_h = 0.5 * h_elo + 0.5 * h_s_elo
        blended_a = 0.5 * a_elo + 0.5 * a_s_elo
        blended_exp = 1.0 / (1.0 + 10.0 ** (-(blended_h - blended_a) / 400.0))

        h_hist = [r for r in state.player_history.get(k1, []) if r.event_date < match_date]
        a_hist = [r for r in state.player_history.get(k2, []) if r.event_date < match_date]

        h_rest = float((match_date - h_hist[-1].event_date).days) if h_hist else 14.0
        a_rest = float((match_date - a_hist[-1].event_date).days) if a_hist else 14.0

        h5 = _player_rolling(h_hist, 5)
        a5 = _player_rolling(a_hist, 5)
        h10 = _player_rolling(h_hist, 10)
        a10 = _player_rolling(a_hist, 10)

        h_surf_10 = _player_rolling([r for r in h_hist if r.surface == surf_key], 10)
        a_surf_10 = _player_rolling([r for r in a_hist if r.surface == surf_key], 10)

        pair_key = (min(k1, k2), max(k1, k2))
        h2h_hist = [r for r in state.h2h_history.get(pair_key, []) if r.event_date < match_date]
        if h2h_hist:
            h2h_wins = sum(
                1
                for rec in h2h_hist
                if (rec.player1 == k1 and rec.winning_outcome == "home")
                or (rec.player2 == k1 and rec.winning_outcome == "away")
            )
            h2h_meetings = len(h2h_hist)
            h2h_win_rate = h2h_wins / h2h_meetings
        else:
            h2h_meetings = 0
            h2h_win_rate = 0.50

        p1_pre = p1.get("pre_event_attributes") or {}
        p2_pre = p2.get("pre_event_attributes") or {}
        rank1 = float(safe_int(p1_pre.get("ranking")) or 50)
        rank2 = float(safe_int(p2_pre.get("ranking")) or 50)

        odds = sanitized_event.get("market_odds") or {}
        oh = safe_float(odds.get("home"))
        oa = safe_float(odds.get("away"))
        if oh and oa and oh >= 1.0 and oa >= 1.0:
            raw_sum = (1.0 / oh) + (1.0 / oa)
            mp_h = (1.0 / oh) / raw_sum
            mp_a = (1.0 / oa) / raw_sum
            overround = raw_sum - 1.0
        else:
            oh, oa = -1.0, -1.0
            mp_h, mp_a, overround = -1.0, -1.0, -1.0

        features: dict[str, Any] = {
            "home_elo": round(h_elo, 4),
            "away_elo": round(a_elo, 4),
            "elo_diff": round(h_elo - a_elo, 4),
            "home_surface_elo": round(h_s_elo, 4),
            "away_surface_elo": round(a_s_elo, 4),
            "surface_elo_diff": round(h_s_elo - a_s_elo, 4),
            "blended_elo_win_exp": round(blended_exp, 6),
            "home_rest_days": h_rest,
            "away_rest_days": a_rest,
            "rest_days_diff": h_rest - a_rest,
            "home_matches_played": len(h_hist),
            "away_matches_played": len(a_hist),
            "home_win_rate_5": h5["win_rate"],
            "away_win_rate_5": a5["win_rate"],
            "home_win_rate_10": h10["win_rate"],
            "away_win_rate_10": a10["win_rate"],
            "home_surface_win_rate_10": h_surf_10["win_rate"],
            "away_surface_win_rate_10": a_surf_10["win_rate"],
            "home_aces_avg_5": h5["aces_avg"],
            "away_aces_avg_5": a5["aces_avg"],
            "home_df_avg_5": h5["df_avg"],
            "away_df_avg_5": a5["df_avg"],
            "home_first_serve_won_avg_5": h5["first_serve_won_avg"],
            "away_first_serve_won_avg_5": a5["first_serve_won_avg"],
            "home_set_diff_avg_5": h5["set_diff_avg"],
            "away_set_diff_avg_5": a5["set_diff_avg"],
            "h2h_meetings": h2h_meetings,
            "h2h_home_win_rate": h2h_win_rate,
            "surface": surface,
            "round": rnd,
            "tournament": tournament,
            "best_of": float(best_of),
            "home_ranking": rank1,
            "away_ranking": rank2,
            "ranking_diff": rank2 - rank1,
            "market_odds_home": oh,
            "market_odds_away": oa,
            "market_prob_home": mp_h,
            "market_prob_away": mp_a,
            "market_overround": overround,
        }

        return [
            {
                "row_id": make_row_id(event_id, p1_name, p2_name),
                "event_id": event_id,
                "sport": self.sport,
                "selection": f"{p1_name} vs {p2_name}",
                "home_team": p1_name,
                "away_team": p2_name,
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
        p1, p2 = self._split_players(raw_event)
        for row in rows:
            row["winning_outcome"] = winning
            row["outcome_label"] = OUTCOME_TO_LABEL[winning]
            row["home_goals"] = safe_int(p1.get("score"))
            row["away_goals"] = safe_int(p2.get("score"))
        return rows

    def update_state(self, raw_event: dict[str, Any], state: TennisState) -> None:
        match_date = parse_date(raw_event.get("date"))
        if match_date is None:
            return
        winning = str(raw_event.get("winning_outcome") or "").lower()
        if winning not in OUTCOME_TO_LABEL:
            return

        p1, p2 = self._split_players(raw_event)
        k1 = normalize(p1.get("name")) or "player1"
        k2 = normalize(p2.get("name")) or "player2"
        sets1 = safe_float(p1.get("score"))
        sets2 = safe_float(p2.get("score"))
        if sets1 is None or sets2 is None:
            return

        meta = raw_event.get("metadata") or {}
        surf_key = str(meta.get("surface") or "Hard").strip().lower()
        actual1 = 1.0 if winning == "home" else 0.0

        # Overall Elo update
        elo1 = state.elo.get(k1, INITIAL_ELO)
        elo2 = state.elo.get(k2, INITIAL_ELO)
        exp1 = 1.0 / (1.0 + 10.0 ** (-(elo1 - elo2) / 400.0))
        d_overall = ELO_K_OVERALL * (actual1 - exp1)
        state.elo[k1] = elo1 + d_overall
        state.elo[k2] = elo2 - d_overall

        # Surface-specific Elo update (only affects this surface)
        s_elo1 = state.surface_elo.get((k1, surf_key), INITIAL_ELO)
        s_elo2 = state.surface_elo.get((k2, surf_key), INITIAL_ELO)
        s_exp1 = 1.0 / (1.0 + 10.0 ** (-(s_elo1 - s_elo2) / 400.0))
        d_surf = ELO_K_SURFACE * (actual1 - s_exp1)
        state.surface_elo[(k1, surf_key)] = s_elo1 + d_surf
        state.surface_elo[(k2, surf_key)] = s_elo2 - d_surf

        p1_post = p1.get("post_event_stats") or {}
        p2_post = p2.get("post_event_stats") or {}
        state.player_history.setdefault(k1, []).append(
            PlayerMatchRecord(
                event_date=match_date,
                opponent=k2,
                surface=surf_key,
                won=winning == "home",
                sets_for=sets1,
                sets_against=sets2,
                aces=safe_float(p1_post.get("aces")),
                double_faults=safe_float(p1_post.get("double_faults")),
                first_serve_won_pct=safe_float(p1_post.get("first_serve_won_pct")),
            )
        )
        state.player_history.setdefault(k2, []).append(
            PlayerMatchRecord(
                event_date=match_date,
                opponent=k1,
                surface=surf_key,
                won=winning == "away",
                sets_for=sets2,
                sets_against=sets1,
                aces=safe_float(p2_post.get("aces")),
                double_faults=safe_float(p2_post.get("double_faults")),
                first_serve_won_pct=safe_float(p2_post.get("first_serve_won_pct")),
            )
        )

        pair_key = (min(k1, k2), max(k1, k2))
        state.h2h_history.setdefault(pair_key, []).append(
            TennisH2HRecord(
                event_date=match_date,
                player1=k1,
                player2=k2,
                winning_outcome=winning,
            )
        )
