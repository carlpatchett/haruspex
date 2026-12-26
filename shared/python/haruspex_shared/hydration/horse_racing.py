"""Leak-free Horse Racing hydration plugin (100+ chronological features)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from ..models import make_row_id
from ..utils import (
    extract_classgrade_num,
    extract_prize_money,
    normalize,
    parse_date,
    parse_distance_beaten,
    parse_race_distance,
    parse_section_label,
    parse_weight,
    safe_float,
    safe_int,
    sp_to_decimal,
)
from .engine import SportHydrationPlugin


@dataclass
class HistoricalRun:
    event_id: str
    event_date: datetime
    venue: str
    distance: str
    going: str
    class_grade_num: int
    prize_money_num: int
    jockey: str | None
    trainer: str | None
    gear: str
    official_rating: int | None
    draw: int | None
    finish_position: int | None
    outcome_status: str | None
    won: bool
    distance_beaten_num: float | None
    run_style_flags: dict[str, bool]
    sectional_metrics: dict[str, float | None]


@dataclass
class HorseRacingState:
    horse_history: dict[str, list[HistoricalRun]] = field(default_factory=dict)
    trainer_history: dict[str, list[HistoricalRun]] = field(default_factory=dict)
    jockey_history: dict[str, list[HistoricalRun]] = field(default_factory=dict)
    winning_draws: dict[tuple[str, str], set[int]] = field(default_factory=dict)


def _parse_running_style(notes: str | None) -> dict[str, bool]:
    if not notes:
        return {
            "front_runner": False,
            "hold_up": False,
            "closer": False,
            "troubled_trip": False,
            "wide_trip": False,
            "clear_run": False,
        }
    lower = notes.lower()
    return {
        "front_runner": any(k in lower for k in ("led", "prominent", "always prominent", "made all")),
        "hold_up": any(k in lower for k in ("held up", "rear", "waited", "towards rear")),
        "closer": any(k in lower for k in ("headway late", "stayed on", "ran on", "finished well", "strong finish")),
        "troubled_trip": any(k in lower for k in ("hampered", "short of room", "checked", "interfered", "squeezed", "impeded")),
        "wide_trip": any(k in lower for k in ("raced wide", "wide throughout", "wide on")),
        "clear_run": any(k in lower for k in ("smooth", "travelled well", "good position", "travelled strongly")),
    }


def _compute_sectional_metrics(sectionals: dict[str, Any] | None, total_f: float) -> dict[str, float | None]:
    if not sectionals or not isinstance(sectionals, dict):
        return {}
    speeds: list[float] = []
    total_dist = 0.0
    total_time = 0.0
    for label, raw_t in sectionals.items():
        t = safe_float(raw_t)
        if t is None or t <= 0:
            continue
        try:
            start, end = parse_section_label(str(label), total_f)
        except Exception:
            continue
        length = abs(start - end)
        if length <= 0:
            continue
        speeds.append(length / t)
        total_dist += length
        total_time += t
    if not speeds:
        return {}
    metrics: dict[str, float | None] = {
        "sectional_avg_speed": float(np.mean(speeds)),
        "sectional_max_speed": float(np.max(speeds)),
        "sectional_min_speed": float(np.min(speeds)),
        "sectional_speed_std": float(np.std(speeds)),
        "overall_avg_speed": float(total_dist / total_time) if total_time > 0 else None,
        "late_pace": float(np.mean(speeds[-2:])) if len(speeds) >= 2 else None,
        "early_pace": float(np.mean(speeds[:2])) if len(speeds) >= 2 else None,
    }
    if metrics["late_pace"] is not None and metrics["early_pace"] is not None:
        metrics["late_vs_early_pace"] = float(metrics["late_pace"] - metrics["early_pace"])
    else:
        metrics["late_vs_early_pace"] = None
    return metrics


def _optimal_age_for_distance(total_f: float) -> int:
    if total_f <= 7:
        return 4
    if total_f <= 12:
        return 5
    return 6


class HorseRacingHydrationPlugin(SportHydrationPlugin):
    sport = "horse_racing"

    def create_state(self) -> HorseRacingState:
        return HorseRacingState()

    def extract_features(self, sanitized_event: dict[str, Any], state: HorseRacingState) -> list[dict[str, Any]]:
        event_id = sanitized_event["event_id"]
        race_date = parse_date(sanitized_event.get("date")) or datetime.min
        venue = str(sanitized_event.get("venue") or "Unknown").strip()
        venue_norm = normalize(venue) or ""
        meta = sanitized_event.get("metadata") or {}
        distance = str(meta.get("distance") or "Unknown").strip()
        distance_norm = normalize(distance) or ""
        going = str(meta.get("going") or "Unknown").strip()
        going_norm = normalize(going) or ""
        race_type = str(meta.get("race_type") or "Unknown").strip()
        class_grade_num = extract_classgrade_num(meta.get("class_grade"))
        prize_money_num = extract_prize_money(meta.get("prize_money"))
        total_f = parse_race_distance(distance)
        optimal_age = _optimal_age_for_distance(total_f)

        participants = sanitized_event.get("participants") or []
        field_size = len(participants)

        # Precompute race-level distributions (strictly pre-event)
        or_values: list[int] = []
        or_by_idx: dict[int, int] = {}
        sp_by_idx: dict[int, float] = {}
        weight_by_idx: dict[int, int] = {}

        for idx, p in enumerate(participants):
            pre = p.get("pre_event_attributes") or {}
            or_val = safe_int(pre.get("official_rating"))
            if or_val is not None and or_val > 0:
                or_values.append(or_val)
                or_by_idx[idx] = or_val

            sp_dec = safe_float(p.get("market_odds_decimal")) or sp_to_decimal(p.get("market_odds_raw"))
            if sp_dec is not None and sp_dec >= 1.0:
                sp_by_idx[idx] = sp_dec

            w_num = parse_weight(pre.get("weight"))
            if w_num is not None:
                weight_by_idx[idx] = w_num

        field_avg_or = float(np.mean(or_values)) if or_values else -1.0
        field_std_or = float(np.std(or_values)) if or_values else -1.0
        or_ranked = sorted(or_by_idx.items(), key=lambda kv: kv[1], reverse=True)
        or_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(or_ranked)}

        sp_ranked = sorted(sp_by_idx.items(), key=lambda kv: kv[1])
        sp_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(sp_ranked)}
        avg_sp = float(np.mean(list(sp_by_idx.values()))) if sp_by_idx else -1.0

        weights_list = list(weight_by_idx.values())
        avg_weight = float(np.mean(weights_list)) if weights_list else -1.0

        winning_draws_here = state.winning_draws.get((venue_norm, distance_norm), set())
        all_names_norm = [normalize(p.get("name")) or "" for p in participants]

        # Build per-runner features (Pass 1)
        rows: list[dict[str, Any]] = []
        front_runner_count = 0
        closer_count = 0

        for idx, p in enumerate(participants):
            name = str(p.get("name") or "Unknown").strip()
            name_norm = normalize(name) or ""
            conns = p.get("connections") or {}
            jockey_norm = normalize(conns.get("jockey"))
            trainer_norm = normalize(conns.get("trainer"))
            pre = p.get("pre_event_attributes") or {}

            prev_runs = [r for r in state.horse_history.get(name_norm, []) if r.event_date < race_date]
            last_run = prev_runs[-1] if prev_runs else None

            # Days since last run & layoff bucket
            days_since_last = (race_date - last_run.event_date).days if last_run else -1
            if days_since_last < 0:
                layoff_bucket = "NeverRan"
            elif days_since_last < 15:
                layoff_bucket = "<15"
            elif days_since_last < 31:
                layoff_bucket = "15-30"
            elif days_since_last < 61:
                layoff_bucket = "31-60"
            else:
                layoff_bucket = ">60"
            first_after_60 = 1 if days_since_last >= 60 else 0

            # Positions & form statistics
            prev_positions: list[int] = []
            for r in prev_runs:
                if r.finish_position is not None:
                    prev_positions.append(r.finish_position)
                elif r.outcome_status and r.outcome_status.upper() in {"F", "U", "P", "R", "UR", "BD", "RO", "PU"}:
                    prev_positions.append(99)

            form_std_dev = float(np.std(prev_positions)) if len(prev_positions) >= 2 else -1.0
            if prev_positions:
                w = np.exp(np.linspace(-1.0, 0.0, len(prev_positions)))
                form_weighted_avg = float(np.average(prev_positions, weights=w))
            else:
                form_weighted_avg = -1.0

            win_sr_5 = sum(1 for pos in prev_positions[-5:] if pos == 1) / min(5, len(prev_positions)) if prev_positions else 0.0
            win_sr_10 = sum(1 for pos in prev_positions[-10:] if pos == 1) / min(10, len(prev_positions)) if prev_positions else 0.0
            win_sr_20 = sum(1 for pos in prev_positions[-20:] if pos == 1) / min(20, len(prev_positions)) if prev_positions else 0.0
            place_sr_5 = sum(1 for pos in prev_positions[-5:] if pos <= 3) / min(5, len(prev_positions)) if prev_positions else 0.0
            place_sr_10 = sum(1 for pos in prev_positions[-10:] if pos <= 3) / min(10, len(prev_positions)) if prev_positions else 0.0
            recent_5 = prev_positions[-5:]
            best_pos_5 = int(min(recent_5)) if recent_5 else -1
            worst_pos_5 = int(max(recent_5)) if recent_5 else -1
            pct_top3 = sum(1 for pos in prev_positions if pos <= 3) / len(prev_positions) if prev_positions else 0.0
            avg_pos_5 = float(np.mean(recent_5)) if recent_5 else -1.0
            avg_pos_10 = float(np.mean(prev_positions[-10:])) if prev_positions else -1.0
            if len(prev_positions) >= 5:
                form_trend = float(np.polyfit(np.arange(5), prev_positions[-5:], 1)[0])
            else:
                form_trend = 0.0

            prev_beaten = [r.distance_beaten_num for r in prev_runs if r.distance_beaten_num is not None]
            avg_beaten_3 = float(np.mean(prev_beaten[-3:])) if prev_beaten else -1.0
            avg_beaten_5 = float(np.mean(prev_beaten[-5:])) if prev_beaten else -1.0

            # Course / distance / going / class history (now reading real stored event metadata!)
            track_runs = [r for r in prev_runs if r.venue == venue_norm]
            dist_runs = [r for r in prev_runs if r.distance == distance_norm]
            going_runs = [r for r in prev_runs if r.going == going_norm]
            class_runs = [r for r in prev_runs if class_grade_num > 0 and r.class_grade_num == class_grade_num]

            course_winner = 1 if any(r.won for r in track_runs) else 0
            distance_winner = 1 if any(r.won for r in dist_runs) else 0
            going_winner = 1 if any(r.won for r in going_runs) else 0
            track_win_rate = sum(1 for r in track_runs if r.won) / len(track_runs) if track_runs else 0.0
            dist_win_rate = sum(1 for r in dist_runs if r.won) / len(dist_runs) if dist_runs else 0.0
            going_win_rate = sum(1 for r in going_runs if r.won) / len(going_runs) if going_runs else 0.0

            track_pos = [r.finish_position for r in track_runs if r.finish_position is not None]
            dist_pos = [r.finish_position for r in dist_runs if r.finish_position is not None]
            going_pos = [r.finish_position for r in going_runs if r.finish_position is not None]
            class_pos = [r.finish_position for r in class_runs if r.finish_position is not None]
            win_margins = [r.distance_beaten_num for r in prev_runs if r.won and r.distance_beaten_num is not None]
            defeat_margins = [r.distance_beaten_num for r in prev_runs if not r.won and r.distance_beaten_num is not None]

            # Class change & class move frequency
            if class_grade_num > 0 and last_run and last_run.class_grade_num > 0:
                if class_grade_num < last_run.class_grade_num:
                    class_change = -1
                elif class_grade_num > last_run.class_grade_num:
                    class_change = 1
                else:
                    class_change = 0
            else:
                class_change = -99

            if len(prev_runs) >= 2:
                changes = 0
                prev_c = None
                for r in prev_runs:
                    if prev_c is not None and r.class_grade_num > 0 and r.class_grade_num != prev_c:
                        changes += 1
                    if r.class_grade_num > 0:
                        prev_c = r.class_grade_num
                class_move_freq = changes / len(prev_runs)
            else:
                class_move_freq = 0.0

            # Trainer / Jockey rolling form
            trainer_prev = [r for r in state.trainer_history.get(trainer_norm or "", []) if r.event_date < race_date]
            jockey_prev = [r for r in state.jockey_history.get(jockey_norm or "", []) if r.event_date < race_date]
            trainer_form_14d = sum(1 for r in trainer_prev if (race_date - r.event_date).days <= 14 and r.won)
            jockey_form_14d = sum(1 for r in jockey_prev if (race_date - r.event_date).days <= 14 and r.won)

            combo_stats: dict[str, Any] = {}
            for win_days in (7, 14, 30, 180):
                c_runs = [
                    r for r in trainer_prev
                    if (race_date - r.event_date).days <= win_days and r.jockey == jockey_norm and jockey_norm is not None
                ]
                n_runs = len(c_runs)
                n_wins = sum(1 for r in c_runs if r.won)
                combo_stats[f"jockey_trainer_runs_{win_days}d"] = n_runs
                combo_stats[f"jockey_trainer_wins_{win_days}d"] = n_wins
                combo_stats[f"jockey_trainer_strike_rate_{win_days}d"] = n_wins / n_runs if n_runs > 0 else 0.0

            jockey_change = 1 if last_run and last_run.jockey and jockey_norm and jockey_norm != last_run.jockey else 0
            trainer_change = 1 if last_run and last_run.trainer and trainer_norm and trainer_norm != last_run.trainer else 0

            # Head-to-head against today's rivals matched strictly by shared prior event_id
            my_by_event = {r.event_id: r.finish_position for r in prev_runs if r.finish_position is not None}
            h2h_beaten = 0
            h2h_lost = 0
            for rival_idx, rival_norm in enumerate(all_names_norm):
                if rival_idx == idx or not rival_norm:
                    continue
                for rr in state.horse_history.get(rival_norm, []):
                    if rr.event_date >= race_date or rr.finish_position is None:
                        continue
                    my_pos = my_by_event.get(rr.event_id)
                    if my_pos is not None:
                        if my_pos < rr.finish_position:
                            h2h_beaten += 1
                        elif my_pos > rr.finish_position:
                            h2h_lost += 1

            # Official rating features
            curr_or = or_by_idx.get(idx, -1)
            prev_or = last_run.official_rating if last_run and last_run.official_rating is not None else -1
            or_change = curr_or - prev_or if curr_or > 0 and prev_or > 0 else -99
            or_vs_avg = float(curr_or - field_avg_or) if curr_or > 0 and field_avg_or > 0 else -99.0
            or_rank = or_rank_map.get(idx, -1)
            pct_lower_or = (
                sum(1 for o in or_values if o < curr_or) / len(or_values)
                if curr_or > 0 and or_values
                else -1.0
            )
            hist_ors = [r.official_rating for r in prev_runs if r.official_rating is not None and r.official_rating > 0]
            or_trend_5 = float(np.polyfit(np.arange(5), hist_ors[-5:], 1)[0]) if len(hist_ors) >= 5 else 0.0
            or_volatility = float(np.std(hist_ors[-10:])) if len(hist_ors) >= 2 else -1.0
            days_since_peak_or = -1
            if hist_ors and curr_or > 0:
                peak_or = max(hist_ors)
                if curr_or >= peak_or:
                    days_since_peak_or = 0
                else:
                    for r in reversed(prev_runs):
                        if r.official_rating == peak_or:
                            days_since_peak_or = (race_date - r.event_date).days
                            break

            # Gear changes
            curr_gear = normalize(pre.get("gear")) or ""
            prev_gear = last_run.gear if last_run else ""
            gear_change = 1 if prev_gear and curr_gear != prev_gear else 0
            first_blinkers = 1 if "blinker" in curr_gear and "blinker" not in prev_gear else 0
            first_tongue = 1 if "tongue" in curr_gear and "tongue" not in prev_gear else 0
            gear_removed = 1 if prev_gear and not curr_gear else 0
            days_since_gear_change = -1
            for r in reversed(prev_runs):
                if r.gear != curr_gear:
                    days_since_gear_change = (race_date - r.event_date).days
                    break

            # Draw, weight, age, market features
            draw = safe_int(p.get("slot"))
            if draw is not None and field_size > 0:
                draw_pct = draw / field_size
                draw_pos = "Inside" if draw_pct <= 0.33 else ("Middle" if draw_pct <= 0.67 else "Outside")
                draw_top_q = 1 if draw_pct <= 0.25 else 0
                draw_bot_q = 1 if draw_pct >= 0.75 else 0
                draw_vs_winners = 1 if draw in winning_draws_here else 0
            else:
                draw_pct = -1.0
                draw_pos = "Unknown"
                draw_top_q = 0
                draw_bot_q = 0
                draw_vs_winners = 0

            weight_num = weight_by_idx.get(idx)
            age = safe_int(pre.get("age"))
            weight_vs_avg = float(weight_num - avg_weight) if weight_num is not None and avg_weight > 0 else -99.0
            weight_pct = (
                sum(1 for w in weights_list if w < weight_num) / len(weights_list)
                if weight_num is not None and weights_list
                else -1.0
            )
            age_vs_opt = float(age - optimal_age) if age is not None else -99.0
            weight_per_age = float(weight_num / age) if weight_num is not None and age and age > 0 else -1.0

            sp_dec = sp_by_idx.get(idx)
            sp_rank = sp_rank_map.get(idx, -1)
            is_fav = 1 if sp_rank == 1 else 0
            is_second_fav = 1 if sp_rank == 2 else 0
            sp_pct = sp_rank / len(sp_by_idx) if sp_rank > 0 and sp_by_idx else -1.0
            sp_vs_avg = float(sp_dec - avg_sp) if sp_dec is not None and avg_sp > 0 else -99.0

            # Strictly historical sectional speed averages (last 3 prior runs with sectionals)
            sec_keys = (
                "sectional_avg_speed",
                "sectional_max_speed",
                "sectional_min_speed",
                "sectional_speed_std",
                "late_pace",
                "early_pace",
                "late_vs_early_pace",
                "overall_avg_speed",
            )
            sec_runs = [r.sectional_metrics for r in prev_runs if r.sectional_metrics][-3:]
            sec_features: dict[str, float | None] = {}
            for k in sec_keys:
                vals: list[float] = [float(v) for m in sec_runs if (v := m.get(k)) is not None]
                sec_features[k] = float(np.mean(vals)) if vals else None

            # Strictly historical running style (last 3 runs for style, most recent prior run for trip excuse)
            recent_style_runs = prev_runs[-3:]
            rs_front = 1 if any(r.run_style_flags.get("front_runner") for r in recent_style_runs) else 0
            rs_hold = 1 if any(r.run_style_flags.get("hold_up") for r in recent_style_runs) else 0
            rs_closer = 1 if any(r.run_style_flags.get("closer") for r in recent_style_runs) else 0
            troubled_trip = 1 if last_run and last_run.run_style_flags.get("troubled_trip") else 0
            wide_trip = 1 if last_run and last_run.run_style_flags.get("wide_trip") else 0
            clear_run = 1 if last_run and last_run.run_style_flags.get("clear_run") else 0

            if rs_front:
                front_runner_count += 1
            if rs_closer:
                closer_count += 1

            features: dict[str, Any] = {
                # Core
                "official_rating": curr_or,
                "or_rank_in_field": or_rank,
                "or_vs_race_avg": or_vs_avg,
                "percentage_with_lower_or": pct_lower_or,
                "or_change": or_change,
                "or_trend_5": or_trend_5,
                "or_volatility": or_volatility,
                "days_since_peak_or": days_since_peak_or,
                "class_change": class_change,
                "class_grade_num": class_grade_num,
                "class_move_frequency": class_move_freq,
                # Form
                "days_since_last_run": days_since_last,
                "layoff_bucket": layoff_bucket,
                "first_run_after_60_layoff": first_after_60,
                "form_sum1": safe_int(pre.get("form_sum1")),
                "form_sum2": safe_int(pre.get("form_sum2")),
                "form_sum4": safe_int(pre.get("form_sum4")),
                "form_sum8": safe_int(pre.get("form_sum8")),
                "form_std_dev": form_std_dev,
                "form_weighted_avg": form_weighted_avg,
                "form_trend": form_trend,
                "win_strike_rate_5": win_sr_5,
                "win_strike_rate_10": win_sr_10,
                "win_strike_rate_20": win_sr_20,
                "place_strike_rate_5": place_sr_5,
                "place_strike_rate_10": place_sr_10,
                "best_position_5": best_pos_5,
                "worst_position_5": worst_pos_5,
                "percentage_top3_finishes": pct_top3,
                "avg_finish_position_5": avg_pos_5,
                "avg_finish_position_10": avg_pos_10,
                "avg_beaten_dist_3": avg_beaten_3,
                "avg_beaten_dist_5": avg_beaten_5,
                # Course/distance/going
                "course_winner": course_winner,
                "distance_winner": distance_winner,
                "going_winner": going_winner,
                "track_win_rate": track_win_rate,
                "distance_win_rate": dist_win_rate,
                "going_win_rate": going_win_rate,
                "avg_position_at_track": float(np.mean(track_pos)) if track_pos else -1.0,
                "avg_position_at_distance": float(np.mean(dist_pos)) if dist_pos else -1.0,
                "avg_position_on_going": float(np.mean(going_pos)) if going_pos else -1.0,
                "avg_position_in_class": float(np.mean(class_pos)) if class_pos else -1.0,
                "avg_win_margin": float(np.mean(win_margins)) if win_margins else -1.0,
                "avg_defeat_margin": float(np.mean(defeat_margins)) if defeat_margins else -1.0,
                # Connections
                "trainer_form_14d": trainer_form_14d,
                "jockey_form_14d": jockey_form_14d,
                **combo_stats,
                "jockey_change": jockey_change,
                "trainer_change": trainer_change,
                # Market
                "sp_decimal": sp_dec,
                "sp_rank": sp_rank,
                "is_favorite": is_fav,
                "is_second_favorite": is_second_fav,
                "sp_percentile": sp_pct,
                "sp_vs_race_avg": sp_vs_avg,
                # Historical sectionals
                **sec_features,
                # Context
                "venue": venue,
                "distance": distance,
                "going": going,
                "race_type": race_type,
                "distance_furlongs": total_f,
                "field_size": field_size,
                "field_quality_avg_or": field_avg_or,
                "field_quality_std_or": field_std_or,
                "draw": draw if draw is not None else -1,
                "draw_percentile": draw_pct,
                "draw_position": draw_pos,
                "draw_in_top_quartile": draw_top_q,
                "draw_in_bottom_quartile": draw_bot_q,
                "draw_vs_winners": draw_vs_winners,
                "age": age if age is not None else -1,
                "weight_num": weight_num if weight_num is not None else -1,
                "weight_vs_race_avg": weight_vs_avg,
                "weight_percentile": weight_pct,
                "age_vs_optimal_for_distance": age_vs_opt,
                "weight_per_age": weight_per_age,
                "prize_money_num": prize_money_num,
                # Changes
                "gear_change": gear_change,
                "first_time_blinkers": first_blinkers,
                "first_time_tongue_tie": first_tongue,
                "gear_removed": gear_removed,
                "days_since_gear_change": days_since_gear_change,
                "claim": safe_int(pre.get("claim")) or 0,
                # Head-to-head
                "head_to_head_beaten": h2h_beaten,
                "head_to_head_lost": h2h_lost,
                # Historical running style
                "run_style_front_runner": rs_front,
                "run_style_hold_up": rs_hold,
                "run_style_closer": rs_closer,
                "troubled_trip": troubled_trip,
                "wide_trip": wide_trip,
                "clear_run": clear_run,
            }

            rows.append(
                {
                    "row_id": make_row_id(event_id, name),
                    "event_id": event_id,
                    "sport": self.sport,
                    "selection": name,
                    "target_win": None,
                    "winning_outcome": None,
                    "market_odds_decimal": sp_dec,
                    "features": features,
                }
            )

        # Pass 2: Race pace context from strictly historical running styles
        for row in rows:
            f = row["features"]
            f["front_runner_count"] = front_runner_count
            f["closer_count"] = closer_count
            pace_adv = 0.0
            if f["run_style_closer"] and front_runner_count >= 3:
                pace_adv = 1.0
            elif f["run_style_front_runner"] and front_runner_count <= 2:
                pace_adv = 1.0
            elif f["run_style_hold_up"] and closer_count >= 3:
                pace_adv = 0.5
            f["pace_advantage"] = pace_adv

        return rows

    def attach_targets(self, rows: list[dict[str, Any]], raw_event: dict[str, Any]) -> list[dict[str, Any]]:
        if raw_event.get("status") != "completed":
            return rows
        winning_outcome = raw_event.get("winning_outcome")
        won_by_name = {
            normalize(p.get("name")): bool(p.get("won"))
            for p in raw_event.get("participants", [])
        }
        for row in rows:
            sel_norm = normalize(row["selection"])
            won = won_by_name.get(sel_norm)
            if won is None and winning_outcome:
                won = sel_norm == normalize(winning_outcome)
            row["target_win"] = 1 if won else 0
            row["winning_outcome"] = winning_outcome
        return rows

    def update_state(self, raw_event: dict[str, Any], state: HorseRacingState) -> None:
        race_date = parse_date(raw_event.get("date"))
        if race_date is None:
            return
        event_id = raw_event["event_id"]
        venue_norm = normalize(raw_event.get("venue")) or ""
        meta = raw_event.get("metadata") or {}
        distance = str(meta.get("distance") or "")
        distance_norm = normalize(distance) or ""
        going_norm = normalize(meta.get("going")) or ""
        class_grade_num = extract_classgrade_num(meta.get("class_grade"))
        prize_money_num = extract_prize_money(meta.get("prize_money"))
        total_f = parse_race_distance(distance)

        for p in raw_event.get("participants", []):
            name_norm = normalize(p.get("name"))
            if not name_norm:
                continue
            conns = p.get("connections") or {}
            jockey_norm = normalize(conns.get("jockey"))
            trainer_norm = normalize(conns.get("trainer"))
            pre = p.get("pre_event_attributes") or {}
            post = p.get("post_event_stats") or {}

            won = bool(p.get("won"))
            draw = safe_int(p.get("slot"))
            if won and draw is not None:
                state.winning_draws.setdefault((venue_norm, distance_norm), set()).add(draw)

            run = HistoricalRun(
                event_id=event_id,
                event_date=race_date,
                venue=venue_norm,
                distance=distance_norm,
                going=going_norm,
                class_grade_num=class_grade_num,
                prize_money_num=prize_money_num,
                jockey=jockey_norm,
                trainer=trainer_norm,
                gear=normalize(pre.get("gear")) or "",
                official_rating=safe_int(pre.get("official_rating")),
                draw=draw,
                finish_position=safe_int(p.get("outcome_rank")),
                outcome_status=p.get("outcome_status"),
                won=won,
                distance_beaten_num=parse_distance_beaten(post.get("distance_beaten")),
                run_style_flags=_parse_running_style(post.get("notes")),
                sectional_metrics=_compute_sectional_metrics(post.get("sectional_times"), total_f),
            )
            state.horse_history.setdefault(name_norm, []).append(run)
            if trainer_norm:
                state.trainer_history.setdefault(trainer_norm, []).append(run)
            if jockey_norm:
                state.jockey_history.setdefault(jockey_norm, []).append(run)
