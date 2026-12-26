"""Per-sport ML task metadata and feature group registries."""

from __future__ import annotations

from typing import Any

SPORT_CONFIGS: dict[str, dict[str, Any]] = {
    "horse_racing": {
        "table_name": "hydrated_horse_racing",
        "task_type": "field_binary",
        "target_column": "target_win",
        "outcome_classes": ["lose", "win"],
        "categorical_features": [
            "venue",
            "distance",
            "going",
            "race_type",
            "layoff_bucket",
            "draw_position",
        ],
        "feature_groups": {
            "core": {
                "description": "Core rating and class indicators",
                "features": [
                    "official_rating",
                    "or_rank_in_field",
                    "or_vs_race_avg",
                    "percentage_with_lower_or",
                    "or_change",
                    "or_trend_5",
                    "or_volatility",
                    "days_since_peak_or",
                    "class_change",
                    "class_grade_num",
                    "class_move_frequency",
                ],
            },
            "form": {
                "description": "Recent form and performance trends",
                "features": [
                    "days_since_last_run",
                    "layoff_bucket",
                    "first_run_after_60_layoff",
                    "form_sum1",
                    "form_sum2",
                    "form_sum4",
                    "form_sum8",
                    "form_std_dev",
                    "form_weighted_avg",
                    "form_trend",
                    "win_strike_rate_5",
                    "win_strike_rate_10",
                    "win_strike_rate_20",
                    "place_strike_rate_5",
                    "place_strike_rate_10",
                    "best_position_5",
                    "worst_position_5",
                    "percentage_top3_finishes",
                    "avg_finish_position_5",
                    "avg_finish_position_10",
                    "avg_beaten_dist_3",
                    "avg_beaten_dist_5",
                ],
            },
            "course": {
                "description": "Course, distance, and going performance",
                "features": [
                    "course_winner",
                    "distance_winner",
                    "going_winner",
                    "track_win_rate",
                    "distance_win_rate",
                    "going_win_rate",
                    "avg_position_at_track",
                    "avg_position_at_distance",
                    "avg_position_on_going",
                    "avg_position_in_class",
                    "avg_win_margin",
                    "avg_defeat_margin",
                ],
            },
            "connections": {
                "description": "Jockey and trainer performance",
                "features": [
                    "trainer_form_14d",
                    "jockey_form_14d",
                    "jockey_trainer_runs_7d",
                    "jockey_trainer_wins_7d",
                    "jockey_trainer_strike_rate_7d",
                    "jockey_trainer_runs_14d",
                    "jockey_trainer_wins_14d",
                    "jockey_trainer_strike_rate_14d",
                    "jockey_trainer_runs_30d",
                    "jockey_trainer_wins_30d",
                    "jockey_trainer_strike_rate_30d",
                    "jockey_trainer_runs_180d",
                    "jockey_trainer_wins_180d",
                    "jockey_trainer_strike_rate_180d",
                    "jockey_change",
                    "trainer_change",
                ],
            },
            "market": {
                "description": "Pre-race market odds and rank",
                "features": [
                    "sp_decimal",
                    "sp_rank",
                    "is_favorite",
                    "is_second_favorite",
                    "sp_percentile",
                    "sp_vs_race_avg",
                ],
            },
            "sectionals": {
                "description": "Strictly historical sectional speed and pace profiles",
                "features": [
                    "sectional_avg_speed",
                    "sectional_max_speed",
                    "sectional_min_speed",
                    "sectional_speed_std",
                    "late_pace",
                    "early_pace",
                    "late_vs_early_pace",
                    "overall_avg_speed",
                ],
            },
            "context": {
                "description": "Race context, draw, weight, and field composition",
                "features": [
                    "venue",
                    "distance",
                    "going",
                    "race_type",
                    "distance_furlongs",
                    "field_size",
                    "field_quality_avg_or",
                    "field_quality_std_or",
                    "draw",
                    "draw_percentile",
                    "draw_position",
                    "draw_in_top_quartile",
                    "draw_in_bottom_quartile",
                    "draw_vs_winners",
                    "age",
                    "weight_num",
                    "weight_vs_race_avg",
                    "weight_percentile",
                    "age_vs_optimal_for_distance",
                    "weight_per_age",
                    "prize_money_num",
                ],
            },
            "changes": {
                "description": "Equipment changes and jockey claims",
                "features": [
                    "gear_change",
                    "first_time_blinkers",
                    "first_time_tongue_tie",
                    "gear_removed",
                    "days_since_gear_change",
                    "claim",
                ],
            },
            "head_to_head": {
                "description": "Prior meetings against today's rivals",
                "features": [
                    "head_to_head_beaten",
                    "head_to_head_lost",
                ],
            },
            "running_style": {
                "description": "Historical running style and race pace context",
                "features": [
                    "run_style_front_runner",
                    "run_style_hold_up",
                    "run_style_closer",
                    "troubled_trip",
                    "wide_trip",
                    "clear_run",
                    "front_runner_count",
                    "closer_count",
                    "pace_advantage",
                ],
            },
        },
    },
    "football": {
        "table_name": "hydrated_football",
        "task_type": "multiclass",
        "target_column": "outcome_label",
        "outcome_classes": ["home", "draw", "away"],
        "categorical_features": [
            "division",
        ],
        "feature_groups": {
            "elo": {
                "description": "Dynamic pre-match Elo ratings and win expectation",
                "features": [
                    "home_elo",
                    "away_elo",
                    "elo_diff",
                    "elo_home_win_exp",
                ],
            },
            "form": {
                "description": "Rolling points, win/draw rates, venue splits, and rest days",
                "features": [
                    "home_rest_days",
                    "away_rest_days",
                    "rest_days_diff",
                    "home_matches_played",
                    "away_matches_played",
                    "home_pts_avg_3",
                    "away_pts_avg_3",
                    "home_pts_avg_5",
                    "away_pts_avg_5",
                    "pts_avg_diff_5",
                    "home_pts_avg_10",
                    "away_pts_avg_10",
                    "home_venue_pts_avg_5",
                    "away_venue_pts_avg_5",
                    "home_win_rate_5",
                    "away_win_rate_5",
                    "home_draw_rate_5",
                    "away_draw_rate_5",
                    "combined_draw_rate_5",
                ],
            },
            "attack_defense": {
                "description": "Rolling goals, shots, shots on target, conversion, and corners",
                "features": [
                    "home_gf_avg_5",
                    "home_ga_avg_5",
                    "home_gd_avg_5",
                    "away_gf_avg_5",
                    "away_ga_avg_5",
                    "away_gd_avg_5",
                    "home_shots_avg_5",
                    "away_shots_avg_5",
                    "home_sot_avg_5",
                    "away_sot_avg_5",
                    "home_shot_conv_5",
                    "away_shot_conv_5",
                    "home_corners_avg_5",
                    "away_corners_avg_5",
                ],
            },
            "head_to_head": {
                "description": "Historical head-to-head record between the two clubs",
                "features": [
                    "h2h_meetings",
                    "h2h_home_win_rate",
                    "h2h_draw_rate",
                    "h2h_goal_diff_avg",
                ],
            },
            "context": {
                "description": "Competition and division context",
                "features": [
                    "division",
                ],
            },
            "market": {
                "description": "Bookmaker odds and fair overround-adjusted implied probabilities",
                "features": [
                    "market_odds_home",
                    "market_odds_draw",
                    "market_odds_away",
                    "market_prob_home",
                    "market_prob_draw",
                    "market_prob_away",
                    "market_overround",
                ],
            },
        },
    },
    "tennis": {
        "table_name": "hydrated_tennis",
        "task_type": "multiclass",
        "target_column": "outcome_label",
        "outcome_classes": ["home", "away"],
        "categorical_features": [
            "surface",
            "round",
            "tournament",
        ],
        "feature_groups": {
            "elo": {
                "description": "Overall and surface-specific (Hard/Clay/Grass) pre-match Elo ratings",
                "features": [
                    "home_elo",
                    "away_elo",
                    "elo_diff",
                    "home_surface_elo",
                    "away_surface_elo",
                    "surface_elo_diff",
                    "blended_elo_win_exp",
                ],
            },
            "form": {
                "description": "Rolling win rates, surface win rates, and rest days",
                "features": [
                    "home_rest_days",
                    "away_rest_days",
                    "rest_days_diff",
                    "home_matches_played",
                    "away_matches_played",
                    "home_win_rate_5",
                    "away_win_rate_5",
                    "home_win_rate_10",
                    "away_win_rate_10",
                    "home_surface_win_rate_10",
                    "away_surface_win_rate_10",
                ],
            },
            "serve_stats": {
                "description": "Strictly historical rolling aces, double faults, 1st-serve won %, and set differential",
                "features": [
                    "home_aces_avg_5",
                    "away_aces_avg_5",
                    "home_df_avg_5",
                    "away_df_avg_5",
                    "home_first_serve_won_avg_5",
                    "away_first_serve_won_avg_5",
                    "home_set_diff_avg_5",
                    "away_set_diff_avg_5",
                ],
            },
            "head_to_head": {
                "description": "Historical head-to-head record between the two players",
                "features": [
                    "h2h_meetings",
                    "h2h_home_win_rate",
                ],
            },
            "context": {
                "description": "Surface, tournament round, format, and pre-match ranking context",
                "features": [
                    "surface",
                    "round",
                    "tournament",
                    "best_of",
                    "home_ranking",
                    "away_ranking",
                    "ranking_diff",
                ],
            },
            "market": {
                "description": "Bookmaker 2-way decimal odds and fair overround-adjusted probabilities",
                "features": [
                    "market_odds_home",
                    "market_odds_away",
                    "market_prob_home",
                    "market_prob_away",
                    "market_overround",
                ],
            },
        },
    },
}


def get_sport_config(sport: str) -> dict[str, Any]:
    key = sport.strip().lower()
    if key not in SPORT_CONFIGS:
        supported = ", ".join(sorted(SPORT_CONFIGS.keys()))
        raise ValueError(f"Unsupported sport '{sport}'. Supported sports: {supported}")
    return SPORT_CONFIGS[key]


def get_sport_features(sport: str, enabled_groups: list[str] | None = None) -> list[str]:
    cfg = get_sport_config(sport)
    groups = enabled_groups if enabled_groups else list(cfg["feature_groups"].keys())
    invalid = set(groups) - set(cfg["feature_groups"].keys())
    if invalid:
        raise ValueError(f"Invalid feature groups for '{sport}': {sorted(invalid)}")
    seen: set[str] = set()
    ordered: list[str] = []
    for g in groups:
        for feat in cfg["feature_groups"][g]["features"]:
            if feat not in seen:
                seen.add(feat)
                ordered.append(feat)
    return ordered
