"""Haruspex Shared Multi-Sport Library."""

__version__ = "0.2.0"

from .features import SPORT_CONFIGS, get_sport_config
from .models import (
    make_row_id,
    normalize_raw_event,
    validate_backtest_dict,
    validate_event_dict,
    validate_hydrated_dict,
    validate_prediction_dict,
)
from .utils import (
    extract_classgrade_num,
    extract_prize_money,
    normalize,
    parse_date,
    parse_distance_beaten,
    parse_race_distance,
    parse_section_label,
    parse_weight,
    safe_bool,
    safe_float,
    safe_int,
    sp_to_decimal,
)

__all__ = [
    "SPORT_CONFIGS",
    "get_sport_config",
    "make_row_id",
    "normalize_raw_event",
    "validate_backtest_dict",
    "validate_event_dict",
    "validate_hydrated_dict",
    "validate_prediction_dict",
    "extract_classgrade_num",
    "extract_prize_money",
    "normalize",
    "parse_date",
    "parse_distance_beaten",
    "parse_race_distance",
    "parse_section_label",
    "parse_weight",
    "safe_bool",
    "safe_float",
    "safe_int",
    "sp_to_decimal",
]
