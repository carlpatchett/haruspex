"""
Horse Racing Shared Library

Shared utilities, features, and data models for the Haruspex horse racing platform.
"""

__version__ = "0.1.0"

from .features import feature_cols
from .utils import (
    parse_date,
    normalize,
    sp_to_decimal,
    parse_distance_beaten,
    parse_weight,
    extract_classgrade_num,
    extract_prize_money,
    parse_race_distance,
    safe_float,
    safe_int
)

__all__ = [
    "feature_cols",
    "parse_date",
    "normalize",
    "sp_to_decimal",
    "parse_distance_beaten",
    "parse_weight",
    "extract_classgrade_num",
    "extract_prize_money",
    "parse_race_distance",
    "safe_float",
    "safe_int",
]

