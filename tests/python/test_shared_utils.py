import pytest

from haruspex_shared.models import normalize_raw_event, validate_event_dict
from haruspex_shared.utils import (
    extract_classgrade_num,
    extract_prize_money,
    parse_distance_beaten,
    parse_race_distance,
    parse_weight,
    sp_to_decimal,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("5/2", 3.5),
        ("11/4F", 3.75),
        ("6/4jf", 2.5),
        ("2/1cf", 3.0),
        ("evens", 2.0),
        ("evs", 2.0),
        ("EVS", 2.0),
        ("evsf", 2.0),
        ("3.25", 3.25),
        ("", None),
        (None, None),
        ("0/0", None),
    ],
)
def test_sp_to_decimal_handles_qualifiers_and_evens(raw, expected):
    assert sp_to_decimal(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("£25,000", 25000),
        ("34753", 34753),
        ("£100,000 total", 100000),
        (None, -1),
        ("", -1),
    ],
)
def test_extract_prize_money_supports_currency_and_plain_digits(raw, expected):
    assert extract_prize_money(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Class 2", 2),
        ("Class 4 Handicap", 4),
        ("Group 1", 1),
        ("Grade 2", 2),
        ("Listed", 1),
        (None, -1),
    ],
)
def test_extract_classgrade_num(raw, expected):
    assert extract_classgrade_num(raw) == expected


def test_parse_weight_and_distance():
    assert parse_weight("9-2") == 128
    assert parse_weight(None) is None
    assert parse_race_distance("1m 2f") == 10
    assert parse_distance_beaten("2 1/2") == 2.5
    assert parse_distance_beaten("nk") == 0.1


def test_normalize_raw_event_converts_legacy_race_json():
    legacy = {
        "Track": "Ascot",
        "Date": "2025-11-01",
        "RaceTime": "14:00",
        "Distance": "1m 2f",
        "Going": "Good",
        "ClassGrade": "Class 2",
        "PrizeMoney": "£25,000",
        "Runners": [
            {
                "Name": "Northern Echo",
                "Draw": 1,
                "Age": 4,
                "Weight": "9-4",
                "OfficialRating": "95",
                "Jockey": "A. Vance",
                "Trainer": "E. Beaumont",
                "SP": "5/2",
                "Result": "1",
                "Winner": True,
                "Notes": "Made all, ran on well",
                "SectionalTimesByLabel": {"Start-5f": 13.8, "5f-Finish": 48.2},
            },
            {
                "Name": "Silver Gale",
                "Draw": 2,
                "Age": 5,
                "Weight": "9-2",
                "OfficialRating": "92",
                "Jockey": "L. Mercer",
                "Trainer": "H. Prescott",
                "SP": "3/1",
                "Result": "2",
                "Winner": False,
                "DistanceBeaten": "2",
                "Notes": "Tracked leaders",
            },
        ],
    }

    normalized = normalize_raw_event(legacy)
    validate_event_dict(normalized)
    assert normalized["sport"] == "horse_racing"
    assert normalized["venue"] == "Ascot"
    assert normalized["winning_outcome"] == "Northern Echo"
    assert normalized["metadata"]["going"] == "Good"
    assert "notes" not in normalized["participants"][0]["pre_event_attributes"]
    assert normalized["participants"][0]["post_event_stats"]["notes"] == "Made all, ran on well"
