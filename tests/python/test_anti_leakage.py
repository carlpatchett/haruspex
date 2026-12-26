import copy

from haruspex_shared.hydration.engine import HydrationEngine


def _make_race(date_str: str, class_grade: str, winner_idx: int, notes_list: list[str], sectionals_list: list[dict], status: str = "completed"):
    horses = ["Alpha Star", "Beta Wind", "Gamma Crest"]
    jockeys = ["A. Vance", "L. Mercer", "C. Holloway"]
    trainers = ["E. Beaumont", "H. Prescott", "S. Langford"]
    participants = []
    for i, name in enumerate(horses):
        is_winner = i == winner_idx
        rank = 1 if is_winner else (2 if i == (winner_idx + 1) % 3 else 3)
        post_stats = {}
        if status == "completed":
            post_stats = {
                "distance_beaten": None if is_winner else f"{rank}.0",
                "notes": notes_list[i],
                "sectional_times": sectionals_list[i],
            }
        participants.append(
            {
                "name": name,
                "role": "runner",
                "slot": i + 1,
                "market_odds_raw": f"{i + 2}/1",
                "market_odds_decimal": float(i + 3),
                "connections": {"jockey": jockeys[i], "trainer": trainers[i]},
                "pre_event_attributes": {
                    "age": 4 + i,
                    "weight": f"9-{i * 2}",
                    "official_rating": str(95 - i * 3),
                    "form": "1-2-3",
                    "gear": "Blinkers" if i == 0 else None,
                    "claim": 0,
                },
                "outcome_rank": rank if status == "completed" else None,
                "outcome_status": str(rank) if status == "completed" else None,
                "won": is_winner if status == "completed" else None,
                "score": None,
                "post_event_stats": post_stats,
            }
        )

    return {
        "event_id": f"horse_racing:{date_str}:ascot:14:00",
        "sport": "horse_racing",
        "competition": "UK Flat",
        "season": "2025",
        "venue": "Ascot",
        "date": date_str,
        "start_time": "14:00",
        "status": status,
        "outcome_mode": "participant_win",
        "possible_outcomes": horses,
        "winning_outcome": horses[winner_idx] if status == "completed" else None,
        "market_odds": {h: float(i + 3) for i, h in enumerate(horses)},
        "metadata": {
            "distance": "1m 2f",
            "going": "Good",
            "class_grade": class_grade,
            "race_type": "Handicap",
            "prize_money": "£25,000",
        },
        "participants": participants,
    }


def test_horse_racing_hydration_is_leak_free_and_fixes_historical_metadata():
    sec_a = {"Start-5f": 13.5, "5f-3f": 22.8, "3f-Finish": 34.5}
    sec_b = {"Start-5f": 14.0, "5f-3f": 23.2, "3f-Finish": 35.1}
    e1 = _make_race("2025-10-01", "Class 2", 0, ["Made all, led", "Tracked leaders", "Held up"], [sec_a, sec_b, sec_b])
    e2 = _make_race("2025-10-10", "Class 2", 1, ["Hampered 2f out, checked", "Ran on well, led", "Towards rear"], [sec_b, sec_a, sec_b])
    e3 = _make_race("2025-10-20", "Class 3", 0, ["Smooth, clear run", "Prominent", "Stayed on"], [sec_a, sec_b, sec_b])

    engine = HydrationEngine("horse_racing")
    baseline = engine.hydrate_events([e1, e2, e3])

    # Mutate Date 2's post-event outcome, notes, and sectionals drastically
    e2_mut = copy.deepcopy(e2)
    e2_mut["winning_outcome"] = "Gamma Crest"
    for p in e2_mut["participants"]:
        p["won"] = p["name"] == "Gamma Crest"
        p["outcome_rank"] = 1 if p["won"] else 3
        p["post_event_stats"]["notes"] = "Made all, hampered, raced wide, finished well"
        p["post_event_stats"]["sectional_times"] = {"Start-5f": 99.9, "5f-Finish": 1.1}

    mutated = HydrationEngine("horse_racing").hydrate_events([e1, e2_mut, e3])

    # Date 2's pre-event features MUST be bit-for-bit identical despite mutating Date 2's outcome/post_event_stats
    base_d2 = {r["selection"]: r["features"] for r in baseline[1]["rows"]}
    mut_d2 = {r["selection"]: r["features"] for r in mutated[1]["rows"]}
    assert base_d2 == mut_d2

    # Date 3's features MUST reflect strictly prior runs (Date 1 & Date 2) — proving dead features are fixed!
    d3_alpha = next(r["features"] for r in baseline[2]["rows"] if r["selection"] == "Alpha Star")
    assert d3_alpha["course_winner"] == 1
    assert d3_alpha["distance_winner"] == 1
    assert d3_alpha["going_winner"] == 1
    assert d3_alpha["class_grade_num"] == 3
    assert d3_alpha["prize_money_num"] == 25000
    assert d3_alpha["class_change"] == 1  # Class 2 -> Class 3 (down in class)
    assert d3_alpha["sectional_avg_speed"] is not None and d3_alpha["sectional_avg_speed"] > 0
    assert d3_alpha["run_style_front_runner"] == 1
    assert d3_alpha["troubled_trip"] == 1  # From Date 2's "Hampered 2f out, checked"


def _make_football_match(date_str: str, home: str, away: str, hg: int | None, ag: int | None, shots_h: int = 12, shots_a: int = 8):
    completed = hg is not None and ag is not None
    winning = None
    if completed:
        winning = "home" if hg > ag else ("away" if ag > hg else "draw")
    return {
        "event_id": f"football:{date_str}:{home.lower()}:{home.lower()}_vs_{away.lower()}",
        "sport": "football",
        "competition": "E0",
        "season": "2024-25",
        "venue": home,
        "date": date_str,
        "start_time": "15:00",
        "status": "completed" if completed else "scheduled",
        "outcome_mode": "match_3way",
        "possible_outcomes": ["home", "draw", "away"],
        "winning_outcome": winning,
        "market_odds": {"home": 1.8, "draw": 3.6, "away": 4.5},
        "metadata": {"division": "E0"},
        "participants": [
            {
                "name": home,
                "role": "home",
                "slot": 1,
                "score": hg,
                "won": (winning == "home") if completed else None,
                "pre_event_attributes": {"side": "home"},
                "post_event_stats": {"shots": shots_h, "shots_on_target": max(1, shots_h // 2), "corners": 6} if completed else {},
            },
            {
                "name": away,
                "role": "away",
                "slot": 2,
                "score": ag,
                "won": (winning == "away") if completed else None,
                "pre_event_attributes": {"side": "away"},
                "post_event_stats": {"shots": shots_a, "shots_on_target": max(1, shots_a // 2), "corners": 4} if completed else {},
            },
        ],
    }


def test_football_hydration_is_leak_free_and_ignores_scheduled_in_history():
    m1 = _make_football_match("2024-08-17", "Arsenal", "Wolves", 3, 0, shots_h=18, shots_a=4)
    m2 = _make_football_match("2024-08-24", "Wolves", "Arsenal", 0, 2, shots_h=6, shots_a=14)
    m3 = _make_football_match("2024-09-01", "Arsenal", "Wolves", 1, 1, shots_h=10, shots_a=10)
    m4_sched = _make_football_match("2024-09-08", "Arsenal", "Wolves", None, None)
    m5_after = _make_football_match("2024-09-15", "Arsenal", "Wolves", 2, 1)

    baseline = HydrationEngine("football").hydrate_events([m1, m2, m3, m4_sched, m5_after])

    # Mutate m3 score & shots drastically
    m3_mut = copy.deepcopy(m3)
    m3_mut["winning_outcome"] = "away"
    m3_mut["participants"][0]["score"] = 0
    m3_mut["participants"][1]["score"] = 7
    m3_mut["participants"][0]["post_event_stats"]["shots"] = 1
    m3_mut["participants"][1]["post_event_stats"]["shots"] = 30

    mutated = HydrationEngine("football").hydrate_events([m1, m2, m3_mut, m4_sched, m5_after])

    # Match 3 pre-match features MUST be identical
    assert baseline[2]["rows"][0]["features"] == mutated[2]["rows"][0]["features"]
    # Match 4 (after m3) MUST reflect the mutated m3 Elo / goals difference
    assert baseline[3]["rows"][0]["features"]["home_elo"] != mutated[3]["rows"][0]["features"]["home_elo"]
    # Scheduled Match 4 MUST NOT alter match count or Elo seen by Match 5
    f4 = baseline[3]["rows"][0]["features"]
    f5 = baseline[4]["rows"][0]["features"]
    assert f4["home_matches_played"] == 3
    assert f5["home_matches_played"] == 3
    assert f4["home_elo"] == f5["home_elo"]


def _make_tennis_match(
    date: str,
    p1: str,
    p2: str,
    surface: str,
    sets1: int | None,
    sets2: int | None,
    aces1: int = 8,
    aces2: int = 5,
) -> dict:
    completed = sets1 is not None and sets2 is not None
    winning = ("home" if sets1 > sets2 else "away") if completed else None  # type: ignore[operator]
    return {
        "event_id": f"tennis:{date}:tour:{p1.lower().replace(' ', '_')}_vs_{p2.lower().replace(' ', '_')}",
        "sport": "tennis",
        "competition": "ATP Tour",
        "venue": "ATP Tour",
        "date": date,
        "start_time": "14:00",
        "status": "completed" if completed else "scheduled",
        "outcome_mode": "match_2way",
        "possible_outcomes": ["home", "away"],
        "winning_outcome": winning,
        "market_odds": {"home": 1.65, "away": 2.30},
        "metadata": {"surface": surface, "round": "QF", "best_of": "3"},
        "participants": [
            {
                "name": p1,
                "role": "home",
                "slot": 1,
                "score": sets1,
                "won": (winning == "home") if completed else None,
                "pre_event_attributes": {"side": "home", "ranking": 2},
                "post_event_stats": {"aces": aces1, "double_faults": 2, "first_serve_won_pct": 76.0} if completed else {},
            },
            {
                "name": p2,
                "role": "away",
                "slot": 2,
                "score": sets2,
                "won": (winning == "away") if completed else None,
                "pre_event_attributes": {"side": "away", "ranking": 5},
                "post_event_stats": {"aces": aces2, "double_faults": 3, "first_serve_won_pct": 71.0} if completed else {},
            },
        ],
    }


def test_tennis_hydration_is_leak_free_and_tracks_surface_elo():
    m1 = _make_tennis_match("2025-04-10", "Carlos Alcaraz", "Jannik Sinner", "Clay", 2, 0, aces1=9, aces2=4)
    m2 = _make_tennis_match("2025-05-15", "Carlos Alcaraz", "Jannik Sinner", "Clay", 2, 1, aces1=12, aces2=7)
    m3_hard = _make_tennis_match("2025-08-20", "Carlos Alcaraz", "Jannik Sinner", "Hard", 0, 2, aces1=5, aces2=15)
    m4_sched = _make_tennis_match("2025-11-12", "Carlos Alcaraz", "Jannik Sinner", "Hard", None, None)

    baseline = HydrationEngine("tennis").hydrate_events([m1, m2, m3_hard, m4_sched])

    # Mutating m2 outcomes & aces must NOT affect m2's pre-match features
    m2_mut = copy.deepcopy(m2)
    m2_mut["winning_outcome"] = "away"
    m2_mut["participants"][0]["score"] = 0
    m2_mut["participants"][1]["score"] = 2
    m2_mut["participants"][0]["post_event_stats"]["aces"] = 40
    mutated = HydrationEngine("tennis").hydrate_events([m1, m2_mut, m3_hard, m4_sched])

    assert baseline[1]["rows"][0]["features"] == mutated[1]["rows"][0]["features"]
    # Clay Elo increased for Alcaraz after m1, while Hard Elo remained at initial 1500 before m3_hard
    assert baseline[1]["rows"][0]["features"]["home_surface_elo"] > 1500.0
    assert baseline[2]["rows"][0]["features"]["home_surface_elo"] == 1500.0
    # After m3_hard loss on Hard, Alcaraz's Hard Elo drops below 1500 on m4_sched
    assert baseline[3]["rows"][0]["features"]["home_surface_elo"] < 1500.0
