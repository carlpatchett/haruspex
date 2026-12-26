import json
from pathlib import Path

import duckdb
from haruspex_hydrator.cli import hydrate_directory
from haruspex_hydrator.store import load_state_snapshot


def _make_match(date_str: str, home: str, away: str, hg: int | None, ag: int | None) -> dict:
    completed = hg is not None and ag is not None
    win = None
    if completed:
        win = "home" if hg > ag else ("away" if ag > hg else "draw")
    return {
        "event_id": f"football:{date_str}:{home.lower()}:{home.lower()}_vs_{away.lower()}",
        "sport": "football",
        "competition": "E0",
        "venue": home,
        "date": date_str,
        "start_time": "15:00",
        "status": "completed" if completed else "scheduled",
        "outcome_mode": "match_3way",
        "possible_outcomes": ["home", "draw", "away"],
        "winning_outcome": win,
        "market_odds": {"home": 2.0, "draw": 3.4, "away": 3.8},
        "metadata": {"division": "E0"},
        "participants": [
            {
                "name": home,
                "role": "home",
                "slot": 1,
                "score": hg,
                "won": (win == "home") if completed else None,
                "pre_event_attributes": {"side": "home"},
                "post_event_stats": {"shots": 12, "shots_on_target": 5, "corners": 5} if completed else {},
            },
            {
                "name": away,
                "role": "away",
                "slot": 2,
                "score": ag,
                "won": (win == "away") if completed else None,
                "pre_event_attributes": {"side": "away"},
                "post_event_stats": {"shots": 8, "shots_on_target": 3, "corners": 4} if completed else {},
            },
        ],
    }


def _write_events(folder: Path, events: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for ev in events:
        slug = ev["event_id"].split(":")[-1]
        dest = folder / "football" / ev["date"] / ev["venue"] / f"{slug}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(ev), encoding="utf-8")


def test_quarantines_malformed_and_schema_invalid_events_and_logs_rejected_count(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    q_dir = tmp_path / "quarantine"
    db_path = tmp_path / "haruspex.duckdb"

    valid = [
        _make_match("2024-08-17", "Arsenal", "Wolves", 2, 0),
        _make_match("2024-08-24", "Chelsea", "Fulham", 1, 1),
        _make_match("2024-08-31", "Liverpool", "Everton", 3, 1),
    ]
    _write_events(raw_dir, valid)
    (raw_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
    (raw_dir / "invalid_schema.json").write_text(json.dumps({"sport": "football"}), encoding="utf-8")

    counts = hydrate_directory(
        input_dir=str(raw_dir),
        output_dir=str(tmp_path / "hydrated"),
        duckdb_path=str(db_path),
        sport="football",
        mode="duckdb",
        quarantine_dir=str(q_dir),
    )
    assert counts["football"] == 3

    quarantined = list(q_dir.glob("*.quarantine.json"))
    assert len(quarantined) == 2
    for qf in quarantined:
        payload = json.loads(qf.read_text(encoding="utf-8"))
        assert "reason" in payload and "source_file" in payload

    con = duckdb.connect(str(db_path), read_only=True)
    rej = con.execute("SELECT rejected_events FROM pipeline_runs WHERE stage = 'hydrate'").fetchone()
    con.close()
    assert rej is not None and rej[0] == 2


def test_incremental_hydration_is_idempotent_and_settles_previously_scheduled_events(tmp_path: Path):
    batch1_dir = tmp_path / "batch1"
    batch2_dir = tmp_path / "batch2"
    db_path = tmp_path / "haruspex.duckdb"

    m1 = _make_match("2024-08-17", "Arsenal", "Wolves", 2, 0)
    m2 = _make_match("2024-08-24", "Wolves", "Chelsea", 0, 2)
    m3 = _make_match("2024-08-31", "Chelsea", "Arsenal", 1, 1)
    m4 = _make_match("2024-09-07", "Arsenal", "Chelsea", 3, 1)
    m5_sched = _make_match("2024-09-14", "Arsenal", "Wolves", None, None)
    _write_events(batch1_dir, [m1, m2, m3, m4, m5_sched])

    # Run 1 (incremental initial load)
    hydrate_directory(str(batch1_dir), str(tmp_path / "h1"), str(db_path), sport="football", mode="duckdb", incremental=True)
    state_1 = load_state_snapshot(str(db_path), "football")
    assert state_1 is not None
    elo_after_run1 = dict(state_1.elo)

    # Run 2 (retry identical Batch 1 -> MUST be exactly-once idempotent, zero Elo double-counting!)
    hydrate_directory(str(batch1_dir), str(tmp_path / "h1"), str(db_path), sport="football", mode="duckdb", incremental=True)
    state_retry = load_state_snapshot(str(db_path), "football")
    assert state_retry is not None
    assert state_retry.elo == elo_after_run1

    con = duckdb.connect(str(db_path), read_only=True)
    snap1 = con.execute("SELECT completed_events FROM hydration_state_snapshots WHERE sport = 'football'").fetchone()
    con.close()
    assert snap1 is not None and snap1[0] == 4

    # Run 3 (delta Batch 2: M5 now settled 2-0 + new scheduled M6)
    m5_settled = _make_match("2024-09-14", "Arsenal", "Wolves", 2, 0)
    m6_sched = _make_match("2024-09-21", "Arsenal", "Chelsea", None, None)
    _write_events(batch2_dir, [m5_settled, m6_sched])

    hydrate_directory(str(batch2_dir), str(tmp_path / "h2"), str(db_path), sport="football", mode="duckdb", incremental=True)
    state_2 = load_state_snapshot(str(db_path), "football")
    assert state_2 is not None
    assert state_2.elo["arsenal"] > elo_after_run1["arsenal"]

    con = duckdb.connect(str(db_path), read_only=True)
    snap2 = con.execute("SELECT completed_events FROM hydration_state_snapshots WHERE sport = 'football'").fetchone()
    m5_row = con.execute(
        "SELECT status, outcome_label FROM hydrated_football WHERE event_id = ?",
        [m5_settled["event_id"]],
    ).fetchone()
    m6_row = con.execute(
        "SELECT status, home_matches_played, home_elo FROM hydrated_football WHERE event_id = ?",
        [m6_sched["event_id"]],
    ).fetchone()
    con.close()

    assert snap2 is not None and snap2[0] == 5
    assert m5_row == ("completed", 0)
    assert m6_row is not None
    assert m6_row[0] == "scheduled"
    assert m6_row[1] == 4  # Arsenal played 4 prior completed matches (m1, m3, m4, m5)
    assert m6_row[2] == round(state_2.elo["arsenal"], 4)
