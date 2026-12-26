import json
import shutil
from pathlib import Path

import duckdb
from haruspex_hydrator.cli import hydrate_directory
from haruspex_hydrator.store import load_state_snapshot
from haruspex_predictor.engine import run_prediction_pipeline
from haruspex_trainer.pipeline import train_model


def _write_football_fixture(raw_dir: Path, events: list[dict]) -> None:
    for ev in events:
        dest = raw_dir / "football" / ev["date"] / ev["venue"] / f"{ev['event_id'].split(':')[-1]}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(ev), encoding="utf-8")


def _sample_football_events() -> list[dict]:
    teams = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Newcastle", "Aston Villa"]
    events = []
    # 30 completed matches across 10 dates + 2 scheduled matches on day 11
    for week in range(1, 11):
        date_str = f"2024-09-{week:02d}"
        for pair_idx in range(3):
            h = teams[(pair_idx * 2 + week) % len(teams)]
            a = teams[(pair_idx * 2 + 1 + week) % len(teams)]
            hg = 2 if (week + pair_idx) % 3 == 0 else (1 if (week + pair_idx) % 3 == 1 else 0)
            ag = 0 if hg == 2 else (1 if hg == 1 else 2)
            win = "home" if hg > ag else ("away" if ag > hg else "draw")
            events.append(
                {
                    "event_id": f"football:{date_str}:{h.lower()}:{h.lower()}_vs_{a.lower()}",
                    "sport": "football",
                    "competition": "E0",
                    "venue": h,
                    "date": date_str,
                    "start_time": "15:00",
                    "status": "completed",
                    "outcome_mode": "match_3way",
                    "possible_outcomes": ["home", "draw", "away"],
                    "winning_outcome": win,
                    "market_odds": {"home": 2.1, "draw": 3.4, "away": 3.6},
                    "metadata": {"division": "E0"},
                    "participants": [
                        {
                            "name": h,
                            "role": "home",
                            "slot": 1,
                            "score": hg,
                            "won": win == "home",
                            "pre_event_attributes": {"side": "home"},
                            "post_event_stats": {"shots": 14, "shots_on_target": 5, "corners": 6},
                        },
                        {
                            "name": a,
                            "role": "away",
                            "slot": 2,
                            "score": ag,
                            "won": win == "away",
                            "pre_event_attributes": {"side": "away"},
                            "post_event_stats": {"shots": 9, "shots_on_target": 3, "corners": 4},
                        },
                    ],
                }
            )
    for pair_idx in range(2):
        h = teams[pair_idx * 2]
        a = teams[pair_idx * 2 + 1]
        events.append(
            {
                "event_id": f"football:2024-09-15:{h.lower()}:{h.lower()}_vs_{a.lower()}",
                "sport": "football",
                "competition": "E0",
                "venue": h,
                "date": "2024-09-15",
                "start_time": "15:00",
                "status": "scheduled",
                "outcome_mode": "match_3way",
                "possible_outcomes": ["home", "draw", "away"],
                "winning_outcome": None,
                "market_odds": {"home": 1.9, "draw": 3.5, "away": 4.2},
                "metadata": {"division": "E0"},
                "participants": [
                    {"name": h, "role": "home", "slot": 1, "pre_event_attributes": {"side": "home"}, "post_event_stats": {}},
                    {"name": a, "role": "away", "slot": 2, "pre_event_attributes": {"side": "away"}, "post_event_stats": {}},
                ],
            }
        )
    return events


def test_hydrator_persists_state_snapshot_and_pipeline_lineage(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    hyd_dir = tmp_path / "hydrated"
    db_path = tmp_path / "haruspex.duckdb"
    _write_football_fixture(raw_dir, _sample_football_events())

    counts = hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="football", mode="duckdb")
    assert counts["football"] == 32

    con = duckdb.connect(str(db_path), read_only=True)
    snap = con.execute(
        "SELECT sport, last_completed_date, completed_events, octet_length(state_pickle) FROM hydration_state_snapshots WHERE sport = 'football'"
    ).fetchone()
    runs = con.execute(
        "SELECT stage, sport, rows_written, completed_events, scheduled_events, duration_ms FROM pipeline_runs WHERE sport = 'football'"
    ).fetchall()
    con.close()

    assert snap is not None
    assert snap[0] == "football"
    assert snap[1] == "2024-09-10"
    assert snap[2] == 30
    assert snap[3] > 0
    assert len(runs) == 1
    assert runs[0][0] == "hydrate"
    assert runs[0][2] == 32
    assert runs[0][3] == 30
    assert runs[0][4] == 2
    assert runs[0][5] >= 0.0

    state = load_state_snapshot(str(db_path), "football")
    assert state is not None
    assert "arsenal" in state.elo


def test_predictor_scores_directly_from_duckdb_without_raw_json_dir(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    hyd_dir = tmp_path / "hydrated"
    db_path = tmp_path / "haruspex.duckdb"
    model_dir = tmp_path / "models"
    pred_path = tmp_path / "pred_from_duckdb.json"
    _write_football_fixture(raw_dir, _sample_football_events())

    hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="football", mode="duckdb")
    res = train_model("football", "catboost", str(db_path), str(model_dir), n_splits=3, seed=42)

    # Delete raw JSON completely to prove predictor reads directly from DuckDB!
    shutil.rmtree(raw_dir)
    assert not raw_dir.exists()

    payload = run_prediction_pipeline(
        model_paths=[res["model_path"]],
        input_dir=None,
        duckdb_path=str(db_path),
        output_path=str(pred_path),
        status_filter="scheduled",
    )
    assert len(payload["events"]) == 2
    for ev in payload["events"]:
        assert abs(sum(o["probability_pct"] for o in ev["outcomes"]) - 100.0) < 0.05


def test_predictor_hydrates_new_upcoming_events_from_duckdb_state_snapshot(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    hyd_dir = tmp_path / "hydrated"
    db_path = tmp_path / "haruspex.duckdb"
    model_dir = tmp_path / "models"
    new_upcoming = tmp_path / "brand_new_upcoming"
    pred_path = tmp_path / "pred_from_snapshot.json"
    _write_football_fixture(raw_dir, _sample_football_events())

    hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="football", mode="duckdb")
    res = train_model("football", "random_forest", str(db_path), str(model_dir), n_splits=3, seed=42)

    # Remove all historical raw JSON; provide ONLY a single brand-new upcoming fixture
    shutil.rmtree(raw_dir)
    fresh_match = {
        "event_id": "football:2024-09-22:liverpool:liverpool_vs_arsenal",
        "sport": "football",
        "competition": "E0",
        "venue": "Liverpool",
        "date": "2024-09-22",
        "start_time": "16:30",
        "status": "scheduled",
        "outcome_mode": "match_3way",
        "possible_outcomes": ["home", "draw", "away"],
        "winning_outcome": None,
        "market_odds": {"home": 2.0, "draw": 3.5, "away": 3.8},
        "metadata": {"division": "E0"},
        "participants": [
            {"name": "Liverpool", "role": "home", "slot": 1, "pre_event_attributes": {"side": "home"}, "post_event_stats": {}},
            {"name": "Arsenal", "role": "away", "slot": 2, "pre_event_attributes": {"side": "away"}, "post_event_stats": {}},
        ],
    }
    _write_football_fixture(new_upcoming, [fresh_match])

    payload = run_prediction_pipeline(
        model_paths=[res["model_path"]],
        input_dir=str(new_upcoming),
        duckdb_path=str(db_path),
        output_path=str(pred_path),
        status_filter="scheduled",
    )
    assert len(payload["events"]) == 1
    assert payload["events"][0]["event_id"] == fresh_match["event_id"]
    assert abs(sum(o["probability_pct"] for o in payload["events"][0]["outcomes"]) - 100.0) < 0.05
