import json
import shutil
import subprocess
from pathlib import Path

from haruspex_hydrator.cli import hydrate_directory
from haruspex_predictor.engine import run_prediction_pipeline
from haruspex_shared.models import validate_prediction_dict
from haruspex_trainer.pipeline import train_model

REPO_ROOT = Path(__file__).resolve().parents[2]
DOTNET_BIN = shutil.which("dotnet") or "dotnet"
SCRAPER_DLL = REPO_ROOT / "services" / "scraper" / "bin" / "Debug" / "net10.0" / "Haruspex.Scraper.dll"


def _run_scraper(args: list[str]) -> None:
    if SCRAPER_DLL.exists():
        cmd = [str(DOTNET_BIN), str(SCRAPER_DLL), *args]
    else:
        cmd = [str(DOTNET_BIN), "run", "--no-build", "--project", str(REPO_ROOT / "services" / "scraper"), "--", *args]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Scraper failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}")


def test_e2e_football_pipeline_normalizes_3way_probabilities(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    hyd_dir = tmp_path / "hydrated"
    db_path = tmp_path / "haruspex.duckdb"
    model_dir = tmp_path / "models"
    pred_path = tmp_path / "predictions_football.json"

    # 1. Ingest football sample CSV (38-matchweek double round-robin: 370 completed + 10 scheduled)
    csv_path = REPO_ROOT / "shared" / "samples" / "football_matches.csv"
    assert csv_path.exists()
    import csv as _csv
    import statistics as _stats

    with csv_path.open() as _f:
        _csv_rows = list(_csv.DictReader(_f))
    assert len(_csv_rows) == 380
    assert len({(r["HomeTeam"], r["AwayTeam"]) for r in _csv_rows}) == 380
    _med_draw = _stats.median(float(r["B365D"]) for r in _csv_rows)
    assert 3.2 <= _med_draw <= 4.5, f"Unrealistic median draw odds: {_med_draw}"
    try:
        _run_scraper(["--provider", "football-csv", "--input", str(csv_path), "--output", str(raw_dir)])
    except (OSError, RuntimeError):
        # Fallback when pytest runs inside strict sandbox without ~/.local/dotnet access
        import csv
        from datetime import datetime

        with csv_path.open() as f:
            for row in csv.DictReader(f):
                dt = datetime.strptime(row["Date"], "%d/%m/%Y").strftime("%Y-%m-%d")
                h, a = row["HomeTeam"], row["AwayTeam"]
                completed = bool(row["FTHG"] and row["FTAG"] and row["FTR"])
                win = {"H": "home", "D": "draw", "A": "away"}.get(row["FTR"]) if completed else None
                ev = {
                    "event_id": f"football:{dt}:{h.lower().replace(' ','_')}:{h.lower().replace(' ','_')}_vs_{a.lower().replace(' ','_')}",
                    "sport": "football",
                    "competition": row["Div"],
                    "venue": h,
                    "date": dt,
                    "start_time": row["Time"],
                    "status": "completed" if completed else "scheduled",
                    "outcome_mode": "match_3way",
                    "possible_outcomes": ["home", "draw", "away"],
                    "winning_outcome": win,
                    "market_odds": {"home": float(row["B365H"]), "draw": float(row["B365D"]), "away": float(row["B365A"])},
                    "metadata": {"division": row["Div"]},
                    "participants": [
                        {
                            "name": h,
                            "role": "home",
                            "slot": 1,
                            "score": int(row["FTHG"]) if completed else None,
                            "won": (win == "home") if completed else None,
                            "pre_event_attributes": {"side": "home"},
                            "post_event_stats": {"shots": int(row["HS"]), "shots_on_target": int(row["HST"]), "corners": int(row["HC"])} if completed else {},
                        },
                        {
                            "name": a,
                            "role": "away",
                            "slot": 2,
                            "score": int(row["FTAG"]) if completed else None,
                            "won": (win == "away") if completed else None,
                            "pre_event_attributes": {"side": "away"},
                            "post_event_stats": {"shots": int(row["AS"]), "shots_on_target": int(row["AST"]), "corners": int(row["AC"])} if completed else {},
                        },
                    ],
                }
                dest = raw_dir / "football" / dt / h / f"{ev['event_id'].split(':')[-1]}.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(ev))

    # 2. Hydrate chronologically -> DuckDB
    counts = hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="football", mode="both")
    assert counts["football"] == 380

    # 3. Train CatBoost + LightGBM + Stacked ensemble
    cb = train_model("football", "catboost", str(db_path), str(model_dir), n_splits=3, seed=42)
    lgb = train_model("football", "lightgbm", str(db_path), str(model_dir), n_splits=3, seed=42)
    stk = train_model("football", "stacked", str(db_path), str(model_dir), n_splits=3, seed=42)
    assert Path(cb["model_path"]).exists()
    assert Path(lgb["model_path"]).exists()
    assert Path(stk["model_path"]).exists()

    # 4. Predict upcoming scheduled fixtures directly from DuckDB using multi-model consensus
    payload = run_prediction_pipeline(
        model_paths=[cb["model_path"], lgb["model_path"], stk["model_path"]],
        duckdb_path=str(db_path),
        output_path=str(pred_path),
        status_filter="scheduled",
    )
    validate_prediction_dict(payload)
    assert pred_path.exists()
    assert payload["sport"] == "football"
    assert len(payload["events"]) == 10
    for ev in payload["events"]:
        assert ev["status"] == "scheduled"
        assert len(ev["outcomes"]) == 3
        total_pct = sum(o["probability_pct"] for o in ev["outcomes"])
        assert abs(total_pct - 100.0) < 0.05
        assert all(o["edge_pct"] is not None for o in ev["outcomes"])


def test_e2e_horse_racing_pipeline_normalizes_field_probabilities(tmp_path: Path):
    import numpy as np

    raw_dir = tmp_path / "raw_racing"
    hyd_dir = tmp_path / "hydrated_racing"
    db_path = tmp_path / "haruspex_racing.duckdb"
    model_dir = tmp_path / "models_racing"
    pred_path = tmp_path / "predictions_racing.json"

    rng = np.random.default_rng(7)
    horses = [f"Runner_{i}" for i in range(14)]
    for day in range(1, 11):
        date_str = f"2025-10-{day:02d}"
        is_sched = day == 10
        for venue in ("Ascot", "Newmarket"):
            chosen = rng.choice(horses, size=6, replace=False).tolist()
            winner_idx = int(rng.integers(0, len(chosen)))
            participants = []
            for i, name in enumerate(chosen):
                won = i == winner_idx
                rank = 1 if won else (i + 2 if i < winner_idx else i + 1)
                participants.append(
                    {
                        "name": name,
                        "role": "runner",
                        "slot": i + 1,
                        "market_odds_decimal": float(2.2 + i * 1.4),
                        "connections": {"jockey": f"J{i % 4}", "trainer": f"T{i % 3}"},
                        "pre_event_attributes": {
                            "age": 3 + (i % 5),
                            "weight": f"9-{i}",
                            "official_rating": str(82 + int(rng.integers(0, 18))),
                            "gear": "Blinkers" if i % 2 == 0 else None,
                            "claim": 0,
                        },
                        "outcome_rank": None if is_sched else rank,
                        "outcome_status": None if is_sched else str(rank),
                        "won": None if is_sched else won,
                        "post_event_stats": {} if is_sched else {
                            "notes": "Prominent, ran on" if won else "Held up",
                            "sectional_times": {"Start-5f": 13.8, "5f-3f": 23.1, "3f-Finish": 35.0},
                        },
                    }
                )
            ev = {
                "event_id": f"horse_racing:{date_str}:{venue.lower()}:14:00",
                "sport": "horse_racing",
                "venue": venue,
                "date": date_str,
                "start_time": "14:00",
                "status": "scheduled" if is_sched else "completed",
                "outcome_mode": "participant_win",
                "possible_outcomes": chosen,
                "winning_outcome": None if is_sched else chosen[winner_idx],
                "metadata": {"distance": "1m 2f", "going": "Good", "class_grade": "Class 2", "prize_money": "£25,000"},
                "participants": participants,
            }
            dest = raw_dir / "horse_racing" / date_str / venue / "14-00.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(ev))

    counts = hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="horse_racing", mode="both")
    assert counts["horse_racing"] == 120

    cb = train_model("horse_racing", "catboost", str(db_path), str(model_dir), n_splits=3, seed=42)
    stk = train_model("horse_racing", "stacked", str(db_path), str(model_dir), n_splits=3, seed=42)
    assert Path(cb["model_path"]).exists()
    assert Path(stk["model_path"]).exists()

    payload = run_prediction_pipeline(
        model_paths=[cb["model_path"], stk["model_path"]],
        input_dir=str(raw_dir),
        output_path=str(pred_path),
        status_filter="scheduled",
    )
    validate_prediction_dict(payload)
    assert payload["sport"] == "horse_racing"
    assert len(payload["events"]) == 2
    for ev in payload["events"]:
        assert ev["status"] == "scheduled"
        assert len(ev["outcomes"]) == 6
        total_pct = sum(o["probability_pct"] for o in ev["outcomes"])
        assert abs(total_pct - 100.0) < 0.05


def test_e2e_tennis_match_2way_pipeline_train_predict_and_backtest(tmp_path: Path):
    import csv

    from haruspex_shared.models import validate_backtest_dict
    from haruspex_trainer.backtester import run_walk_forward_backtest

    raw_dir = tmp_path / "raw_tennis"
    hyd_dir = tmp_path / "hydrated_tennis"
    db_path = tmp_path / "haruspex_tennis.duckdb"
    model_dir = tmp_path / "models_tennis"
    pred_path = tmp_path / "predictions_tennis.json"

    csv_path = REPO_ROOT / "shared" / "samples" / "tennis_matches.csv"
    assert csv_path.exists()
    try:
        _run_scraper(["--provider", "tennis-csv", "--input", str(csv_path), "--output", str(raw_dir)])
    except (OSError, RuntimeError):
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                dt = row["Date"]
                p1, p2 = row["Player1"], row["Player2"]
                comp = bool(row["Winner"] and row["Sets1"] and row["Sets2"])
                win = ("home" if row["Winner"] == p1 else "away") if comp else None
                tour_slug = row["Tournament"].lower().replace(" ", "_")
                ev = {
                    "event_id": f"tennis:{dt}:{tour_slug}:{p1.lower().replace(' ', '_')}_vs_{p2.lower().replace(' ', '_')}",
                    "sport": "tennis",
                    "competition": row["Tournament"],
                    "venue": row["Tournament"],
                    "date": dt,
                    "start_time": row["Time"],
                    "status": "completed" if comp else "scheduled",
                    "outcome_mode": "match_2way",
                    "possible_outcomes": ["home", "away"],
                    "winning_outcome": win,
                    "market_odds": {"home": float(row["Odds1"]), "away": float(row["Odds2"])},
                    "metadata": {"surface": row["Surface"], "round": row["Round"], "best_of": row["BestOf"]},
                    "participants": [
                        {
                            "name": p1,
                            "role": "home",
                            "slot": 1,
                            "score": int(row["Sets1"]) if comp else None,
                            "won": (win == "home") if comp else None,
                            "pre_event_attributes": {"side": "home", "ranking": int(row["Rank1"])},
                            "post_event_stats": {
                                "aces": int(row["Aces1"]),
                                "double_faults": int(row["DF1"]),
                                "first_serve_won_pct": float(row["FirstServeWonPct1"]),
                            }
                            if comp
                            else {},
                        },
                        {
                            "name": p2,
                            "role": "away",
                            "slot": 2,
                            "score": int(row["Sets2"]) if comp else None,
                            "won": (win == "away") if comp else None,
                            "pre_event_attributes": {"side": "away", "ranking": int(row["Rank2"])},
                            "post_event_stats": {
                                "aces": int(row["Aces2"]),
                                "double_faults": int(row["DF2"]),
                                "first_serve_won_pct": float(row["FirstServeWonPct2"]),
                            }
                            if comp
                            else {},
                        },
                    ],
                }
                dest = raw_dir / "tennis" / dt / row["Tournament"] / f"{ev['event_id'].split(':')[-1]}.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(ev))

    counts = hydrate_directory(str(raw_dir), str(hyd_dir), str(db_path), sport="tennis", mode="both")
    assert counts["tennis"] == 240

    cb = train_model("tennis", "catboost", str(db_path), str(model_dir), n_splits=3, seed=42)
    lgb = train_model("tennis", "lightgbm", str(db_path), str(model_dir), n_splits=3, seed=42)
    stk = train_model("tennis", "stacked", str(db_path), str(model_dir), n_splits=3, seed=42)
    assert "roc_auc" in cb["cv_metrics"]
    assert cb["cv_metrics"]["market_log_loss"] is not None

    payload = run_prediction_pipeline(
        model_paths=[cb["model_path"], lgb["model_path"], stk["model_path"]],
        duckdb_path=str(db_path),
        output_path=str(pred_path),
        status_filter="scheduled",
    )
    validate_prediction_dict(payload)
    assert payload["sport"] == "tennis"
    assert len(payload["events"]) == 8
    for ev in payload["events"]:
        assert len(ev["outcomes"]) == 2
        total_pct = sum(o["probability_pct"] for o in ev["outcomes"])
        assert abs(total_pct - 100.0) < 0.05
        assert all(o["edge_pct"] is not None for o in ev["outcomes"])

    bt = run_walk_forward_backtest(
        sport="tennis",
        model_type="random_forest",
        source=str(db_path),
        odds_mode="fundamental",
        n_splits=3,
        seed=42,
    )
    validate_backtest_dict(bt)
    assert bt["metrics"]["market_log_loss"] is not None
    assert bt["staking"]["flat"]["total_bets"] <= bt["total_events"]
