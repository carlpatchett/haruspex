import csv
from datetime import datetime
from pathlib import Path

from haruspex_hydrator.store import save_hydrated_to_duckdb
from haruspex_shared.hydration.engine import HydrationEngine
from haruspex_shared.models import validate_backtest_dict
from haruspex_trainer.backtester import run_walk_forward_backtest
from haruspex_trainer.data_loader import load_training_data
from haruspex_trainer.feature_config import FeatureConfig
from haruspex_trainer.pipeline import train_model
from haruspex_trainer.splits import ChronologicalEventSplit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_sample_football_duckdb(tmp_path: Path) -> Path:
    events = []
    with (REPO_ROOT / "shared" / "samples" / "football_matches.csv").open() as f:
        for row in csv.DictReader(f):
            dt = datetime.strptime(row["Date"], "%d/%m/%Y").strftime("%Y-%m-%d")
            h, a = row["HomeTeam"], row["AwayTeam"]
            comp = bool(row["FTHG"] and row["FTAG"] and row["FTR"])
            win = {"H": "home", "D": "draw", "A": "away"}.get(row["FTR"]) if comp else None
            events.append(
                {
                    "event_id": f"football:{dt}:{h.lower().replace(' ', '_')}:{h.lower().replace(' ', '_')}_vs_{a.lower().replace(' ', '_')}",
                    "sport": "football",
                    "competition": row["Div"],
                    "venue": h,
                    "date": dt,
                    "start_time": row["Time"],
                    "status": "completed" if comp else "scheduled",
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
                            "score": int(row["FTHG"]) if comp else None,
                            "won": (win == "home") if comp else None,
                            "pre_event_attributes": {"side": "home"},
                            "post_event_stats": {"shots": int(row["HS"]), "shots_on_target": int(row["HST"]), "corners": int(row["HC"])} if comp else {},
                        },
                        {
                            "name": a,
                            "role": "away",
                            "slot": 2,
                            "score": int(row["FTAG"]) if comp else None,
                            "won": (win == "away") if comp else None,
                            "pre_event_attributes": {"side": "away"},
                            "post_event_stats": {"shots": int(row["AS"]), "shots_on_target": int(row["AST"]), "corners": int(row["AC"])} if comp else {},
                        },
                    ],
                }
            )
    envs, state = HydrationEngine("football").hydrate_events_with_state(events)
    db_path = tmp_path / "football_wf.duckdb"
    save_hydrated_to_duckdb("football", envs, str(db_path), state=state)
    return db_path


def test_chronological_event_split_enforces_strict_temporal_ordering(tmp_path: Path):
    db_path = _load_sample_football_duckdb(tmp_path)
    X, y, groups, _, _, meta_df = load_training_data(str(db_path), "football")

    splitter = ChronologicalEventSplit(n_splits=4)
    folds = list(splitter.split(X, y, groups, event_dates=meta_df["event_date"]))
    assert len(folds) == 4
    for train_idx, val_idx in folds:
        assert len(train_idx) > 0 and len(val_idx) > 0
        assert meta_df.iloc[train_idx]["event_date"].max() < meta_df.iloc[val_idx]["event_date"].min()
        assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[val_idx]))


def test_fundamental_odds_mode_and_calibrated_probabilities(tmp_path: Path):
    fb_fund = FeatureConfig(sport="football", odds_mode="fundamental")
    assert "market" not in fb_fund.get_enabled_groups()
    assert "market_prob_home" not in fb_fund.get_selected_features()
    assert "division" in fb_fund.get_selected_features()

    hr_fund = FeatureConfig(sport="horse_racing", odds_mode="fundamental")
    assert "market" not in hr_fund.get_enabled_groups()
    assert "sp_decimal" not in hr_fund.get_selected_features()

    # Train calibrated RandomForest on football in fundamental mode
    db_path = _load_sample_football_duckdb(tmp_path)
    res = train_model(
        sport="football",
        model_type="random_forest",
        source=str(db_path),
        output_dir=str(tmp_path / "models"),
        n_splits=4,
        seed=42,
        feature_config=fb_fund,
        cv_strategy="walk_forward",
    )
    bundle = res["bundle"]
    assert bundle["odds_mode"] == "fundamental"
    assert bundle["cv_strategy"] == "walk_forward"
    assert 0.25 <= bundle["temperature"] <= 5.0
    assert "ece" in res["cv_metrics"]
    assert "market_log_loss" in res["cv_metrics"]
    assert res["cv_metrics"]["market_log_loss"] is not None


def test_walk_forward_backtester_emits_valid_json_and_markdown(tmp_path: Path):
    db_path = _load_sample_football_duckdb(tmp_path)
    out_json = tmp_path / "football_backtest.json"
    out_md = tmp_path / "football_backtest.md"

    report = run_walk_forward_backtest(
        sport="football",
        model_type="random_forest",
        source=str(db_path),
        odds_mode="fundamental",
        n_splits=4,
        min_edge_pct=2.0,
        kelly_fraction=0.25,
        seed=42,
        output_json=str(out_json),
        output_markdown=str(out_md),
    )
    validate_backtest_dict(report)
    assert out_json.exists()
    assert out_md.exists()
    assert report["odds_mode"] == "fundamental"
    assert report["n_windows"] == 4
    assert report["total_events"] > 200
    assert report["metrics"]["market_log_loss"] is not None
    assert len(report["calibration_bins"]) > 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "Walk-Forward Backtest Report" in md_text
    assert "Calibration Reliability" in md_text
    assert "Fractional Kelly" in md_text
