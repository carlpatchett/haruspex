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


def test_backtester_is_strictly_causal_and_places_at_most_one_bet_per_event(tmp_path: Path):
    import duckdb
    import numpy as np
    from haruspex_trainer.backtester import _evaluate_walk_forward_windows

    db_path = _load_sample_football_duckdb(tmp_path)
    report = run_walk_forward_backtest(
        sport="football",
        model_type="random_forest",
        source=str(db_path),
        odds_mode="fundamental",
        n_splits=4,
        min_edge_pct=2.0,
        kelly_fraction=0.25,
        seed=42,
    )
    assert report["staking"]["flat"]["total_bets"] <= report["total_events"]

    # Verify strict causality: mutating labels in the final walk-forward window must not change
    # calibrated probabilities of earlier windows (0..2) by even 1e-12.
    X1, y1, g1, fcols, cats, meta1 = load_training_data(str(db_path), "football", FeatureConfig(sport="football", odds_mode="fundamental"))
    splitter = ChronologicalEventSplit(n_splits=4)
    folds1 = list(splitter.split(X1, y1, g1, event_dates=meta1["event_date"]))
    _, cal1, win_lens1 = _evaluate_walk_forward_windows(
        folds=folds1,
        X=X1,
        y=y1,
        groups=g1,
        meta_df=meta1,
        model_type="random_forest",
        task_type="multiclass",
        n_classes=3,
        feature_cols=fcols,
        cat_features=cats,
        seed=42,
    )

    last_window_min_date = str(meta1.iloc[folds1[-1][1]]["event_date"].min())
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "UPDATE hydrated_football SET outcome_label = 2 - outcome_label WHERE status = 'completed' AND event_date >= ?",
            [last_window_min_date],
        )
    finally:
        con.close()

    X2, y2, g2, _, _, meta2 = load_training_data(str(db_path), "football", FeatureConfig(sport="football", odds_mode="fundamental"))
    folds2 = list(splitter.split(X2, y2, g2, event_dates=meta2["event_date"]))
    _, cal2, win_lens2 = _evaluate_walk_forward_windows(
        folds=folds2,
        X=X2,
        y=y2,
        groups=g2,
        meta_df=meta2,
        model_type="random_forest",
        task_type="multiclass",
        n_classes=3,
        feature_cols=fcols,
        cat_features=cats,
        seed=42,
    )

    assert win_lens1 == win_lens2
    prefix_rows = sum(win_lens1[:-1])
    assert prefix_rows > 0
    assert np.allclose(cal1[:prefix_rows], cal2[:prefix_rows], atol=1e-12)
