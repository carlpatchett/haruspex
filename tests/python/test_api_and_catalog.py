import json
from pathlib import Path

from fastapi.testclient import TestClient
from haruspex_api.app import create_app
from haruspex_hydrator.cli import hydrate_directory
from haruspex_shared.catalog import format_catalog_markdown, get_catalog_summary
from haruspex_shared.models import validate_prediction_dict
from haruspex_trainer.backtester import run_walk_forward_backtest
from haruspex_trainer.pipeline import train_model


def _seed_football_platform(tmp_path: Path) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "haruspex.duckdb"
    model_dir = tmp_path / "models"
    teams = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Newcastle", "Aston Villa"]
    for week in range(1, 11):
        dt = f"2024-09-{week:02d}"
        for idx in range(3):
            h = teams[(idx * 2 + week) % len(teams)]
            a = teams[(idx * 2 + 1 + week) % len(teams)]
            hg = 2 if (week + idx) % 3 == 0 else (1 if (week + idx) % 3 == 1 else 0)
            ag = 0 if hg == 2 else (1 if hg == 1 else 2)
            win = "home" if hg > ag else ("away" if ag > hg else "draw")
            ev = {
                "event_id": f"football:{dt}:{h.lower()}:{h.lower()}_vs_{a.lower()}",
                "sport": "football",
                "competition": "E0",
                "venue": h,
                "date": dt,
                "start_time": "15:00",
                "status": "completed",
                "outcome_mode": "match_3way",
                "possible_outcomes": ["home", "draw", "away"],
                "winning_outcome": win,
                "market_odds": {"home": 2.0, "draw": 3.5, "away": 3.7},
                "metadata": {"division": "E0"},
                "participants": [
                    {"name": h, "role": "home", "slot": 1, "score": hg, "won": win == "home", "pre_event_attributes": {"side": "home"}, "post_event_stats": {"shots": 12}},
                    {"name": a, "role": "away", "slot": 2, "score": ag, "won": win == "away", "pre_event_attributes": {"side": "away"}, "post_event_stats": {"shots": 8}},
                ],
            }
            p = raw_dir / "football" / dt / h / f"{ev['event_id'].split(':')[-1]}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(ev), encoding="utf-8")

    # Add 2 scheduled matches
    for idx in range(2):
        h, a = teams[idx * 2], teams[idx * 2 + 1]
        ev = {
            "event_id": f"football:2024-09-20:{h.lower()}:{h.lower()}_vs_{a.lower()}",
            "sport": "football",
            "competition": "E0",
            "venue": h,
            "date": "2024-09-20",
            "start_time": "15:00",
            "status": "scheduled",
            "outcome_mode": "match_3way",
            "possible_outcomes": ["home", "draw", "away"],
            "winning_outcome": None,
            "market_odds": {"home": 1.9, "draw": 3.4, "away": 4.2},
            "metadata": {"division": "E0"},
            "participants": [
                {"name": h, "role": "home", "slot": 1, "pre_event_attributes": {"side": "home"}, "post_event_stats": {}},
                {"name": a, "role": "away", "slot": 2, "pre_event_attributes": {"side": "away"}, "post_event_stats": {}},
            ],
        }
        p = raw_dir / "football" / "2024-09-20" / h / f"{ev['event_id'].split(':')[-1]}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ev), encoding="utf-8")

    hydrate_directory(str(raw_dir), str(tmp_path / "hyd"), str(db_path), sport="football", mode="duckdb")
    train_model("football", "random_forest", str(db_path), str(model_dir), n_splits=3, seed=42)
    run_walk_forward_backtest("football", "random_forest", str(db_path), odds_mode="fundamental", n_splits=3, seed=42)
    return db_path, model_dir


def test_catalog_lineage_and_readonly_fastapi_endpoints(tmp_path: Path):
    db_path, model_dir = _seed_football_platform(tmp_path)

    summary = get_catalog_summary(str(db_path))
    assert summary["exists"] is True
    assert any(t["table_name"] == "hydrated_football" for t in summary["feature_tables"])
    assert any(m["model_id"] == "football:random_forest:blended" for m in summary["models"])
    stages = {r["stage"] for r in summary["recent_runs"]}
    assert {"hydrate", "train", "backtest"}.issubset(stages)

    md = format_catalog_markdown(summary)
    assert "Haruspex Platform Catalog" in md
    assert "football:random_forest:blended" in md

    runs_before = len(summary["recent_runs"])
    client = TestClient(create_app(duckdb_path=str(db_path), models_dir=str(model_dir)))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["duckdb_exists"] is True

    cat_resp = client.get("/catalog/status")
    assert cat_resp.status_code == 200
    assert len(cat_resp.json()["models"]) >= 1

    models_resp = client.get("/catalog/models", params={"sport": "football"})
    assert models_resp.status_code == 200
    assert len(models_resp.json()["models"]) >= 1

    pred_resp = client.get("/predictions/football", params={"status_filter": "scheduled"})
    assert pred_resp.status_code == 200
    payload = pred_resp.json()
    validate_prediction_dict(payload)
    assert len(payload["events"]) == 2
    for ev in payload["events"]:
        assert abs(sum(o["probability_pct"] for o in ev["outcomes"]) - 100.0) < 0.05

    # Read-only API predictions must NOT mutate DuckDB pipeline_runs
    runs_after = len(get_catalog_summary(str(db_path))["recent_runs"])
    assert runs_after == runs_before
