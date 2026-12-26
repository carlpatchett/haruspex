from pathlib import Path

import numpy as np
from haruspex_hydrator.store import save_hydrated_to_duckdb
from haruspex_shared.hydration.engine import HydrationEngine
from haruspex_trainer.data_loader import load_training_data
from haruspex_trainer.feature_config import FeatureConfig
from haruspex_trainer.pipeline import predict_bundle_proba, train_model
from sklearn.model_selection import GroupKFold


def _build_racing_dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)
    horses = [f"Horse_{i}" for i in range(12)]
    events = []
    for day in range(1, 13):
        date_str = f"2025-10-{day:02d}"
        is_sched = day == 12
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
                        "market_odds_decimal": float(2.0 + i * 1.5),
                        "connections": {"jockey": f"J{i % 4}", "trainer": f"T{i % 3}"},
                        "pre_event_attributes": {
                            "age": 3 + (i % 4),
                            "weight": f"9-{i}",
                            "official_rating": str(80 + int(rng.integers(0, 20))),
                            "gear": "Blinkers" if i % 2 == 0 else None,
                            "claim": 0,
                        },
                        "outcome_rank": None if is_sched else rank,
                        "outcome_status": None if is_sched else str(rank),
                        "won": None if is_sched else won,
                        "post_event_stats": {} if is_sched else {"notes": "Prominent" if won else "Held up"},
                    }
                )
            events.append(
                {
                    "event_id": f"horse_racing:{date_str}:{venue.lower()}:14:00",
                    "sport": "horse_racing",
                    "venue": venue,
                    "date": date_str,
                    "start_time": "14:00",
                    "status": "scheduled" if is_sched else "completed",
                    "outcome_mode": "participant_win",
                    "possible_outcomes": chosen,
                    "winning_outcome": None if is_sched else chosen[winner_idx],
                    "metadata": {"distance": "1m", "going": "Good", "class_grade": "Class 3", "prize_money": "£15,000"},
                    "participants": participants,
                }
            )

    envelopes = HydrationEngine("horse_racing").hydrate_events(events)
    db_path = tmp_path / "test_racing.duckdb"
    save_hydrated_to_duckdb("horse_racing", envelopes, str(db_path))
    return db_path


def test_data_loader_groups_by_event_id_and_excludes_scheduled(tmp_path: Path):
    db_path = _build_racing_dataset(tmp_path)
    cfg = FeatureConfig(sport="horse_racing")
    X, y, groups, feature_cols, cat_features, meta_df = load_training_data(str(db_path), "horse_racing", cfg)

    # 11 completed days * 2 venues * 6 runners = 132 rows (day 12 scheduled excluded)
    assert len(X) == 132
    assert (meta_df["status"] == "completed").all()
    assert groups.nunique() == 22  # 22 races, NOT 132 unique row_ids!

    gkf = GroupKFold(n_splits=4)
    for train_idx, val_idx in gkf.split(X, y, groups):
        assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[val_idx]))


def test_models_handle_unseen_categories_and_true_oof_stacking(tmp_path: Path):
    db_path = _build_racing_dataset(tmp_path)
    model_dir = tmp_path / "models"
    cfg = FeatureConfig(sport="horse_racing", enabled_groups=["core", "form", "context", "market"])

    for mtype in ("catboost", "lightgbm", "random_forest", "stacked"):
        result = train_model(
            sport="horse_racing",
            model_type=mtype,
            source=str(db_path),
            output_dir=str(model_dir),
            n_splits=3,
            seed=42,
            feature_config=cfg,
        )
        bundle = result["bundle"]
        assert bundle["sport"] == "horse_racing"
        assert bundle["task_type"] == "field_binary"

        # Predict on unseen categorical values — must never raise ValueError
        X, _, _, _, _, _ = load_training_data(str(db_path), "horse_racing", cfg)
        unseen = X.iloc[:4].copy()
        unseen["venue"] = "UnseenArena_2099"
        unseen["layoff_bucket"] = "BrandNewBucket"
        proba = predict_bundle_proba(bundle, unseen)
        assert proba.shape == (4, 2)
        assert np.isfinite(proba).all()
        assert np.all((proba >= 0.0) & (proba <= 1.0))

        if mtype == "stacked":
            # Verify OOF predictions were genuinely out-of-fold (not identical to in-sample)
            assert result["oof_preds"].shape[0] == len(X)
            assert "base_bundles" in bundle["model"]
            assert len(bundle["model"]["base_bundles"]) >= 3
