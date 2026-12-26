"""Multi-sport calibrated probability & market-edge inference engine."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from haruspex_hydrator.store import load_envelopes_from_duckdb, load_state_snapshot
from haruspex_shared.catalog import record_pipeline_run
from haruspex_shared.hydration.engine import HydrationEngine
from haruspex_shared.models import normalize_raw_event, validate_prediction_dict
from haruspex_shared.utils import safe_float


def _apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 1.0:
        return proba
    clipped = np.clip(proba, 1e-7, 1.0 - 1e-7)
    scaled_logits = np.log(clipped) / float(temperature)
    shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return np.asarray(exp_vals / np.sum(exp_vals, axis=1, keepdims=True), dtype=np.float64)


def _transform_for_bundle(X: pd.DataFrame, prep: dict[str, Any], for_catboost: bool) -> pd.DataFrame:
    feature_cols: list[str] = prep["features"]
    cat_features: list[str] = prep["cat_features"]
    num_features: list[str] = prep["num_features"]
    num_medians: dict[str, float] = prep["num_medians"]

    cols_data: dict[str, Any] = {}
    for col in feature_cols:
        if col not in X.columns:
            cols_data[col] = "Unknown" if col in cat_features else num_medians.get(col, -999.0)
        else:
            cols_data[col] = X[col]
    out = pd.DataFrame(cols_data, index=X.index)

    for col in num_features:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(num_medians.get(col, -999.0)).astype(float)

    if cat_features:
        cat_df = out[cat_features].fillna("Unknown").astype(str)
        if for_catboost:
            for col in cat_features:
                out[col] = cat_df[col]
        else:
            enc = prep["ordinal_encoder"]
            encoded = enc.transform(cat_df)
            for idx, col in enumerate(cat_features):
                out[col] = encoded[:, idx]

    return out[feature_cols]


def _predict_bundle(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    model_type = bundle["model_type"]
    task_type = bundle["task_type"]
    temperature = float(bundle.get("temperature", 1.0))

    if model_type == "stacked":
        base_bundles = bundle["model"]["base_bundles"]
        base_order = bundle["model"]["base_order"]
        meta_model = bundle["model"]["meta_model"]
        meta_cols = []
        for name in base_order:
            p = _predict_bundle(base_bundles[name], X)
            meta_cols.append(p[:, 1:2] if task_type == "field_binary" else p)
        raw_proba = np.asarray(meta_model.predict_proba(np.hstack(meta_cols)), dtype=np.float64)
        return _apply_temperature(raw_proba, temperature)

    prep = bundle["preprocessor"]
    for_cb = model_type == "catboost"
    X_t = _transform_for_bundle(X, prep, for_catboost=for_cb)
    model = bundle["model"]
    if for_cb:
        raw_proba = np.asarray(model.predict_proba(Pool(X_t, cat_features=prep["cat_features"])), dtype=np.float64)
    else:
        raw_proba = np.asarray(model.predict_proba(X_t), dtype=np.float64)
    return _apply_temperature(raw_proba, temperature)


def _normalize_percentages(raw_probs: list[float]) -> list[float]:
    arr = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, None)
    total = float(arr.sum())
    if total <= 0.0:
        arr = np.full(len(raw_probs), 1.0 / max(1, len(raw_probs)), dtype=np.float64)
    else:
        arr = arr / total
    pcts = [round(float(x * 100.0), 2) for x in arr]
    if pcts:
        diff = round(100.0 - sum(pcts), 2)
        max_idx = int(np.argmax(pcts))
        pcts[max_idx] = round(pcts[max_idx] + diff, 2)
    return pcts


def _fair_market_probs(odds_list: list[float | None]) -> list[float | None]:
    valid = [o for o in odds_list if o is not None and o >= 1.0]
    if len(valid) != len(odds_list) or not valid:
        return [None] * len(odds_list)
    inv = [1.0 / o for o in valid]
    overround = sum(inv)
    if overround <= 0:
        return [None] * len(odds_list)
    return [round((x / overround) * 100.0, 2) for x in inv]


def _load_input_envelopes(
    sport: str,
    input_dir: str | None = None,
    duckdb_path: str | None = None,
    history_dir: str | None = None,
    status_filter: str = "all",
) -> list[dict[str, Any]]:
    # Fast Path 1: Read pre-hydrated events directly from DuckDB feature store (O(upcoming))
    if duckdb_path and not input_dir:
        return load_envelopes_from_duckdb(duckdb_path, sport, status_filter=status_filter)

    raw_events: list[dict[str, Any]] = []
    hydrated_envelopes: list[dict[str, Any]] = []

    dirs_to_scan = [d for d in (history_dir, input_dir) if d]
    seen_files: set[Path] = set()
    for d in dirs_to_scan:
        for path in sorted(Path(d).rglob("*.json")):
            resolved = path.resolve()
            if resolved in seen_files:
                continue
            seen_files.add(resolved)
            data = json.loads(path.read_text(encoding="utf-8"))
            if "rows" in data and "task_type" in data:
                if str(data.get("sport", "")).lower() == sport:
                    hydrated_envelopes.append(data)
            else:
                ev = normalize_raw_event(data, default_sport=sport)
                if str(ev.get("sport", "")).lower() == sport:
                    raw_events.append(ev)

    if raw_events:
        dedup: dict[str, dict[str, Any]] = {}
        for ev in raw_events:
            dedup[ev["event_id"]] = ev
        # Fast Path 2: Hydrate only incoming raw events using persisted DuckDB state snapshot!
        initial_state = load_state_snapshot(duckdb_path, sport) if (duckdb_path and not history_dir) else None
        envelopes, _ = HydrationEngine(sport).hydrate_events_with_state(
            list(dedup.values()),
            initial_state=initial_state,
        )
        return envelopes

    return hydrated_envelopes


def run_prediction_pipeline(
    model_paths: list[str],
    output_path: str | None = None,
    input_dir: str | None = None,
    duckdb_path: str | None = None,
    status_filter: str = "all",
    history_dir: str | None = None,
    min_edge_pct: float = 0.0,
    record_lineage: bool = True,
) -> dict[str, Any]:
    """Run calibrated multi-model inference and optionally write schema-validated prediction JSON."""
    t0 = time.perf_counter()
    bundles = [joblib.load(p) for p in model_paths]
    if not bundles:
        raise ValueError("At least one trained model bundle path is required")
    if not input_dir and not duckdb_path:
        raise ValueError("Either input_dir or duckdb_path must be provided")

    sport = str(bundles[0]["sport"]).lower()
    task_type = str(bundles[0]["task_type"])
    outcome_classes: list[str] = list(bundles[0]["outcome_classes"])
    for b in bundles[1:]:
        if str(b["sport"]).lower() != sport:
            raise ValueError(f"Mixed sports across model bundles: {sport} vs {b['sport']}")

    envelopes = _load_input_envelopes(
        sport=sport,
        input_dir=input_dir,
        duckdb_path=duckdb_path,
        history_dir=history_dir,
        status_filter=status_filter,
    )
    if status_filter != "all":
        envelopes = [e for e in envelopes if e.get("status") == status_filter]

    model_names = [str(b["model_type"]) for b in bundles]
    event_predictions: list[dict[str, Any]] = []
    value_edges: list[dict[str, Any]] = []

    for env in envelopes:
        rows = env.get("rows") or []
        if not rows:
            continue
        feat_df = pd.DataFrame([r.get("features") or {} for r in rows])

        outcomes: list[dict[str, Any]] = []
        if task_type == "field_binary":
            per_model_pcts: dict[str, list[float]] = {}
            for b in bundles:
                proba = _predict_bundle(b, feat_df)[:, 1].tolist()
                per_model_pcts[str(b["model_type"])] = _normalize_percentages(proba)

            avg_raw = [
                float(np.mean([per_model_pcts[m][i] for m in model_names]))
                for i in range(len(rows))
            ]
            consensus_pcts = _normalize_percentages(avg_raw)
            odds_list = [safe_float(r.get("market_odds_decimal") or (r.get("features") or {}).get("sp_decimal")) for r in rows]
            fair_market = _fair_market_probs(odds_list)

            for i, r in enumerate(rows):
                sel = str(r.get("selection") or f"runner_{i+1}")
                prob_pct = consensus_pcts[i]
                odds_dec = odds_list[i]
                fm_pct = fair_market[i]
                edge_pct = round(prob_pct - fm_pct, 2) if fm_pct is not None else None
                ev_val = round((prob_pct / 100.0) * odds_dec - 1.0, 4) if odds_dec is not None else None
                outcomes.append(
                    {
                        "selection": sel,
                        "label": sel,
                        "probability_pct": prob_pct,
                        "model_probabilities_pct": {m: per_model_pcts[m][i] for m in model_names},
                        "market_odds_decimal": odds_dec,
                        "fair_market_prob_pct": fm_pct,
                        "edge_pct": edge_pct,
                        "expected_value": ev_val,
                    }
                )
            outcomes.sort(key=lambda o: o["probability_pct"], reverse=True)
        else:
            row0 = rows[0]
            feats0 = row0.get("features") or {}
            per_model_pcts = {}
            for b in bundles:
                proba = _predict_bundle(b, feat_df.iloc[:1])[0].tolist()
                per_model_pcts[str(b["model_type"])] = _normalize_percentages(proba)

            avg_raw = [
                float(np.mean([per_model_pcts[m][i] for m in model_names]))
                for i in range(len(outcome_classes))
            ]
            consensus_pcts = _normalize_percentages(avg_raw)

            labels_map = {
                "home": str(row0.get("home_team") or "Home"),
                "draw": "Draw",
                "away": str(row0.get("away_team") or "Away"),
            }
            odds_keys = {"home": "market_odds_home", "draw": "market_odds_draw", "away": "market_odds_away"}
            odds_list = []
            for cls in outcome_classes:
                val = safe_float(feats0.get(odds_keys.get(cls, "")))
                odds_list.append(val if val is not None and val >= 1.0 else None)
            fair_market = _fair_market_probs(odds_list)

            for i, cls in enumerate(outcome_classes):
                prob_pct = consensus_pcts[i]
                odds_dec = odds_list[i]
                fm_pct = fair_market[i]
                edge_pct = round(prob_pct - fm_pct, 2) if fm_pct is not None else None
                ev_val = round((prob_pct / 100.0) * odds_dec - 1.0, 4) if odds_dec is not None else None
                outcomes.append(
                    {
                        "selection": cls,
                        "label": labels_map.get(cls, cls),
                        "probability_pct": prob_pct,
                        "model_probabilities_pct": {m: per_model_pcts[m][i] for m in model_names},
                        "market_odds_decimal": odds_dec,
                        "fair_market_prob_pct": fm_pct,
                        "edge_pct": edge_pct,
                        "expected_value": ev_val,
                    }
                )

        top = max(outcomes, key=lambda o: o["probability_pct"])
        event_predictions.append(
            {
                "event_id": env["event_id"],
                "sport": sport,
                "date": env["date"],
                "start_time": env.get("start_time"),
                "venue": env["venue"],
                "competition": env.get("competition"),
                "status": env["status"],
                "top_selection": top["selection"],
                "top_probability_pct": top["probability_pct"],
                "outcomes": outcomes,
            }
        )

        for o in outcomes:
            if o["edge_pct"] is not None and o["edge_pct"] >= min_edge_pct:
                value_edges.append(
                    {
                        "event_id": env["event_id"],
                        "date": env["date"],
                        "venue": env["venue"],
                        "selection": o["selection"],
                        "label": o["label"],
                        "probability_pct": o["probability_pct"],
                        "market_odds_decimal": o["market_odds_decimal"],
                        "fair_market_prob_pct": o["fair_market_prob_pct"],
                        "edge_pct": o["edge_pct"],
                        "expected_value": o["expected_value"],
                    }
                )

    value_edges.sort(key=lambda x: (x.get("edge_pct") or -999.0, x["probability_pct"]), reverse=True)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "sport": sport,
        "models": model_names,
        "events": event_predictions,
        "value_edges": value_edges[:25],
    }
    validate_prediction_dict(payload)

    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if record_lineage and duckdb_path:
        record_pipeline_run(
            duckdb_path,
            stage="predict",
            sport=sport,
            rows_written=len(event_predictions),
            scheduled_events=sum(1 for e in event_predictions if e["status"] == "scheduled"),
            completed_events=sum(1 for e in event_predictions if e["status"] == "completed"),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )
    return payload
