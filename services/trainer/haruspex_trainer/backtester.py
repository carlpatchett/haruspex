"""Chronological walk-forward historical backtester with calibration & staking simulation."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from haruspex_shared.catalog import record_pipeline_run
from haruspex_shared.features import get_sport_config
from haruspex_shared.models import validate_backtest_dict
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from .calibration import (
    apply_temperature,
    compute_ece,
    compute_reliability_bins,
    fit_temperature,
    normalize_field_event_probs,
)
from .data_loader import load_training_data
from .feature_config import FeatureConfig
from .pipeline import _align_proba, _compute_market_baseline, _fit_and_predict_base
from .splits import ChronologicalEventSplit


def _simulate_staking(
    bets: list[dict[str, Any]],
    kelly_fraction: float = 0.25,
    max_bankroll_pct: float = 0.05,
    starting_bankroll: float = 100.0,
) -> dict[str, Any]:
    # Flat 1-unit staking
    cum_profit = 0.0
    peak_profit = 0.0
    max_dd_units = 0.0
    wins = 0
    for b in bets:
        odds = float(b["odds"])
        won = bool(b["won"])
        pnl = (odds - 1.0) if won else -1.0
        if won:
            wins += 1
        cum_profit += pnl
        peak_profit = max(peak_profit, cum_profit)
        max_dd_units = max(max_dd_units, peak_profit - cum_profit)

    total_bets = len(bets)
    total_staked = float(total_bets)
    flat_roi = (cum_profit / total_staked * 100.0) if total_staked > 0 else 0.0
    hit_rate = (wins / total_bets * 100.0) if total_bets > 0 else 0.0

    # Fractional Kelly staking
    bankroll = float(starting_bankroll)
    peak_bankroll = bankroll
    max_dd_pct = 0.0
    for b in bets:
        p = float(b["model_prob"])
        odds = float(b["odds"])
        won = bool(b["won"])
        denom = odds - 1.0
        if denom <= 0 or bankroll <= 0:
            continue
        full_kelly = (p * odds - 1.0) / denom
        frac = min(max_bankroll_pct, max(0.0, full_kelly * kelly_fraction))
        stake = bankroll * frac
        if stake <= 0:
            continue
        bankroll += stake * denom if won else -stake
        peak_bankroll = max(peak_bankroll, bankroll)
        dd_pct = ((peak_bankroll - bankroll) / peak_bankroll * 100.0) if peak_bankroll > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd_pct)

    kelly_profit = bankroll - starting_bankroll
    kelly_roi = (kelly_profit / starting_bankroll * 100.0) if starting_bankroll > 0 else 0.0

    return {
        "flat": {
            "total_bets": total_bets,
            "wins": wins,
            "hit_rate_pct": round(hit_rate, 2),
            "total_staked": round(total_staked, 2),
            "net_profit_units": round(cum_profit, 2),
            "roi_pct": round(flat_roi, 2),
            "max_drawdown_units": round(max_dd_units, 2),
        },
        "fractional_kelly": {
            "kelly_fraction": kelly_fraction,
            "starting_bankroll": round(starting_bankroll, 2),
            "final_bankroll": round(bankroll, 2),
            "net_profit_units": round(kelly_profit, 2),
            "roi_pct": round(kelly_roi, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
        },
    }


def render_backtest_markdown(report: dict[str, Any]) -> str:
    """Render a clean Markdown scorecard for portfolio/CLI inspection."""
    m = report["metrics"]
    flat = report["staking"]["flat"]
    kelly = report["staking"]["fractional_kelly"]

    lines = [
        f"# Haruspex Walk-Forward Backtest Report — `{report['sport']}`",
        "",
        f"- **Model:** `{report['model_type']}` | **Odds Mode:** `{report['odds_mode']}` | **Windows:** `{report['n_windows']}` | **Out-of-Sample Events:** `{report['total_events']}`",
        f"- **Generated:** `{report['generated_at']}`",
        "",
        "## Probabilistic Metrics vs. Bookmaker Baseline",
        "",
        "| Metric | Model | Market Baseline |",
        "| :--- | ---: | ---: |",
        f"| Log Loss | {m['model_log_loss']:.5f} | {m['market_log_loss']:.5f} |"
        if m.get("market_log_loss") is not None
        else f"| Log Loss | {m['model_log_loss']:.5f} | N/A |",
        f"| Brier Score | {m['model_brier_score']:.5f} | {m['market_brier_score']:.5f} |"
        if m.get("market_brier_score") is not None
        else f"| Brier Score | {m['model_brier_score']:.5f} | N/A |",
        f"| Expected Calibration Error (ECE) | {m['ece']:.5f} | — |",
        f"| Accuracy / Top-1 Hit Rate | {m['accuracy'] * 100:.2f}% | — |",
        "",
        "## Calibration Reliability Bins",
        "",
        "| Probability Bin | Count | Mean Predicted | Empirical Win Rate | Abs Gap |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for b in report["calibration_bins"]:
        lines.append(
            f"| {b['bin_label']} | {b['count']} | {b['mean_predicted_prob']*100:.2f}% | "
            f"{b['empirical_win_rate']*100:.2f}% | {b['abs_gap']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"## Out-of-Sample Staking Simulation (`edge >= {report['staking']['min_edge_pct']:.1f}%`, `EV > 0`)",
            "",
            "### Flat Staking (1.0u / bet)",
            f"- **Bets:** {flat['total_bets']} | **Wins:** {flat['wins']} ({flat['hit_rate_pct']:.2f}%)",
            f"- **Net Profit:** {flat['net_profit_units']:+.2f}u | **ROI:** {flat['roi_pct']:+.2f}% | **Max Drawdown:** {flat['max_drawdown_units']:.2f}u",
            "",
            f"### Fractional Kelly ({kelly['kelly_fraction']:.2f}x, max 5% bankroll/bet)",
            f"- **Bankroll:** {kelly['starting_bankroll']:.2f}u -> **{kelly['final_bankroll']:.2f}u** ({kelly['net_profit_units']:+.2f}u, ROI {kelly['roi_pct']:+.2f}%)",
            f"- **Max Drawdown:** {kelly['max_drawdown_pct']:.2f}%",
            "",
        ]
    )
    return "\n".join(lines)


def run_walk_forward_backtest(
    sport: str,
    model_type: str,
    source: str,
    odds_mode: str = "fundamental",
    n_splits: int = 5,
    min_edge_pct: float = 2.0,
    kelly_fraction: float = 0.25,
    seed: int = 42,
    output_json: str | None = None,
    output_markdown: str | None = None,
) -> dict[str, Any]:
    """Execute strictly chronological expanding-window out-of-sample backtest."""
    t0 = time.perf_counter()
    sport_key = sport.strip().lower()
    cfg = get_sport_config(sport_key)
    task_type: str = cfg["task_type"]
    n_classes = len(cfg["outcome_classes"])
    fc = FeatureConfig(sport=sport_key, odds_mode=odds_mode)

    X, y, groups, feature_cols, cat_features, meta_df = load_training_data(source, sport_key, fc)
    splitter = ChronologicalEventSplit(n_splits=n_splits)
    folds = list(splitter.split(X, y, groups, event_dates=meta_df["event_date"]))
    if not folds:
        raise ValueError("Not enough chronological dates/events to run walk-forward backtest")

    eval_indices: list[int] = []
    eval_probs_list: list[np.ndarray] = []

    for train_idx, test_idx in folds:
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_te = X.iloc[test_idx]

        # Fit base model on train_idx and predict on strictly future test_idx
        b_type = "random_forest" if model_type == "stacked" else model_type
        est, _, raw_p = _fit_and_predict_base(
            b_type, task_type, n_classes, X_tr, y_tr, X_te, feature_cols, cat_features, seed
        )
        assert raw_p is not None
        aligned = _align_proba(raw_p, np.asarray(est.classes_), n_classes)
        eval_indices.extend(test_idx.tolist())
        eval_probs_list.append(aligned)

    idx_arr = np.asarray(eval_indices, dtype=int)
    raw_oof = np.vstack(eval_probs_list)
    y_eval = y.iloc[idx_arr].to_numpy()
    groups_eval = groups.iloc[idx_arr].reset_index(drop=True)
    meta_eval = meta_df.iloc[idx_arr].reset_index(drop=True)

    temp = fit_temperature(raw_oof, y_eval, groups_eval, task_type=task_type)
    cal_proba = apply_temperature(raw_oof, temp)
    market_stats = _compute_market_baseline(y_eval, groups_eval, meta_eval, task_type, n_classes)

    qualifying_bets: list[dict[str, Any]] = []
    if task_type == "field_binary":
        pos_norm = normalize_field_event_probs(cal_proba[:, 1], groups_eval)
        model_ll = float(log_loss(y_eval, np.clip(pos_norm, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        model_brier = float(brier_score_loss(y_eval, pos_norm))
        ece = compute_ece(pos_norm, y_eval)
        cal_bins = compute_reliability_bins(pos_norm, y_eval)

        ev_df = pd.DataFrame({"event_id": groups_eval.values, "y": y_eval, "p": pos_norm})
        top_hits = [
            int(grp.loc[grp["p"].idxmax(), "y"] == 1)
            for _, grp in ev_df.groupby("event_id")
            if grp["y"].sum() > 0
        ]
        acc = float(np.mean(top_hits)) if top_hits else 0.0
        total_events = int(groups_eval.nunique())

        odds_col = "market_odds_decimal" if "market_odds_decimal" in meta_eval.columns else (
            "sp_decimal" if "sp_decimal" in meta_eval.columns else None
        )
        if odds_col is not None:
            odds_vals = pd.to_numeric(meta_eval[odds_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_odds = np.isfinite(odds_vals) & (odds_vals >= 1.0)
            if valid_odds.all():
                fair_mkt = normalize_field_event_probs(1.0 / odds_vals, groups_eval)
                for i in range(len(y_eval)):
                    p_m = float(pos_norm[i])
                    o_d = float(odds_vals[i])
                    edge_pct = (p_m - float(fair_mkt[i])) * 100.0
                    ev_val = p_m * o_d - 1.0
                    if edge_pct >= min_edge_pct and ev_val > 0.0:
                        qualifying_bets.append({"model_prob": p_m, "odds": o_d, "won": bool(y_eval[i] == 1)})
    else:
        model_ll = float(log_loss(y_eval, np.clip(cal_proba, 1e-7, 1.0 - 1e-7), labels=list(range(n_classes))))
        y_oh = np.eye(n_classes)[y_eval]
        model_brier = float(np.mean(np.sum((cal_proba - y_oh) ** 2, axis=1)))
        ece = compute_ece(cal_proba.reshape(-1), y_oh.reshape(-1))
        cal_bins = compute_reliability_bins(cal_proba.reshape(-1), y_oh.reshape(-1))
        acc = float(accuracy_score(y_eval, np.argmax(cal_proba, axis=1)))
        total_events = len(y_eval)

        req = ("market_odds_home", "market_odds_draw", "market_odds_away")
        if n_classes == 3 and all(c in meta_eval.columns for c in req):
            odds_mat = np.column_stack([pd.to_numeric(meta_eval[c], errors="coerce").to_numpy(dtype=np.float64) for c in req])
            for i in range(len(y_eval)):
                row_odds = odds_mat[i]
                if not (np.isfinite(row_odds).all() and (row_odds >= 1.0).all()):
                    continue
                inv = 1.0 / row_odds
                fair_mkt = inv / inv.sum()
                for c_idx in range(n_classes):
                    p_m = float(cal_proba[i, c_idx])
                    o_d = float(row_odds[c_idx])
                    edge_pct = (p_m - float(fair_mkt[c_idx])) * 100.0
                    ev_val = p_m * o_d - 1.0
                    if edge_pct >= min_edge_pct and ev_val > 0.0:
                        qualifying_bets.append({"model_prob": p_m, "odds": o_d, "won": bool(y_eval[i] == c_idx)})

    staking = _simulate_staking(qualifying_bets, kelly_fraction=kelly_fraction)
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "sport": sport_key,
        "model_type": model_type,
        "odds_mode": odds_mode,
        "n_windows": len(folds),
        "total_events": total_events,
        "metrics": {
            "model_log_loss": round(model_ll, 5),
            "market_log_loss": market_stats["market_log_loss"],
            "model_brier_score": round(model_brier, 5),
            "market_brier_score": market_stats["market_brier_score"],
            "ece": ece,
            "accuracy": round(acc, 5),
        },
        "calibration_bins": cal_bins,
        "staking": {
            "min_edge_pct": min_edge_pct,
            **staking,
        },
    }
    validate_backtest_dict(report)

    if output_json:
        jpath = Path(output_json)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if output_markdown:
        mpath = Path(output_markdown)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(render_backtest_markdown(report), encoding="utf-8")

    if source.startswith("md:") or source.endswith(".duckdb"):
        record_pipeline_run(
            source,
            stage="backtest",
            sport=sport_key,
            rows_written=len(y_eval),
            completed_events=total_events,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return report
