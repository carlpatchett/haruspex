# ADR 003: Structural Anti-Leakage & Causal Walk-Forward Calibration

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

Sports ML pipelines routinely suffer from subtle lookahead leakage:
1. Reading post-event telemetry (`shots`, `aces`, `sectional_times`, finishing notes) when building current-event features.
2. Using random or unordered `GroupKFold` splits where future matches inform past predictions, or fitting `OrdinalEncoder` / temperature calibration across the full dataset.
3. Evaluating value-betting edge on models trained *with* bookmaker odds (circular edge) or placing multiple mutually exclusive bets on the same event.

## Decision

1. **Structural Wipe (`strip_outcome_for_hydration`):** `HydrationEngine` processes events strictly date-by-date and wipes `winning_outcome`, `score`, `won`, `outcome_rank`, and `post_event_stats` *before* calling any `SportHydrationPlugin.extract_features(...)`. Lookback state updates only in Pass 2 after all same-day features are extracted, and never from `"scheduled"` fixtures.
2. **Chronological Expanding-Window Validation (`ChronologicalEventSplit`):** Enforces `max(train_date) < min(val_date)` in every fold, with `OrdinalEncoder` and numeric medians fit strictly inside each fold.
3. **Causal Per-Window Temperature Calibration & Single-Selection Staking:** `haruspex-backtest` defaults to `--odds-mode fundamental` (excluding `"market"` features for non-circular edge discovery), fits window `k`'s calibration temperature `T_k` exclusively from data preceding window `k`, restricts staking to at most **one** highest-edge selection per event (`1.05 <= odds <= max_odds`), and settles fractional Kelly stakes chronologically by date with a 20% daily bankroll exposure cap.

## Consequences

- **Positive:** Offline backtest metrics (`LogLoss`, `ECE`, `ROI`, `Max Drawdown`) reflect realistic out-of-sample performance rather than leakage artifacts, and every anti-leakage invariant is pinned by automated mutation tests (`test_anti_leakage.py`, `test_walk_forward_and_backtest.py`).
- **Trade-off:** Early walk-forward windows have smaller training sets than full-dataset `GroupKFold`, yielding conservative (more honest) accuracy estimates.
