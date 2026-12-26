"""Probability calibration (temperature scaling), event normalization, and ECE diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to class probabilities while preserving rank order."""
    if temperature == 1.0:
        return np.asarray(proba, dtype=np.float64)
    clipped = np.clip(np.asarray(proba, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    scaled_logits = np.log(clipped) / float(temperature)
    shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return np.asarray(exp_vals / np.sum(exp_vals, axis=1, keepdims=True), dtype=np.float64)


def normalize_field_event_probs(raw_pos_probs: np.ndarray, event_ids: pd.Series) -> np.ndarray:
    """Normalize per-entrant positive win probabilities so each event sums to 1.0."""
    probs = np.clip(np.asarray(raw_pos_probs, dtype=np.float64), 1e-7, None)
    df = pd.DataFrame({"event_id": event_ids.values, "p": probs})
    sums = df.groupby("event_id")["p"].transform("sum").to_numpy(dtype=np.float64)
    counts = df.groupby("event_id")["p"].transform("count").to_numpy(dtype=np.float64)
    return np.where(sums > 0.0, probs / sums, 1.0 / np.maximum(counts, 1.0))


def fit_temperature(
    proba: np.ndarray,
    y_true: np.ndarray,
    event_ids: pd.Series | None = None,
    task_type: str = "multiclass",
) -> float:
    """Fit a single scalar temperature T in [0.25, 5.0] minimizing OOF negative log-likelihood."""
    if len(y_true) == 0:
        return 1.0

    def nll(temp: float) -> float:
        cal = apply_temperature(proba, temp)
        if task_type == "field_binary" and event_ids is not None:
            p_norm = np.clip(normalize_field_event_probs(cal[:, 1], event_ids), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y_true * np.log(p_norm) + (1 - y_true) * np.log(1.0 - p_norm)))
        p_true = np.clip(cal[np.arange(len(y_true)), y_true.astype(int)], 1e-7, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return round(float(res.x), 4) if res.success and np.isfinite(res.x) else 1.0


def compute_reliability_bins(
    probs: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute reliability calibration bins over predicted probabilities and binary outcomes."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(outcomes, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(p[mask].mean())
        emp_rate = float(y[mask].mean())
        bins.append(
            {
                "bin_label": f"{int(round(lo * 100))}-{int(round(hi * 100))}%",
                "count": count,
                "mean_predicted_prob": round(mean_pred, 4),
                "empirical_win_rate": round(emp_rate, 4),
                "abs_gap": round(abs(mean_pred - emp_rate), 4),
            }
        )
    return bins


def compute_ece(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (weighted average |pred - empirical| across bins)."""
    bins = compute_reliability_bins(probs, outcomes, n_bins=n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        return 0.0
    return round(sum((b["count"] / total) * b["abs_gap"] for b in bins), 5)
