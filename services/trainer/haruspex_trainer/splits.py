"""Chronological event-grouped expanding-window cross-validation splitter."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd


class ChronologicalEventSplit:
    """Expanding-window walk-forward splitter grouped by date (or ordered event_id).

    Guarantees in every fold:
      1. Zero event_id overlap between train and validation.
      2. Strict temporal ordering: max(train_date) < min(val_date) whenever
         at least `n_splits + 1` distinct event dates exist.
    """

    def __init__(self, n_splits: int = 5):
        if n_splits < 1:
            raise ValueError("n_splits must be >= 1")
        self.n_splits = n_splits

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        groups: pd.Series | None = None,
        event_dates: pd.Series | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n_rows = len(X)
        if n_rows == 0:
            return

        if event_dates is not None:
            date_strs = event_dates.astype(str).str.slice(0, 10)
            unique_dates = sorted(date_strs.unique().tolist())
            if len(unique_dates) >= self.n_splits + 1:
                blocks = [set(chunk.tolist()) for chunk in np.array_split(unique_dates, self.n_splits + 1)]
                for i in range(self.n_splits):
                    train_dates: set[str] = set()
                    for b in blocks[: i + 1]:
                        train_dates.update(b)
                    val_dates = blocks[i + 1]
                    train_idx = np.flatnonzero(date_strs.isin(train_dates).to_numpy())
                    val_idx = np.flatnonzero(date_strs.isin(val_dates).to_numpy())
                    if len(train_idx) > 0 and len(val_idx) > 0:
                        yield train_idx, val_idx
                return

        if groups is not None:
            ordered_groups = list(dict.fromkeys(groups.astype(str).tolist()))
            if len(ordered_groups) < 2:
                raise ValueError("Need at least 2 distinct events for chronological splitting")
            eff_splits = min(self.n_splits, len(ordered_groups) - 1)
            blocks_g: list[set[Any]] = [
                set(chunk.tolist()) for chunk in np.array_split(ordered_groups, eff_splits + 1)
            ]
            group_series = groups.astype(str)
            for i in range(eff_splits):
                train_g: set[Any] = set()
                for b in blocks_g[: i + 1]:
                    train_g.update(b)
                val_g = blocks_g[i + 1]
                train_idx = np.flatnonzero(group_series.isin(train_g).to_numpy())
                val_idx = np.flatnonzero(group_series.isin(val_g).to_numpy())
                if len(train_idx) > 0 and len(val_idx) > 0:
                    yield train_idx, val_idx
            return

        idx_blocks = np.array_split(np.arange(n_rows), self.n_splits + 1)
        for i in range(self.n_splits):
            train_idx = np.concatenate(idx_blocks[: i + 1])
            val_idx = idx_blocks[i + 1]
            if len(train_idx) > 0 and len(val_idx) > 0:
                yield train_idx, val_idx
