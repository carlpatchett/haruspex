# Haruspex Trainer & Walk-Forward Backtester

Multi-sport ML training and walk-forward backtesting service supporting `field_binary` (`horse_racing`) and `multiclass` (`football`) tasks across CatBoost, LightGBM, Random Forest, and true out-of-fold Stacked Ensembles. Uses strict chronological expanding-window validation (`ChronologicalEventSplit`), fold-internal preprocessing, post-hoc OOF temperature calibration, market-baseline scoring, and DuckDB `model_registry` + `pipeline_runs` catalog registration.

```bash
# Train & register calibrated models (default: walk_forward CV)
haruspex-train \
  --sport football \
  --model-type all \
  --cv-strategy walk_forward \
  --odds-mode blended \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --model-output-dir data/models \
  --n-splits 4

# Out-of-sample walk-forward backtest (fundamental non-circular edge vs. market odds)
haruspex-backtest \
  --sport football \
  --model-type random_forest \
  --odds-mode fundamental \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --n-splits 4 \
  --output-json data/reports/football_backtest.json \
  --output-markdown data/reports/football_backtest.md
```
