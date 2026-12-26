# Haruspex Predictor

Multi-sport calibrated inference service that loads self-contained `.joblib` `ModelBundle`s, hydrates raw upcoming events against historical lookback context via `haruspex_shared.hydration`, normalizes probabilities to `100.00%` per event, and ranks market-odds value edges.

```bash
python services/predictor/predictor_cli.py \
  --input-dir data/raw/football \
  --model-path data/models/football_stacked.joblib \
  --output-path data/predictions/football_predictions.json \
  --status-filter scheduled
```
