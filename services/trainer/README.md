# Haruspex Trainer

Multi-sport ML training service supporting `field_binary` (`horse_racing`) and `multiclass` (`football`) tasks across CatBoost, LightGBM, Random Forest, and true out-of-fold Stacked Ensembles, using strict `event_id` `GroupKFold` and fold-internal preprocessing.

```bash
python services/trainer/trainer_cli.py \
  --sport football \
  --model-type all \
  --duckdb-path data/duckdb/haruspex.duckdb \
  --model-output-dir data/models \
  --n-splits 5
```
