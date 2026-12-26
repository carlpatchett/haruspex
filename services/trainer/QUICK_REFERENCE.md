# Horse Trainer - Quick Reference

## Train All Models (Recommended)

```bash
# MotherDuck (cloud)
python trainer_cli.py --model-type all --duckdb-path md:horse_racing

# Local DuckDB
python trainer_cli.py --model-type all --duckdb-path ../hydrator/hydrated_races_v2.duckdb
```

## View Results

```bash
# View comparison report
python view_comparison.py

# Export to CSV
python view_comparison.py --export-csv
```

## Train Individual Models

```bash
python trainer_cli.py --model-type catboost      # Default, ~20 min
python trainer_cli.py --model-type lightgbm      # Fast, ~10 min
python trainer_cli.py --model-type random_forest # Baseline, ~15 min
python trainer_cli.py --model-type keras         # Neural net, ~60 min (CPU)
python trainer_cli.py --model-type stacked       # Best accuracy, requires base models
```

## Feature Selection

```bash
# Essential features only (faster)
--feature-groups core,form

# Full feature set
--feature-groups core,form,market,connections,course,sectionals,context,changes,head_to_head,running_style

# From config file
--features-config features.yaml
```

## Cross-Validation

```bash
--n-splits 10           # More robust (default: 5)
--seed 123              # Different random seed (default: 42)
```

## Output Files

| Model | File Location |
|-------|---------------|
| CatBoost | `models/catboost_model.cbm` |
| LightGBM | `models/horse_racing_model_lightgbm.pkl` |
| Random Forest | `models/horse_racing_model_random_forest.pkl` |
| Keras | `models/horse_racing_model_keras.h5` |
| Stacked | `models/stacked_meta_model.joblib` |
| Comparison | `models/model_comparison.json` |

## Key Metrics

| Metric | Meaning | Goal | Typical Range |
|--------|---------|------|---------------|
| **Accuracy** | % correct predictions | Higher | 30-36% |
| **ROC-AUC** | Ranking quality | Higher | 0.70-0.76 |
| **LogLoss** | Confidence calibration | Lower | 0.62-0.68 |

**Primary metric:** ROC-AUC (how well model ranks horses)

## Model Comparison

| Model | Best For | Speed | Typical ROC-AUC |
|-------|----------|-------|-----------------|
| **Stacked** | Maximum accuracy | Slow | ~0.76 |
| **CatBoost** | Categorical features | Medium | ~0.75 |
| **LightGBM** | Fast iterations | Fast | ~0.73 |
| **Random Forest** | Baseline | Medium | ~0.70 |
| **Keras** | Complex patterns | Slow | ~0.74 |

## Common Commands

```bash
# Production: Train everything with full features
python trainer_cli.py --model-type all

# Development: Quick iteration
python trainer_cli.py --model-type all --feature-groups core,form --n-splits 3

# Testing: Single model
python trainer_cli.py --model-type lightgbm

# Custom: Specific setup
python trainer_cli.py --model-type all --n-splits 10 --seed 456 --model-output-dir experiments/run_001
```

## Workflow

1. **Train**: `python trainer_cli.py --model-type all`
2. **Review**: `python view_comparison.py`
3. **Deploy**: Use best model with horse-predictor
4. **Monitor**: Track prediction accuracy
5. **Retrain**: Periodically with new data

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Out of memory | Use `--feature-groups core,form` or `--n-splits 3` |
| Too slow | Skip Keras or use `--n-splits 3` |
| Stacked fails | Train with `--model-type all` (trains base models first) |
| TensorFlow missing | Keras will be skipped automatically |

## Environment Variables

```bash
export MOTHERDUCK_TOKEN=your_token        # For MotherDuck access
export DUCKDB_PATH=md:horse_racing        # Default data source
export MODEL_TYPE=all                     # Default model type
export N_SPLITS=5                         # Default CV folds
export SEED=42                            # Default random seed
```

## Next Steps

📖 [Full Documentation](README.md)  
📖 [Complete Usage Guide](USAGE_GUIDE.md)  
📖 [Feature Configuration](feature_config.py)

