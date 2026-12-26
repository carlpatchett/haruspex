# Horse Trainer

Machine learning model training service for horse racing predictions. Trains multiple model types from hydrated data. Part of the Haruspex microservices platform.

## Features

- **Train All Models at Once**: Automatically train and compare all available models
- Multiple ML algorithms: CatBoost, LightGBM, XGBoost, Random Forest, Keras/TensorFlow
- Stacked ensemble meta-model
- Cross-validation with GroupKFold (prevents data leakage)
- Automatic model comparison and best model recommendation
- Automatic feature selection
- Model serialization with metadata
- GPU support for neural networks
- Docker support

📖 **[Complete Usage Guide](USAGE_GUIDE.md)** - Detailed guide on finding the best model for your data

## Quick Start (MotherDuck Cloud)

```bash
# Create models directory
mkdir -p models

# Train all models and find the best one (RECOMMENDED)
python trainer_cli.py --model-type all --duckdb-path md:horse_racing

# Train a specific model (CatBoost)
python trainer_cli.py --duckdb-path md:horse_racing

# Or use Docker
docker-compose up
```

## Quick Start (Local DuckDB)

```bash
# Ensure you have a local DuckDB file from horse-hydrator
# Train all models and compare (RECOMMENDED)
python trainer_cli.py --model-type all --duckdb-path ../hydrator/hydrated_races_v2.duckdb

# Or train a specific model
python trainer_cli.py --duckdb-path ../hydrator/hydrated_races_v2.duckdb
```

## Local Development

### Setup

```bash
python3 -m venv venv
source venv/bin/activate

pip install -e ../../shared/python
pip install -r requirements.txt
```

### Usage

**MotherDuck Cloud Database (Default):**
```bash
# Train all models and compare performance (RECOMMENDED)
python trainer_cli.py --model-type all --duckdb-path md:horse_racing

# Train CatBoost from MotherDuck
python trainer_cli.py --duckdb-path md:horse_racing

# Train LightGBM
python trainer_cli.py --model-type lightgbm --duckdb-path md:horse_racing

# Train with specific feature groups
python trainer_cli.py --feature-groups core,form,market,connections

# Train Keras neural network
python trainer_cli.py --model-type keras

# Train stacked ensemble (requires base models first)
python trainer_cli.py --model-type stacked

# Custom cross-validation
python trainer_cli.py --n-splits 10 --seed 123
```

**Local DuckDB File:**
```bash
python trainer_cli.py --duckdb-path hydrated_races_v2.duckdb
```

**JSON Files (Legacy):**
```bash
python trainer_cli.py --data-dir output_hydrated
```

## Supported Models

### CatBoost
- Gradient boosting with native categorical feature support
- Best for tabular data with mixed types
- Output: `catboost_model.cbm`, `catboost_model.joblib`

### LightGBM
- Fast gradient boosting
- Memory efficient
- Output: `horse_racing_model_lightgbm.pkl`

### Random Forest
- Ensemble of decision trees
- Good baseline model
- Output: `horse_racing_model_random_forest.pkl`

### Keras/TensorFlow
- Deep neural network
- Requires GPU for reasonable training time
- Output: `horse_racing_model_keras.h5`, encoders in `encoders/`

### Stacked Ensemble
- Meta-model combining predictions from base models
- Requires trained base models (CatBoost, LightGBM, etc.)
- Output: `stacked_meta_model.joblib`

## Command Line Options

```
--model-type <type>        Model to train: catboost, lightgbm, keras, random_forest, stacked, all
                           Use 'all' to train all models and compare performance (default: catboost)
--duckdb-path <path>       Path to DuckDB: md:horse_racing (MotherDuck) or local .duckdb file (default: md:horse_racing)
--data-dir <dir>           Directory with hydrated JSON files (fallback if no DuckDB)
--feature-groups <groups>  Comma-separated feature groups (e.g., core,form,market) - default: all
--features-config <file>   Path to YAML/JSON feature configuration file
--model-output-dir <dir>   Output directory for models (default: models)
--n-splits <n>             Cross-validation splits (default: 5)
--seed <n>                 Random seed (default: 42)
--verbose                  Enable verbose logging
```

## Training All Models (Recommended)

To find the best model for your data, use the `--model-type all` option:

```bash
python trainer_cli.py --model-type all --duckdb-path md:horse_racing
```

This will:
1. Train all available models (CatBoost, LightGBM, Random Forest, Keras if available)
2. Perform cross-validation on each model
3. Train the stacked ensemble using the base models
4. Compare all models and identify the best performer
5. Save a detailed comparison report to `models/model_comparison.json`

**Example Output:**
```
MODEL COMPARISON REPORT
================================================================================

Model           Accuracy     ROC-AUC      LogLoss      Time       Status    
--------------------------------------------------------------------------------
stacked         0.3612 ±0.0234 0.7589 ±0.0145 0.6234 ±0.0234 5.2m       success    
catboost        0.3567 ±0.0198 0.7512 ±0.0167 0.6289 ±0.0267 18.5m      success    
lightgbm        0.3398 ±0.0223 0.7345 ±0.0189 0.6401 ±0.0245 8.3m       success    
random_forest   0.3156 ±0.0267 0.7089 ±0.0234 0.6678 ±0.0301 12.1m      success    

================================================================================
BEST MODEL: STACKED
================================================================================
  Accuracy:  0.3612 (±0.0234)
  ROC-AUC:   0.7589 (±0.0145)
  LogLoss:   0.6234 (±0.0234)
  Time:      5.2m

✓ Detailed results saved to models/model_comparison.json

🏆 Recommended model for predictions: STACKED
```

### Viewing Comparison Results

After training, you can view the results anytime using the comparison viewer:

```bash
# View the latest comparison results
python view_comparison.py

# View results from a specific file
python view_comparison.py --results-file models/model_comparison.json

# Show ranking by a specific metric
python view_comparison.py --metric mean_accuracy

# Export results to CSV for further analysis
python view_comparison.py --export-csv
```

The comparison results are also saved to `models/model_comparison.json` for programmatic access.

## Feature Groups

The trainer supports configurable feature selection based on proven racing indicators:

| Group | Description | Features |
|-------|-------------|----------|
| **core** | Official ratings, class, rank | 11 features |
| **form** | Recent performance, strike rates | 20 features |
| **course** | Track/distance/going specific | 12 features |
| **connections** | Jockey/trainer partnerships | 16 features |
| **market** | Betting market indicators | 6 features |
| **sectionals** | Pace and speed analysis | 8 features |
| **context** | Field composition, draw, weight | 17 features |
| **changes** | Equipment and situational changes | 6 features |
| **head_to_head** | Previous meetings | 2 features |
| **running_style** | Style and trip characteristics | 9 features |

**Total: 100+ features** available across all groups.

### Feature Configuration Examples

**Use specific groups:**
```bash
python trainer_cli.py --feature-groups core,form,market
```

**Create a config file** (`features.yaml`):
```yaml
enabled_groups:
  - core
  - form
  - market
  - connections
```

Then use it:
```bash
python trainer_cli.py --features-config features.yaml
```

## Model Performance

Expected metrics with full feature set (MacBook Pro 13-inch):

| Model | Accuracy | ROC-AUC | Training Time |
|-------|----------|---------|---------------|
| CatBoost | ~0.35 | ~0.75 | ~20 min |
| LightGBM | ~0.33 | ~0.73 | ~10 min |
| Random Forest | ~0.30 | ~0.70 | ~15 min |
| Keras | ~0.34 | ~0.74 | ~60 min (CPU) |
| Stacked | ~0.36 | ~0.76 | Base + 5 min |

Note: Horse racing is inherently difficult to predict. 35% accuracy is good performance.

## Docker

### CPU Training

```bash
docker-compose up trainer
```

### GPU Training (Keras)

```bash
# Requires NVIDIA Docker runtime
docker-compose up trainer-gpu
```

## Cross-Validation Strategy

Uses **GroupKFold** by race_id to prevent data leakage:
- Races (not individual runners) are split into folds
- All runners from a race stay together
- Prevents training on horses that race in the test set

## MotherDuck Cloud Database

MotherDuck provides cloud-hosted DuckDB with easy access from anywhere.

### Setup

1. Create a MotherDuck account at [motherduck.com](https://motherduck.com)
2. Get your authentication token
3. Set environment variable:
   ```bash
   export MOTHERDUCK_TOKEN=your_token_here
   ```
4. Use MotherDuck in training:
   ```bash
   python trainer_cli.py --duckdb-path md:horse_racing
   ```

### Benefits

- **Cloud Access:** Train from anywhere without moving data
- **Shared Data:** Multiple team members can use the same database
- **Fast Queries:** DuckDB's columnar format is optimized for analytics
- **No Setup:** No need to copy large JSON files locally

## Migration Guide

### From Old Version (JSON-based)

The trainer has been updated to work with the new DuckDB V2 schema from horse-hydrator.

**What Changed:**
- Default data source is now DuckDB (MotherDuck or local)
- New schema uses snake_case (`horse_name`, `winner`) instead of PascalCase (`Name`, `Winner`)
- Feature selection is now configurable via groups
- 100+ features available (up from ~47)

**Migration Steps:**

1. **Re-hydrate your data** with the latest horse-hydrator:
   ```bash
   cd ../hydrator
   python hydrator_cli.py --input-dir ../scraper/output
   ```
   This creates `hydrated_races_v2.duckdb` with the new schema.

2. **Update trainer** (already done if you're reading this):
   ```bash
   cd ../trainer
   pip install -r requirements.txt  # Installs duckdb>=1.0.0, pyyaml
   ```

3. **Train with new data source:**
   ```bash
   # MotherDuck (if uploaded)
   python trainer_cli.py --duckdb-path md:horse_racing
   
   # Local DuckDB
   python trainer_cli.py --duckdb-path ../hydrator/hydrated_races_v2.duckdb
   
   # JSON fallback (still works)
   python trainer_cli.py --data-dir output_hydrated
   ```

**Compatibility:**
- Old JSON files still work via `--data-dir`
- Old DuckDB V1 schema not supported (re-hydrate with V2)
- Model output format unchanged (predictor compatibility maintained)

## Integration

**Data Flow:**
```
Scraper → Hydrator → DuckDB V2 → Trainer → Models → Predictor
                        ↓
                   MotherDuck
```

**Previous Step:** [horse-hydrator](../hydrator)  
**Next Step:** [horse-predictor](../predictor)

## Troubleshooting

### Out of memory

Reduce dataset size or increase Docker memory:
```yaml
deploy:
  resources:
    limits:
      memory: 8G
```

### CatBoost training slow

Reduce iterations or depth in `train_model_catboost.py`:
```python
iterations=300  # default: 500
depth=5         # default: 6
```

### Keras requires GPU

Either:
- Use GPU Dockerfile: `docker-compose up trainer-gpu`
- Reduce model complexity
- Use CPU-friendly models (CatBoost, LightGBM)

## License

MIT License

