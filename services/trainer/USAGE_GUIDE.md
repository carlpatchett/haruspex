# Horse Trainer - Complete Usage Guide

## Finding the Best Model

The recommended workflow to find the best model for predicting horse racing winners:

### Step 1: Train All Models

```bash
# Using MotherDuck (cloud)
python trainer_cli.py --model-type all --duckdb-path md:horse_racing

# Using local DuckDB file
python trainer_cli.py --model-type all --duckdb-path ../hydrator/hydrated_races_v2.duckdb

# With specific feature groups (faster training)
python trainer_cli.py --model-type all --feature-groups core,form,market
```

This will:
- Train CatBoost, LightGBM, Random Forest, and Keras (if TensorFlow is installed)
- Perform 5-fold cross-validation on each model
- Train a stacked ensemble combining the best base models
- Compare all models and identify the winner
- Save detailed results to `models/model_comparison.json`

### Step 2: Review Results

```bash
# View the comparison report
python view_comparison.py

# See ranking by accuracy
python view_comparison.py --metric mean_accuracy

# Export to CSV for further analysis
python view_comparison.py --export-csv
```

### Step 3: Use the Best Model

The best model is identified at the end of training and saved in the `models/` directory. The comparison report will tell you which model performed best.

Example output:
```
🏆 Recommended model for predictions: STACKED
```

The model files will be in:
- CatBoost: `models/catboost_model.cbm` (and `.joblib` metadata)
- LightGBM: `models/horse_racing_model_lightgbm.pkl`
- Random Forest: `models/horse_racing_model_random_forest.pkl`
- Keras: `models/horse_racing_model_keras.h5`
- Stacked: `models/stacked_meta_model.joblib`

## Training Individual Models

If you want to train just one model type:

```bash
# CatBoost (default)
python trainer_cli.py

# LightGBM
python trainer_cli.py --model-type lightgbm

# Random Forest
python trainer_cli.py --model-type random_forest

# Keras (requires TensorFlow)
python trainer_cli.py --model-type keras

# Stacked Ensemble (requires base models trained first)
python trainer_cli.py --model-type stacked
```

## Feature Selection

### Using All Features (Default)

```bash
python trainer_cli.py --model-type all
```

### Using Specific Feature Groups

```bash
# Essential features only (faster training)
python trainer_cli.py --model-type all --feature-groups core,form

# Include market data
python trainer_cli.py --model-type all --feature-groups core,form,market,connections

# All feature groups explicitly
python trainer_cli.py --model-type all --feature-groups core,form,course,connections,market,sectionals,context,changes,head_to_head,running_style
```

### Using a Configuration File

Create `features.yaml`:
```yaml
enabled_groups:
  - core
  - form
  - market
  - connections
```

Then use it:
```bash
python trainer_cli.py --model-type all --features-config features.yaml
```

## Cross-Validation Options

```bash
# Use 10 folds instead of default 5 (more robust, slower)
python trainer_cli.py --model-type all --n-splits 10

# Use a different random seed
python trainer_cli.py --model-type all --seed 123

# Custom output directory
python trainer_cli.py --model-type all --model-output-dir my_models
```

## Understanding the Metrics

The comparison report shows three key metrics:

### Accuracy
- Percentage of correct winner predictions
- **Higher is better**
- Horse racing is inherently difficult; 35% accuracy is good performance
- Typical range: 30-36%

### ROC-AUC (Area Under ROC Curve)
- Measures how well the model ranks horses (probability discrimination)
- **Higher is better**
- Range: 0.5 (random) to 1.0 (perfect)
- Typical range: 0.70-0.76

### LogLoss (Logarithmic Loss)
- Measures prediction confidence calibration
- **Lower is better**
- Penalizes confident wrong predictions
- Typical range: 0.62-0.68

**Primary metric:** ROC-AUC is typically the most important for horse racing, as it measures how well the model ranks horses relative to each other.

## Model Selection Guide

### CatBoost
- **Best for:** Categorical features (jockey, trainer, track names)
- **Pros:** Handles categories natively, good accuracy, interpretable
- **Cons:** Slower training (~20 minutes)
- **Use when:** You have strong categorical features

### LightGBM
- **Best for:** Fast training with good performance
- **Pros:** Fast (~10 minutes), memory efficient, good accuracy
- **Cons:** Requires encoding categorical features
- **Use when:** You need quick iterations or have limited resources

### Random Forest
- **Best for:** Baseline comparison
- **Pros:** Stable, easy to understand, good feature importance
- **Cons:** Usually lower accuracy than boosting methods
- **Use when:** You want a simple, interpretable baseline

### Keras/Neural Network
- **Best for:** Complex non-linear patterns
- **Pros:** Can learn complex relationships, flexible architecture
- **Cons:** Slow on CPU (~60 min), requires more data, less interpretable
- **Use when:** You have GPU access and lots of training data

### Stacked Ensemble
- **Best for:** Maximum accuracy
- **Pros:** Usually the best performer, combines strengths of all models
- **Cons:** More complex to deploy, slower predictions
- **Use when:** Accuracy is critical and you can afford the complexity

## Example Workflow

### For Production (Best Accuracy)
```bash
# 1. Train all models with all features
python trainer_cli.py --model-type all --duckdb-path md:horse_racing

# 2. Review results
python view_comparison.py

# 3. Use the recommended model (usually stacked or catboost)
# Deploy the best model with your predictor service
```

### For Development (Fast Iteration)
```bash
# 1. Train with limited features
python trainer_cli.py --model-type all --feature-groups core,form --n-splits 3

# 2. Review results
python view_comparison.py

# 3. Iterate on feature engineering
```

### For Testing New Features
```bash
# 1. Create feature config
cat > test_features.yaml << EOF
enabled_groups:
  - core
  - form
  - market
  - your_new_feature_group
EOF

# 2. Train with new features
python trainer_cli.py --model-type all --features-config test_features.yaml

# 3. Compare with baseline
python view_comparison.py
```

## Troubleshooting

### "Out of memory" errors
```bash
# Reduce features
python trainer_cli.py --model-type all --feature-groups core,form

# Or reduce cross-validation folds
python trainer_cli.py --model-type all --n-splits 3
```

### "TensorFlow not available"
Keras model will be automatically skipped. Install TensorFlow if you want to train neural networks:
```bash
pip install tensorflow>=2.15.0
```

### Training is too slow
```bash
# Skip Keras (slowest)
python trainer_cli.py --model-type catboost  # Just train CatBoost

# Or use fewer CV folds
python trainer_cli.py --model-type all --n-splits 3

# Or use fewer features
python trainer_cli.py --model-type all --feature-groups core,form
```

### Stacked model fails
Stacked model requires base models to be trained first:
```bash
# The --model-type all option handles this automatically
# But if training individually, do this:
python trainer_cli.py --model-type catboost
python trainer_cli.py --model-type lightgbm
python trainer_cli.py --model-type random_forest
python trainer_cli.py --model-type stacked
```

## Integration with Predictor

Once you've identified the best model, use it with the horse-predictor service:

```bash
cd ../predictor

# Use the best model (e.g., stacked)
python predictor_cli.py --model-path ../trainer/models/stacked_meta_model.joblib

# Or specify the model type
python predictor_cli.py --model-type stacked
```

## Performance Benchmarks

Expected results on MacBook Pro 13-inch (2017) with ~50,000 races:

| Model | Accuracy | ROC-AUC | Training Time | Memory |
|-------|----------|---------|---------------|--------|
| CatBoost | ~0.35 | ~0.75 | ~20 min | ~4 GB |
| LightGBM | ~0.33 | ~0.73 | ~10 min | ~2 GB |
| Random Forest | ~0.30 | ~0.70 | ~15 min | ~3 GB |
| Keras | ~0.34 | ~0.74 | ~60 min (CPU) | ~4 GB |
| Stacked | ~0.36 | ~0.76 | Base + 5 min | ~5 GB |

**Note:** Performance varies based on:
- Data quality and quantity
- Feature selection
- Cross-validation folds
- Hardware specifications

## Advanced Usage

### Programmatic Access

```python
import json

# Load comparison results
with open('models/model_comparison.json', 'r') as f:
    results = json.load(f)

# Get best model
best_model = results['best_model']
best_auc = results['results'][best_model]['mean_roc_auc']

print(f"Best model: {best_model} with ROC-AUC: {best_auc:.4f}")

# Access all model results
for model_name, metrics in results['results'].items():
    if metrics['status'] == 'success':
        print(f"{model_name}: {metrics['mean_accuracy']:.4f} accuracy")
```

### Custom Model Comparison Script

```python
from train_all_models import ModelTrainer

# Create custom trainer
trainer = ModelTrainer(
    data_source='md:horse_racing',
    model_output_dir='experiments/run_001',
    n_splits=10,
    seed=42,
    feature_groups='core,form,market'
)

# Run training and comparison
best_model = trainer.run(include_stacked=True)

print(f"Best model: {best_model}")
```

## Next Steps

1. **Train models**: `python trainer_cli.py --model-type all`
2. **Review results**: `python view_comparison.py`
3. **Deploy best model**: Use with horse-predictor service
4. **Monitor performance**: Track predictions vs actual results
5. **Retrain periodically**: Update models with new race data

For more information, see:
- [README.md](README.md) - Full documentation
- [Feature Configuration](feature_config.py) - Available features
- [Horse Predictor](../predictor/README.md) - Using trained models

