# Horse Predictor

Prediction generation service for horse racing using trained ML models. Generates win probabilities and best bets. Part of the Haruspex microservices platform.

## Features

- Multiple model support (CatBoost, LightGBM, Keras, Stacked)
- Ensemble predictions (average across models)
- Win probability output (0-100%)
- Hierarchical JSON format (by track/race/horse)
- Best bets analysis
- Docker support

## Quick Start (Docker)

```bash
# Create directories
mkdir -p data/input data/models data/predictions

# Copy race data and model
cp -r ../scraper/output/* data/input/
cp ../trainer/models/catboost_model.cbm data/models/

# Run predictions
docker-compose up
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

```bash
# Predict with CatBoost model
python predictor_cli.py --input-dir data/input --model-path models/catboost_model.cbm --save

# Predict with LightGBM
python predictor_cli.py --model-path models/horse_racing_model_lightgbm.pkl

# Predict with Keras
python predictor_cli.py --model-path models/horse_racing_model_keras.h5
```

## Command Line Options

```
--input-dir <dir>       Directory with race JSON files
--model-path <path>     Path to trained model file
--output-path <path>    Output JSON path (default: predictions/predictions.json)
--model-type <type>     Model type (auto-detected by default)
--save                  Save predictions to JSON file
--verbose               Enable verbose logging
```

## Output Format

Predictions are saved in hierarchical JSON:

```json
{
  "Ascot": {
    "14:30": {
      "Swift Arrow": {
        "Predictions": {
          "CatBoost": "35.50"
        },
        "Avg": "35.50"
      },
      "Summary": [
        {"Horse": "Swift Arrow", "Avg": 35.50}
      ]
    }
  }
}
```

## Integration

**Data Flow:**
```
Trainer → Models → Predictor → Predictions JSON
```

**Previous Step:** [horse-trainer](../trainer)

## Docker

```bash
# With default CatBoost model
docker-compose up

# With specific model
MODEL_NAME=horse_racing_model_lightgbm.pkl docker-compose up
```

## License

MIT License

