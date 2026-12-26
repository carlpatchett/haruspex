# Horse Shared - Python Package

Shared utilities, feature definitions, and data models for the Haruspex horse racing platform.

## Installation

### Editable Install (Development)

```bash
cd shared/python
pip install -e .
```

### Regular Install

```bash
pip install horse-shared
```

## Usage

### Features

```python
from horse_shared import feature_cols, categorical_features, numeric_features

# Get all feature columns
print(feature_cols)

# Get categorical features only
print(categorical_features)
```

### Utilities

```python
from horse_shared import (
    parse_date,
    normalize,
    sp_to_decimal,
    parse_distance_beaten,
    parse_weight,
    extract_classgrade_num,
    extract_prize_money
)

# Parse dates
date = parse_date("2025-11-01")

# Normalize names
normalized = normalize("  Swift Arrow  ")  # "swift arrow"

# Convert starting prices
decimal_odds = sp_to_decimal("5/2")  # 3.5

# Parse distance beaten
lengths = parse_distance_beaten("2 1/2")  # 2.5

# Parse weight
pounds = parse_weight("9-2")  # 128 (9 stone 2 pounds)

# Extract class number
class_num = extract_classgrade_num("Class 2 Handicap")  # 2

# Extract prize money
prize = extract_prize_money("£25,000")  # 25000
```

## Module Structure

```
horse_shared/
├── __init__.py        # Package exports
├── features.py        # Feature column definitions
└── utils.py           # Utility functions
```

### features.py

Defines standard feature sets:
- `feature_cols`: All features used for ML
- `categorical_features`: Features with categorical data
- `numeric_features`: Features with numeric data
- `exclude_from_training`: Features to exclude (target leakage, identifiers)
- `hydrated_features`: Features only available after hydration

### utils.py

Common utility functions:
- `parse_date()`: Parse date strings
- `normalize()`: Normalize names/strings for comparison
- `sp_to_decimal()`: Convert fractional odds to decimal
- `parse_distance_beaten()`: Parse distance beaten to numeric
- `parse_weight()`: Parse weight to pounds
- `extract_classgrade_num()`: Extract class number
- `extract_prize_money()`: Extract prize money value
- `parse_race_distance()`: Convert distance to furlongs
- `safe_float()`, `safe_int()`: Safe type conversion
- `parse_section_label()`: Parse sectional timing labels
- `get_race_key()`: Generate race identifier

## Development

### Setup

```bash
cd shared/python
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black horse_shared/
```

### Type Checking

```bash
mypy horse_shared/
```

## Integration with Services

This package is used by:
- **horse-hydrator**: Uses utils for data parsing and feature definitions
- **horse-trainer**: Uses feature definitions for model training
- **horse-predictor**: Uses feature definitions and utils for predictions

## Versioning

Current version: **0.1.0**

This package follows [Semantic Versioning](https://semver.org/).

## License

MIT License

