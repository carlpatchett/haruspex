# Horse Shared

Shared libraries, schemas, and utilities for the Haruspex horse racing platform.

## Overview

This repository contains code and schemas shared across all Haruspex microservices, ensuring consistency and reducing duplication.

## Contents

### 1. JSON Schemas (`/schemas`)

Defines data contracts between services:

- **`race_schema.json`** - Structure of scraped race data
- **`hydrated_race_schema.json`** - Structure of hydrated race data with features
- **`prediction_schema.json`** - Structure of prediction output

### 2. Python Package (`/python`)

Shared Python utilities and feature definitions:

```bash
cd python
pip install -e .
```

See [python/README.md](python/README.md) for details.

### 3. Canonical C# Models

Canonical `.NET 9` models (`Race`, `Runner`) matching `schemas/race_schema.json` live in `services/scraper/Models/`.

## Usage

### Python Services

Install the Python package in your service:

```bash
pip install -e ../../shared/python
```

Then import in your code:

```python
from horse_shared import feature_cols, parse_date, normalize
```

### Schema Validation

Validate JSON data against schemas:

```python
import json
import jsonschema

# Load schema
with open('shared/schemas/race_schema.json') as f:
    schema = json.load(f)

# Validate data
with open('race_data.json') as f:
    data = json.load(f)

jsonschema.validate(instance=data, schema=schema)
```

## Services Using This Library

- **services/scraper** - Emits JSON matching `race_schema.json`
- **services/hydrator** - Uses Python utilities and schemas
- **services/trainer** - Uses feature definitions
- **services/predictor** - Uses feature definitions and utilities

## Development

### Adding New Features

1. Update `/python/horse_shared/features.py`
2. Update schemas if data structure changes
3. Bump version in `pyproject.toml`
4. Update dependent services

### Schema Changes

When modifying schemas:
1. Update the schema file
2. Validate existing data against new schema
3. Update services that produce/consume the data
4. Document breaking changes

### Versioning

This repository uses [Semantic Versioning](https://semver.org/):
- **MAJOR**: Breaking changes (schema field removal/rename)
- **MINOR**: New features (new schema fields, new utilities)
- **PATCH**: Bug fixes

Current version: **0.1.0**

## Directory Structure

```
shared/
├── schemas/                    # JSON schemas
│   ├── race_schema.json
│   ├── hydrated_race_schema.json
│   └── prediction_schema.json
├── python/                     # Python package
│   ├── horse_shared/
│   │   ├── __init__.py
│   │   ├── features.py
│   │   └── utils.py
│   ├── pyproject.toml
│   └── README.md
└── README.md
```

## Testing

### Python Package

```bash
cd python
pytest tests/
```

### Schema Validation

Test schemas against sample data:

```bash
# Install jsonschema validator
npm install -g ajv-cli

# Validate
ajv validate -s schemas/race_schema.json -d sample_race.json
```

## Contributing

1. Make changes in a feature branch
2. Add tests for new functionality
3. Update documentation
4. Submit pull request

## License

MIT License

