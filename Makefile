DOTNET ?= dotnet
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)

.PHONY: build test test-dotnet test-python demo-racing demo-football clean

build:
	$(DOTNET) build Haruspex.sln

test-dotnet:
	$(DOTNET) test Haruspex.sln

test-python:
	$(PYTEST) tests/python -v

test: test-dotnet test-python

demo-racing:
	$(DOTNET) run --project services/scraper -- \
		--provider sample-racing \
		--start-date 2025-10-01 \
		--end-date 2025-10-15 \
		--output data/raw \
		--option include_upcoming=true
	$(PYTHON) services/hydrator/hydrator_cli.py \
		--sport horse_racing \
		--input-dir data/raw \
		--output-dir data/hydrated \
		--duckdb-path data/duckdb/haruspex.duckdb
	$(PYTHON) services/trainer/trainer_cli.py \
		--sport horse_racing \
		--model-type all \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-output-dir data/models \
		--n-splits 4
	$(PYTHON) services/predictor/predictor_cli.py \
		--input-dir data/raw/horse_racing \
		--model-path data/models/horse_racing_stacked.joblib \
		--output-path data/predictions/horse_racing_predictions.json \
		--status-filter scheduled

demo-football:
	$(DOTNET) run --project services/scraper -- \
		--provider football-csv \
		--input shared/samples/football_matches.csv \
		--output data/raw
	$(PYTHON) services/hydrator/hydrator_cli.py \
		--sport football \
		--input-dir data/raw \
		--output-dir data/hydrated \
		--duckdb-path data/duckdb/haruspex.duckdb
	$(PYTHON) services/trainer/trainer_cli.py \
		--sport football \
		--model-type all \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-output-dir data/models \
		--n-splits 4
	$(PYTHON) services/predictor/predictor_cli.py \
		--input-dir data/raw/football \
		--model-path data/models/football_stacked.joblib \
		--output-path data/predictions/football_predictions.json \
		--status-filter scheduled

clean:
	rm -rf data/raw data/hydrated data/duckdb data/models data/predictions
