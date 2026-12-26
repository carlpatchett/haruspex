DOTNET ?= dotnet
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST ?= $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
RUFF ?= $(shell if [ -x .venv/bin/ruff ]; then echo .venv/bin/ruff; else echo ruff; fi)
MYPY ?= $(shell if [ -x .venv/bin/mypy ]; then echo .venv/bin/mypy; else echo mypy; fi)

.PHONY: build lint test test-dotnet test-python demo-racing demo-football demo-tennis backtest-football backtest-tennis backtest-racing status serve clean

build:
	$(DOTNET) build Haruspex.sln

lint:
	$(RUFF) check shared/python services tests/python
	$(MYPY) --config-file pyproject.toml shared/python services

test-dotnet:
	$(DOTNET) test Haruspex.sln

test-python:
	$(PYTEST) tests/python -v

test: test-dotnet lint test-python

demo-racing:
	$(DOTNET) run --project services/scraper -- \
		--provider sample-racing \
		--start-date 2025-10-01 \
		--end-date 2025-10-15 \
		--output data/raw \
		--option include_upcoming=true
	$(PYTHON) -m haruspex_hydrator.cli \
		--sport horse_racing \
		--input-dir data/raw \
		--output-dir data/hydrated \
		--duckdb-path data/duckdb/haruspex.duckdb
	$(PYTHON) -m haruspex_trainer.cli \
		--sport horse_racing \
		--model-type all \
		--cv-strategy walk_forward \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-output-dir data/models \
		--n-splits 4
	$(PYTHON) -m haruspex_predictor.cli \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-path data/models/horse_racing_stacked.joblib \
		--output-path data/predictions/horse_racing_predictions.json \
		--status-filter scheduled

demo-football:
	$(DOTNET) run --project services/scraper -- \
		--provider football-csv \
		--input shared/samples/football_matches.csv \
		--output data/raw
	$(PYTHON) -m haruspex_hydrator.cli \
		--sport football \
		--input-dir data/raw \
		--output-dir data/hydrated \
		--duckdb-path data/duckdb/haruspex.duckdb
	$(PYTHON) -m haruspex_trainer.cli \
		--sport football \
		--model-type all \
		--cv-strategy walk_forward \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-output-dir data/models \
		--n-splits 4
	$(PYTHON) -m haruspex_predictor.cli \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-path data/models/football_stacked.joblib \
		--output-path data/predictions/football_predictions.json \
		--status-filter scheduled

demo-tennis:
	$(DOTNET) run --project services/scraper -- \
		--provider tennis-csv \
		--input shared/samples/tennis_matches.csv \
		--output data/raw
	$(PYTHON) -m haruspex_hydrator.cli \
		--sport tennis \
		--input-dir data/raw \
		--output-dir data/hydrated \
		--duckdb-path data/duckdb/haruspex.duckdb
	$(PYTHON) -m haruspex_trainer.cli \
		--sport tennis \
		--model-type all \
		--cv-strategy walk_forward \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-output-dir data/models \
		--n-splits 4
	$(PYTHON) -m haruspex_predictor.cli \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--model-path data/models/tennis_stacked.joblib \
		--output-path data/predictions/tennis_predictions.json \
		--status-filter scheduled

backtest-football:
	$(PYTHON) -m haruspex_trainer.backtest_cli \
		--sport football \
		--model-type random_forest \
		--odds-mode fundamental \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--n-splits 4 \
		--output-json data/reports/football_backtest.json \
		--output-markdown data/reports/football_backtest.md

backtest-tennis:
	$(PYTHON) -m haruspex_trainer.backtest_cli \
		--sport tennis \
		--model-type random_forest \
		--odds-mode fundamental \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--n-splits 4 \
		--output-json data/reports/tennis_backtest.json \
		--output-markdown data/reports/tennis_backtest.md

backtest-racing:
	$(PYTHON) -m haruspex_trainer.backtest_cli \
		--sport horse_racing \
		--model-type random_forest \
		--odds-mode fundamental \
		--duckdb-path data/duckdb/haruspex.duckdb \
		--n-splits 4 \
		--output-json data/reports/horse_racing_backtest.json \
		--output-markdown data/reports/horse_racing_backtest.md

status:
	$(PYTHON) -m haruspex_shared.catalog --duckdb-path data/duckdb/haruspex.duckdb

serve:
	$(PYTHON) -m haruspex_api.app

clean:
	rm -rf data/raw data/hydrated data/quarantine data/duckdb data/models data/predictions data/reports
