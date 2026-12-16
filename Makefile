.PHONY: install install-dev lint test spike odds-log

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

install:
	$(PIP) install -e ".[dev]"

install-all:
	$(PIP) install -e ".[ml,app,dev]"

lint:
	$(RUFF) check src tests scripts

test:
	$(PYTEST)

spike:
	$(PYTHON) scripts/data_feasibility_spike.py
	$(PYTHON) scripts/test_gamerotation.py

odds-log:
	$(PYTHON) -m nba_sgp.ingestion.odds_logger
