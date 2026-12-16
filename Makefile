.PHONY: install install-dev lint test spike odds-log ingest-smoke ingest-bulk ingest-all consolidate stage-a stage-b stage-c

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

ingest-smoke:
	$(PYTHON) scripts/ingest_nba.py --seasons 2026-27 --limit 3

ingest-bulk:
	$(PYTHON) scripts/ingest_nba.py --seasons all --bulk-only

ingest-all:
	$(PYTHON) scripts/ingest_nba.py --seasons all

consolidate:
	$(PYTHON) scripts/ingest_nba.py --consolidate-only

stage-a:
	$(PYTHON) scripts/build_stage_a.py

stage-b:
	$(PYTHON) scripts/build_stage_b.py

stage-c:
	$(PYTHON) scripts/train_stage_c.py
