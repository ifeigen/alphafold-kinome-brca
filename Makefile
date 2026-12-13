.PHONY: test smoke run-all

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
SEED_ENV := PYTHONHASHSEED=20261213

test:
	$(SEED_ENV) $(PYTEST) -v tests/

smoke:
	$(SEED_ENV) $(PYTHON) -m src.run_pipeline --mode smoke

run-all:
	$(SEED_ENV) $(PYTHON) -m src.run_pipeline --mode full
