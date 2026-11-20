PY ?= .venv/bin/python

.PHONY: install test bench reproduce lint
install:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

# Re-run every benchmark and rebuild figures + docs/RESULTS.md from the recorded JSON.
bench:
	PYTHONPATH=. $(PY) benchmarks/run_all.py

reproduce: bench
	PYTHONPATH=. $(PY) scripts/build_report.py
