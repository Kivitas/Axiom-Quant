PY ?= .venv/bin/python

.PHONY: install test bench reproduce lint data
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

# Pre-fetch every pinned dataset used by the benchmarks (needs network on first run).
data:
	PYTHONPATH=. $(PY) -c "from axiom.data import fred, french; [fred.series(s) for s in (\"VIXCLS\",\"FEDFUNDS\",\"CPIAUCSL\",\"UNRATE\",\"GDPC1\",\"DGS10\",\"SP500\",\"DEXUSEU\",\"DEXJPUS\",\"DEXUSUK\",\"DTWEXBGS\",\"BAMLH0A0HYM2\")]; french.daily_factors()"
