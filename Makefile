PY ?= .venv/bin/python

.PHONY: install install-all test test-fast lint engine papers docs app bench reproduce data ci

install:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

install-all:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,verify,app,quantum]"

test:
	$(PY) -m pytest

test-fast:
	$(PY) -m pytest -m "not slow" \
		--ignore=tests/test_app_e2e.py \
		--ignore=tests/test_app_e2e_v3.py \
		--ignore=tests/test_app_frontend.py \
		--ignore=tests/test_app_frontend_v2.py \
		--ignore=tests/test_app_frontend_v3.py

lint:
	$(PY) -m ruff check .

engine:
	cargo test --manifest-path engine/Cargo.toml

papers:
	PYTHONPATH=. $(PY) scripts/build_papers.py --no-compile

docs:
	PYTHONPATH=. $(PY) scripts/build_docs_site.py

app:
	$(PY) -m axiom.app --port 8765

# Re-run every benchmark and rebuild figures + docs/RESULTS.md from the recorded JSON.
bench:
	PYTHONPATH=. $(PY) benchmarks/run_all.py

reproduce: bench
	PYTHONPATH=. $(PY) scripts/build_report.py

# Pre-fetch the core subset of pinned FRED/Fama-French datasets (139 total entries live in data/MANIFEST.json).
data:
	PYTHONPATH=. $(PY) -c "from axiom.data import fred, french; [fred.series(s) for s in (\"VIXCLS\",\"FEDFUNDS\",\"CPIAUCSL\",\"UNRATE\",\"GDPC1\",\"DGS10\",\"SP500\",\"DEXUSEU\",\"DEXJPUS\",\"DEXUSUK\",\"DTWEXBGS\",\"BAMLH0A0HYM2\")]; french.daily_factors()"

ci: lint test-fast engine papers docs
