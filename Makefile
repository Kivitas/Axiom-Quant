PY ?= .venv/bin/python
# Tests that drive a real browser: left out of test-fast, run by test-browser (and by the browser job in CI).
BROWSER_TESTS = tests/test_app_e2e*.py tests/test_app_frontend*.py tests/test_overhaul_backend_browser.py \
	tests/test_overhaul_frontend.py tests/test_overhaul_critique_ux.py tests/test_v3_frontend.py

.PHONY: install install-all test test-fast test-browser lint engine clippy papers docs check-docs app bench reproduce data ci

install:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,verify,app,quantum]"

install-all:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,verify,app,quantum]"

test:
	$(PY) -m pytest

test-fast:
	OMP_NUM_THREADS=1 $(PY) -m pytest -n auto -m "not slow" $(patsubst %,--ignore-glob='%',$(BROWSER_TESTS))

test-browser:
	$(PY) -m pytest $(BROWSER_TESTS)

lint:
	$(PY) -m ruff check .

engine:
	cargo test --manifest-path engine/Cargo.toml

clippy:
	cargo clippy --manifest-path engine/Cargo.toml --all-targets -- -D warnings

papers:
	PYTHONPATH=. $(PY) scripts/build_papers.py --no-compile

docs:
	PYTHONPATH=. $(PY) scripts/build_docs_site.py

check-docs:
	$(PY) scripts/check_docs.py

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

# The local subset of .github/workflows/ci.yml. CI alone runs: the Python 3.10-3.13 matrix, browser, slow and Loom, ML,
# wheel smoke and dependency-audit jobs (pip-audit, cargo audit).
ci: lint test-fast engine clippy papers docs check-docs
