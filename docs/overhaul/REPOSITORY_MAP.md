# AXIOM Quant: repository map

Snapshot of commit `1ea729a` (version 0.2.0). Line counts are tracked `.py`/`.rs` lines.

The package table's line counts are from the audit commit (`1ea729a`); the app layout below is current.

## Stack

| Layer | Technology |
|---|---|
| Library and app backend | Python >=3.10; numpy, scipy, pandas, matplotlib (base dependencies) |
| Optional extras | `dev econ forecast bayes decide verify app quantum geometry crosscheck` (`pyproject.toml`) |
| Server | FastAPI + uvicorn, bound to 127.0.0.1; in-memory state, local files for saved research |
| Front end | Dependency-free ES modules, no build step (`index.html` loads `js/app.js`); 25 JS files + 1 CSS, about 5.1k lines |
| Engine | Rust 2021 (`engine/`, about 2.3k lines): limit order book, lock-free queues, AVX2; driven by subprocess over JSONL |
| External code | git submodule `third_party/rhen` (pinned, `db66a9d`) |
| CI | `.github/workflows/ci.yml`: ruff and pytest on Python 3.10-3.13 (editable install), paper and docs-site builds, cargo test and clippy |

## Python packages (`axiom/`)

| Package | Lines | Contents | Imports other `axiom` packages |
|---|---:|---|---|
| `app` | 11707 | HTTP server, state, uploads, analyses, simulators, charts, saves | backtest, data, econometrics, execution, forecasting, games, lob, macro, portfolio, pricing, quantum, risk, rmt, statphys, stochastic |
| `viz` | 6487 | matplotlib figures for benchmark results (29 files) | backtest, forecasting, rmt, tda |
| `econometrics` | 5562 | GARCH, VAR/BVAR/SVAR, Kalman, causal, panel, factors, IV/GMM, cointegration | none |
| `decide` | 3047 | RHEN decision pipeline, ARLO head, task data | backtest, data, econometrics, forecasting, rmt |
| `risk` | 2197 | VaR/ES, EVT, copulas, risk gate and SMT proof | none |
| `quantum` | 2025 | QAE, QUBO, tensor networks | games, mc |
| `geometry` | 1971 | Fisher geometry, SPD and optimal transport | econometrics, stochastic |
| `data` | 1909 | FRED / Fama-French store with hash manifest; keyed providers in `data/providers/` | core |
| `pricing` | 1874 | Black-Scholes, rates, SABR, surfaces, Asian | none |
| `statphys` | 1652 | Ising, Langevin, critical phenomena | none |
| `stochastic` | 1646 | Hawkes, Heston, rough vol, jumps | pricing |
| `macro` | 1501 | DSGE, recession, growth, scenarios | bayes, econometrics |
| `paper` | 1433 | builds papers from recorded results, with linting | core |
| `forecasting` | 1151 | baselines, conformal, TimesFM wrapper | none |
| `games` 1102, `bayes` 991, `pde` 978, `rmt` 961, `portfolio` 862, `execution` 738, `formal` 697 | | | execution→pde; portfolio→backtest, rmt |
| `backtest` 481, `lob` 424, `mc` 412, `tda` 400, `signatures` 391, `gauge` 340, `core` 132 | | | lob→stochastic |

No package-level import cycles. No non-`app` package imports `axiom.app` (the layering direction is correct).

## Other directories

| Path | Contents |
|---|---|
| `benchmarks/` | `phase*.py` experiments, `run_all.py`; `results/*.json` (36 MB tracked, 159 files) |
| `scripts/` | `report_*.py` turn results JSON into report sections; `build_report.py`, `build_papers.py`, `build_docs_site.py` |
| `papers/` | templates, specs, built output |
| `tests/` | pytest suite, including Playwright browser tests (excluded from CI) and `app_frontend_mock_server.py` |
| `docs/` | API and data-policy contracts, plan, results; `figures/` is 98 MB |
| `data/` | `MANIFEST.json` (committed hashes); `raw/` and `decisions/` are gitignored |

## Entry points

* `python -m axiom.app [--port 8765]` → `axiom/app/__main__.py` → `server.create_app()`. The package also declares the `axiom-app` console script.
* `make test | test-fast | lint | engine | papers | docs | app | bench | reproduce | data | ci`
* `engine/src/bin/axiom_engine.rs`, `axiom_bench.rs`; Python wrapper `axiom/lob/replay.py` (runs `cargo build` on demand).

## Data flow

**App.** Browser → `/api/providers/{name}/fetch` (user's key, `data/providers/*`) or `/api/uploads` (`app/uploads.py`)
→ `DatasetStore` (memory only, `app/state.py`) → `/api/analyses/{id}/run` (`app/analyses*.py` → library packages)
→ JSON with provenance → `static/js/results.js`. Saves, reports, watchlists and annotations are local files
(`app/saves.py`, `app/extras.py`). Simulators (`app/simlab*.py`) never write to the dataset store.
TradingView webhooks go to a separate ring buffer.

**App layout** (see [ARCHITECTURE.md](../ARCHITECTURE.md)). `app/server.py` assembles the app; `app/routes/` holds one
`APIRouter` module per resource; `app/errors.py` the exception handlers; `app/kernel.py` the helpers shared by analyses
and simulators. `core/stats.py` and `core/special.py` hold small shared numerics.

**Plugin discovery.** `analyses.ANALYSES` and `simlab.SIMULATORS` are plain dicts built at import by `kernel.load_packs`,
which collects `ANALYSES_EXT` / `SIMULATORS_EXT` from every `app/analyses_*.py` / `app/simlab_*.py`.

**Research.** `data/store.py` downloads and pins hashes → `benchmarks/phase*.py` → `core/registry.record_run`
→ `benchmarks/results/*.json` → `viz/plots_*` and `scripts/report_*` → `docs/RESULTS.md`, `papers/`.
