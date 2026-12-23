# AXIOM Quant: architecture audit

Commit `1ea729a`. See [REPOSITORY_MAP.md](REPOSITORY_MAP.md). **VERIFIED** = read in the code or reproduced by a command.
**HYPOTHESIS** = plausible consequence not demonstrated. Effort: S under 1 day, M 1-3 days, L over 3 days.
Security and mathematical correctness were not audited here.

## Method

* Import graph: an `ast` script over `axiom`, `benchmarks`, `scripts`, `tests` (kept outside the repo), separating
  top-level from function-local imports, then strongly connected components.
* Duplicates: functions compared by AST with names and annotations normalised.
* Optional dependencies: imported every `axiom` module (`pkgutil.walk_packages`) with an import hook blocking all
  optional third-party packages.
* Packaging: wheel built from `git archive HEAD` in a scratch directory with setuptools 84 on `PYTHONPATH`
  (nothing installed), then extracted and imported from there.
* `ruff check .`: all checks passed. The test suite was **not** run in this audit.

## What is good (keep)

* No top-level import cycles and no package-level cycles. Domain packages are mostly independent leaves.
* Library code never imports `axiom.app`.
* Missing capabilities fail loudly (`EngineUnavailable`, `RhenNotAvailableError`, `UnavailableError`); broken or
  duplicate analysis packs raise instead of being skipped (`app/analyses.py:1026-1042`).
* `create_app()` is a factory with per-app state and an injectable provider factory, so it is testable.
* Provenance and hash pinning are designed in (`data/store.py`, `core/registry.py`, `app/state.py`).
* Heavy libraries are mostly imported inside the functions that use them (for example `app/analyses.py:431-708`).
* The front end has no third-party dependencies or build step.

## Findings

### ARCH-01 · P0 · VERIFIED · A non-editable install ships no web UI
`pyproject.toml` has `[tool.setuptools.packages.find]` but no `package-data`. The built wheel has 207 files and
**zero** non-`.py` files outside `dist-info`. From the extracted wheel: `static exists False`, `GET / → 404`.
`app/server.py:673` mounts static files only if `index.html` exists, so the app starts API-only
(`__main__.py` prints a note). CI and the README use `pip install -e`, which hides this.
**Fix:** add `[tool.setuptools.package-data] "axiom.app" = ["static/**/*"]`; CI job that builds a wheel, installs it
in a clean venv and asserts `GET /` returns 200. **Effort** S. **Risk** very low.

### ARCH-02 · P1 · VERIFIED (paths) · The library assumes a source checkout; hash pinning is lost when installed
These resolve `Path(__file__).parents[2]`: `data/store.py:21`, `core/registry.py:22,26`, `decide/tasks.py:45`,
`decide/rhen_import.py:15`, `lob/replay.py:15`, `paper/build.py:44`. From the wheel, `data.store.ROOT` was the
install directory and `MANIFEST exists False`. `store.fetch` (lines 80-105) treats a missing entry as "new": it
downloads, pins whatever it got, and writes into the install directory. So the committed pins in
`data/MANIFEST.json` silently do not apply (this follows from the code; no download was run). Engine sources and
the RHEN submodule are also absent.
**Fix:** one `axiom/core/paths.py` with `AXIOM_HOME` / `AXIOM_DATA_DIR` overrides; ship `MANIFEST.json` as package
data and copy it to the writable location on first use; raise a clear error for checkout-only features.
**Effort** M. **Risk** medium (keep checkout behaviour identical, test both).

### ARCH-03 · P1 · VERIFIED · Extras do not install what their modules import
With optional packages blocked, 30 of 190 modules failed to import; most are expected (app, verify). Two groups are not:
* `decide/baselines.py` and `decide/pipeline.py` import `sklearn` and `threadpoolctl` at top level, but extra
  `decide` is only `torch`, `transformers`.
* `geometry/fisher.py` imports `jax` at top level, but extra `geometry` is `POT, ripser, gudhi` (jax is in `bayes`).

**Fix:** complete the extras, or import lazily. Add a CI matrix: install one extra, import its modules.
**Effort** S. **Risk** low.

### ARCH-04 · P1 · VERIFIED · `code_version` in app provenance covers one file
`app/analyses.py:38` hashes only `analyses.py`. The same `CODE_VERSION` stamps indicators, replay and saved research
(`app/server.py` indicators route, `app/replay.py:324`, `app/saves.py:32`). Changing `analyses_vol.py`,
`strategy.py` or any library estimator leaves the recorded version unchanged, so two different results can claim the
same code.
**Fix:** hash all `axiom/**/*.py` once at startup (or embed the git SHA at build time).
**Effort** S. **Risk** low; saved items get a new version string.

### ARCH-05 · P2 · VERIFIED · `create_app` is a 550-line function
`app/server.py:126` to the end of the file holds every exception handler, 48 route decorators, request validation,
provider batch logic and webhook parsing as closures.
**Fix:** `APIRouter` modules (`providers`, `webhooks`, `datasets`, `analyses`, `simlab`, `workspace`, `replay`) with
`state` through dependencies; `errors.py` for handlers; `serialization.py` for `to_series`, `preview_rows`.
**Effort** M. **Risk** low-medium; protect with a route-table snapshot test (method, path) first.

### ARCH-06 · P2 · VERIFIED · The app's shared kernel lives inside one analysis module
`app/analyses.py` (1074 lines) is registry, parameter schema, dataset resolution, result serialisation **and** the
built-in analyses. 15+ app modules import its private helpers (`_ser`, `_tab`, `_kv`, `_need`, `_iso`,
`_date_index`; see `analyses_pairs.py:35-41`, `analyses_portfolio.py:35-49`, `replay.py:32-41`, `extras.py:29`,
`indicators.py:38`). `simlab_pairs.py:36` also imports `_ols`, `_pick_two` from a sibling pack, and
`extras.py:30` imports `saves._atomic_write`.
**Fix:** move helpers to public `app/framework/{params,resolve,results}.py`; re-export the old names temporarily.
**Effort** M. **Risk** low (mechanical).

### ARCH-07 · P2 · VERIFIED · One lazy import cycle, patched with local imports and a custom dict
The only cycle: `app.server` ↔ `app.extras`, `app.saves` (`extras.py:397` and `saves.py:256` import `preview_rows`,
`to_series` back from `server`, commented as such). Separately, `_PackDict` (a `dict` subclass overriding eight
methods, loading through `globals()[name]`) is copied identically at `analyses.py:928-984` and `simlab.py:304-360`
to avoid pack cycles. Inherited methods it does not override (`copy`, `__eq__`, `|`) see an unloaded dict.
**Fix:** move the serialisers out of `server` (with ARCH-05); replace `_PackDict` with one explicit
`Registry.load()` called from `create_app`, after ARCH-06 removes the reason for laziness.
**Effort** S-M. **Risk** low; keep the duplicate-id and broken-pack errors.

### ARCH-08 · P2 · VERIFIED · The app re-implements library mathematics
`app/analyses_vol.py:401-460` defines `bs_price`, `bs_greeks`, `implied_vol`; `pricing/bs.py` has `call`, `put`,
Greeks and `implied_vol` (line 277), and `analyses_vol.py` imports nothing from `axiom.pricing`. The argument order
differs (`S,K,T,r,q,sigma,cp` against `S,K,r,sigma,T,q`), which invites mistakes. Whether the results agree
numerically is **not verified**.
**Fix:** first add a parity test over a parameter grid including edge cases, then delegate to `pricing`
(keeping the vectorised signature as an adapter). **Effort** S-M. **Risk** medium.

### ARCH-09 · P2 · VERIFIED · Concrete duplicated functions

| Function | Copies |
|---|---|
| Bernoulli function B(z) | `pde/fokker_planck.py:51`, `statphys/noneq_langevin.py:41` (identical body) |
| Wilson interval | `app/simlab_risk.py:30`, `app/analyses_portfolio.py:754`, `benchmarks/phase2_hawkes.py:42`, `phase3_statespace.py:74`, `phase4_signatures.py:297` (the two app copies differ: only one handles `n == 0`) |
| Drawdown episodes (five different signatures and units) | `rmt/real.py:168`, `geometry/fisher.py:803`, `decide/pipeline.py:342`, `app/analyses_structure.py:644`, `benchmarks/phase4_tda.py:309` |
| `_check_kind` | `pricing/bs.py:26`, `pricing/fourier_and_surfaces.py:22` |
| Vasicek/CIR ZCB and yield wrappers | `pricing/rates.py:47/121`, `52/126` |
| Series serialiser `_s` / `_ser2` | `app/analyses_pairs.py:97`, `app/analyses_structure.py:68` |
| `_PackDict` | see ARCH-07 |

`bayes/diagnostics.py` `ess_mean` (line 112) and `split_rhat` (line 42) also matched the body comparison; they call
different helpers once names are considered, so they are **not** counted.
**Fix:** `core/{stats,drawdown,special}.py`, migrate one function at a time behind parity tests.
**Effort** M. **Risk** medium for drawdown (definitions may differ on purpose; recorded benchmark numbers must not move).

### ARCH-10 · P2 · VERIFIED · Benchmarks and report scripts repeat their scaffolding
By name, across `benchmarks/` and `scripts/`: `_t` (17 definitions), `_f` (17 including a few in `axiom`), `_rng` (7),
`_g` (6), `_r` (5), `PROV` (8). Report builders are very long: `report_var_family.py:32 build` 364 lines,
`report_statespace.py:32` 348, `report_bayes_dsge.py:55` 290. Same names do not prove identical behaviour.
**Fix:** `benchmarks/_common.py`, `scripts/_report.py`; convert opportunistically. **Effort** M.
**Risk** low if regenerated reports are diffed.

### ARCH-11 · P2 · VERIFIED (code) / HYPOTHESIS (impact) · Unbounded in-memory datasets
`DatasetStore._add` (`app/state.py`) has no count or size limit; replay sessions are capped (`MAX_SESSIONS = 20`,
`app/replay.py:49`). Long sessions with repeated fetch, upload and resample could exhaust memory.
**Fix:** configurable caps with an explicit error (never silent eviction). **Effort** S. **Risk** low.

### ARCH-12 · P2 · HYPOTHESIS · Heavy analyses run inline in the request thread pool
Run routes are sync `def` (`server.py:560-577`), so they occupy the default thread pool; there is no job queue,
timeout, cancellation or concurrency limit. A few large fits could stall the UI. Not load-tested.
**Fix:** measure first; then a bounded executor for expensive analyses. **Effort** M-L. **Risk** medium.

### ARCH-13 · P2 · VERIFIED · CI does not cover the shipped artefact or the browser UI
`ci.yml` installs editable, ignores all five browser test files, and installs neither `torch`, `jax` nor `geometry`
(tests needing them cannot run there; how they skip was not checked).
**Fix:** wheel smoke job (ARCH-01); one browser job; optionally a scheduled heavy-extras job. **Effort** M.

### ARCH-14 · P3 · VERIFIED · Oversized modules
`app/analyses_portfolio.py` 1404, `analyses_structure.py` 1142, `analyses_vol.py` 1091, `analyses.py` 1074,
`geometry/fisher.py` 939 (library, JAX objective and study logic together), `analyses_pairs.py` 938,
`econometrics/kalman.py` 740.
**Fix:** split along existing section headers after ARCH-06, when the files are next changed. **Risk** low.

### ARCH-15 · P3 · VERIFIED · Repository weight
`docs/figures` 98 MB, `benchmarks/results` 36 MB, `.git` 107 MB. One result file has 261k lines.
**Fix:** stop growth (compress screenshots, summarise large arrays). Do **not** rewrite history. **Effort** S.

### ARCH-16 · P3 · VERIFIED · Provider keys injected by overwriting private methods
`app/state.py` `AppState.provider` assigns `inst._resolve_key = lambda: stored`, and `server.py` batch fetch calls
the private resolvers too. **Fix:** `Provider(key=None, secret=None)` constructor arguments. **Effort** S.
**Risk** low; keep the no-echo tests.

### ARCH-17 · P3 · VERIFIED · Smaller packaging gaps
No `[project.scripts]`; version is written twice (`pyproject.toml`, `axiom/__init__.py`); `matplotlib` is a base
dependency although no module outside `viz` mentions it. No `py.typed`.
**Fix:** `axiom-app` script; dynamic version; consider a `viz` extra only at a minor release. **Effort** S.

## Dead code

No orphaned module was found: modules nothing imports statically (`analyses_quant_v2`, `simlab_quant_v2`,
`simlab_replay`) are discovered dynamically, and `__main__` is an entry point. **Do not delete them.**
28 top-level names occur only at their definition across `.py`/template/YAML files (**HYPOTHESIS**: may be public API
for users): e.g. `bayes/diagnostics.py:147 summarize`, `econometrics/svar.py:232 historical_decomposition`,
`svar.py:281 svar_iv`, `var.py:180 long_run_matrix`, `rmt/spectral.py:59 tracy_widom_cdf`,
`macro/dsge.py:654 theta_names`, `signatures/signature.py:390 all_words`, `macro/recession.py:21 _norm_pdf`
(private, the safest to remove). Public maths functions should get a test rather than be deleted. Many library
modules are imported only by tests and benchmarks; that is normal for a research library.

## Target architecture

```
axiom/
  core/        paths, provenance, registry, rng, stats, drawdown     (no axiom imports)
  <domain>/    pricing, risk, econometrics, ...  pure maths          (core and other domains)
  data/        store, providers                                      (core)
  services/    analyses + simulators: typed inputs -> results        (domains, data; no FastAPI)
    framework/ params, resolve, results, registry
    analyses/  one module per pack
    simulators/
  app/         create_app, routers/, errors, state, static/          (services only)
  viz/         research figures                                      (domains)
```

Rules, enforced by a small `ast` test: `core` imports nothing from `axiom`; domains never import `app`, `services`
or `viz`; only `app` imports FastAPI. Keep it a single distribution and single process. Microservices, a database
or a JS framework are not justified by anything found here.

## Migration plan (each step shippable and reversible)

1. **Stop the bleeding:** ARCH-01, ARCH-03, ARCH-04, wheel smoke test. No moves.
2. **Safety net:** snapshot route table, analysis/simulator ids and metadata, and golden outputs for a fixed
   synthetic test input per analysis; add the import-layering test (current violations allow-listed).
3. **Paths:** ARCH-02.
4. **Framework extraction:** ARCH-06, then ARCH-07, leaving re-export shims.
5. **Server split:** ARCH-05, one router per commit.
6. **De-duplication:** ARCH-08, ARCH-09, each preceded by a parity test.
7. **Optional:** move analyses/simulators to `services/` (discovery must scan the new packages), then ARCH-10 to
   ARCH-17 as files are touched.

Gate for every step: ruff, non-slow tests, browser tests locally, golden outputs unchanged (or the change explained).

## Resolution

Status of each finding after the fix commits and the architecture refactor. The refactor was checked against golden
output of the previous commit (every analysis and simulator, indicators, bundle, replay, saves, exports, route table on
seeded uploads): identical once timestamps, ids and `code_version` are normalised. Contract: `tests/test_overhaul_arch.py`.

| ID | Status | Notes |
|---|---|---|
| ARCH-01 | Fixed (earlier) | Package data declared; CI wheel job checks `GET /`. |
| ARCH-02 | Fixed (earlier) | `core/paths.py`; data manifest shipped as package data. |
| ARCH-03 | Fixed (earlier) | `decide` and `geometry` extras list what they import. |
| ARCH-04 | Fixed (earlier) | `code_version` hashes all `axiom/**/*.py`, so it covers the files moved here. |
| ARCH-05 | Fixed | `app/routes/` (one router per resource) and `app/errors.py`; `server.py` only assembles. |
| ARCH-06 | Fixed, smaller than proposed | One module, `app/kernel.py` (not a `framework/` package); shared helpers have public names. `simlab_pairs` still imports two pairs-specific private helpers from `analyses_pairs`, and `extras` still uses `saves._atomic_write`. |
| ARCH-07 | Fixed | No cycle in `axiom.app`; both `_PackDict` copies replaced by `kernel.load_packs` (plain dicts, built at import). |
| ARCH-08 | Not fixed (deliberate) | Prices are bit-equal inside the domain, but at `T = 0`, `sigma = 0` and non-finite input the app returns NaN while `pricing.bs` returns intrinsic value or raises; theta also differs in the last bits. Both kept; a test pins this. |
| ARCH-09 | Partly fixed | Merged: Bernoulli (`core/special.py`), the two app Wilson copies (`core/stats.py`), `_check_kind`, `_s`/`_ser2`. Kept: drawdown episodes (different inputs, units and rules); the three benchmark Wilson copies (two clip to [0, 1], and recorded results must not move); Vasicek/CIR wrappers (different models, only the shape repeats). |
| ARCH-10 | Not fixed | Benchmark and report scaffolding: out of scope; changing it needs the reports regenerated and compared. |
| ARCH-11 | Fixed (earlier) | Dataset count and size caps with an explicit error. |
| ARCH-12 | Partly fixed (earlier) | Concurrency slots and size budgets (`limits.py`). No job queue, timeout or cancellation. |
| ARCH-13 | Fixed (earlier) | CI has wheel and browser jobs. |
| ARCH-14 | Not fixed | `analyses.py` and `simlab.py` shrank with the kernel extraction; the portfolio, structure, volatility, pairs, `fisher.py` and `kalman.py` modules are still large. Split when next changed. |
| ARCH-15 | Not fixed | Repository weight: figures and results are recorded research output; history is not rewritten. |
| ARCH-16 | Fixed | `Provider.use_credentials(key, secret)` replaces overwriting private methods (a method rather than constructor arguments, so injected provider factories are unchanged). Batch fetch still reads the resolvers to redact errors. |
| ARCH-17 | Partly fixed | `axiom-app` script; version read from `axiom.__version__`. `matplotlib` stays a base dependency (moving it breaks installs; do it at a minor release). No `py.typed`: annotations are not type-checked. |

The dead-code candidates were left in place: they may be public API.
