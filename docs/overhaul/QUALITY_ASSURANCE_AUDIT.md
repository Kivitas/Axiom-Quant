# AXIOM QUANT: Quality Assurance Audit

Role: Testing and Reliability Engineer. Audited at commit `1ea729a`. Local environment: Linux, Python 3.13.18, cargo 1.97.0.
An untracked `tests/test_overhaul_quant.py` (not written by this audit) appeared while the audit was running. It is not part of the counts below and was not reviewed. By the end of the audit, other work had also modified files under `axiom/` and `tests/`. The git status checked after the test runs showed no tracked changes, so the counts describe `1ea729a`, not the modified tree. Line numbers also refer to `1ea729a`.

**Labels:** VERIFIED means observed by running a command, reading the code, or reading GitHub Actions logs. HYPOTHESIS means inferred and not demonstrated.
**Severity:** P0 is broken or unsafe now. P1 is a serious reliability gap. P2 should be fixed. P3 is minor.

## 1. Measured results

| Run | Result |
|---|---|
| pytest, not slow, non-browser (orchestrator's `baseline.log`) | 2320 passed, 14 skipped, 0 failed, 217 s |
| pytest browser files (`test_app_frontend*`, `test_app_e2e*`) | 50 passed, 0 failed, 0 skipped, 103 s |
| pytest `-m slow` | 14 passed, 0 failed, 8 skipped (6 module-level import skips, 2 missing TimesFM weights), 125 s |
| `cargo test` (debug) | 23 passed, 0 failed; `loom_queues` runs 0 tests without `--cfg loom` |
| `cargo test --release --test loom_queues` with `RUSTFLAGS="--cfg loom"` | 8 passed, 67 s |
| `cargo clippy --all-targets -- -D warnings` | clean |
| `make lint` | clean |
| `build_papers.py --no-compile`, `build_docs_site.py` (in a scratch clone) | both succeed (44 pages, 315 figures) |
| Latest CI run on `main` (50750362488), Python 3.10 to 3.13 | 2320 passed, 14 skipped, 16 deselected on each |

The loom, mutant, slow and browser layers all pass today. The problem is that CI runs only some of them.

## 2. Inventory

- 66 `tests/test_*.py` files with 1165 test functions; 2394 collected items in this environment; about 21k lines including the mock server.
- By area: app/API/browser (`test_app_*`, `test_audit_fixes_app`, `test_v2_stock_hub_and_security`, `test_indicators`); providers and data (`test_providers*`, `test_data_store`, `test_french_table`, `test_uploads`); quant and pricing; econometrics, Bayes and macro; physics and math (Ising, Fokker-Planck, Schrodinger, RMT, TDA, signatures, Wasserstein, gauge); decision/ML (`test_arlo_head`, `test_decide_data`, `test_decision_pipeline`, `test_rhen_*`); formal and LOB (`test_lob_*`, `test_risk_gate`); build tooling (`test_paperbuild`, `test_docs_site`, `test_registry_and_report`).
- Rust: unit (7), alloc (1), fuzz (2), properties (8), semantics (3), SIMD (2), loom (8, cfg-gated).
- Markers: only `slow` (16 items).

## 3. Findings

### QA-01 (P1, VERIFIED): browser tests never run in CI
`ci.yml` and `make test-fast` both `--ignore` all five browser files (50 tests). The frontend has no other automated test.
**Fix:** add a CI job (one Python version) that runs `playwright install --with-deps chromium` and then those files. Fix QA-02 first.

### QA-02 (P1, VERIFIED by code): two e2e files would skip silently on a standard runner
`tests/test_app_e2e.py:24` and `tests/test_app_e2e_v3.py:26` glob only `/opt/pw-browsers/...` and `skipif` when nothing matches. `playwright install` puts browsers in `~/.cache/ms-playwright`, so a naive CI job would report green with these tests skipped. `test_app_frontend.py` and `_v2.py` fall back to the default launch and do not have this problem.
**Fix:** one shared `conftest.py` fixture that tries the known path and then Playwright's default; fail instead of skipping when an env var such as `AXIOM_REQUIRE_BROWSER=1` is set.

### QA-03 (P1, VERIFIED): six whole test modules never run in CI
CI installs `dev,verify,app,quantum`, without torch, jax or ripser. Module-level `importorskip` then drops `test_arlo_head` (15 test functions), `test_bayes_dsge` (24), `test_decision_pipeline` (22), `test_fisher_geometry` (27), `test_rhen_engine` (8) and `test_tda` (19): 115 functions before parametrization. Eight further individual tests skip (torch, jax, iisignature, POT). Blocking the same imports locally reproduced the CI skips for the affected files.
The local `.venv` also lacks torch, jax and ripser, so **these 115 functions were not verified by this audit at all**.
**Fix:** add a CI job with `.[bayes,decide,geometry]` (CPU torch wheel) plus `dev,verify,app`; fail that job on unexpected skips. Decide separately on `forecast` (large download, non-commercial weights).

### QA-04 (P1, VERIFIED by CI history; cause is HYPOTHESIS): flaky no-look-ahead test
`tests/test_portfolio.py::test_study_future_perturbation_changes_nothing_before` failed on CI Python 3.10 in run 50720752537 (`rp_sample`) and run 50749655904 (`rp_clip`). The next commit (`1ea729a`) passed without touching `axiom/portfolio`. So the second failure is not explained by a portfolio code change. It passed 6 of 6 local repeats.
Hypothesis: the risk-parity Newton solve or the BLAS/LAPACK kernels differ at more than 1e-13 between identical prefix inputs, depending on runner CPU, thread count or memory alignment. A real leak is less likely but has not been excluded.
**Fix:** on failure, print the maximum difference and its index; run repeatedly on Python 3.10 with 1 and N BLAS threads; then either make the solver deterministic or set a tolerance justified by the measured noise (still far below the leak signal of 1e-3).

### QA-05 (P1, VERIFIED by code): slow tests never run in CI
CI uses `-m "not slow"` and there is no scheduled workflow. The unrun set includes all five Rust mutant-detection tests (the evidence that the differential harness can catch bugs), direct Z3 idempotence and several statistical calibration checks.
**Fix:** a nightly or `workflow_dispatch` job running `pytest -m slow` (125 s here).

### QA-06 (P2, VERIFIED): loom model checking is never run automatically
`engine/tests/loom_queues.rs` is `#![cfg(loom)]`, so CI's `cargo test` reports 0 tests for it. The step named "Run Rust unit, property, fuzz, alloc, and SIMD tests" does not cover concurrency.
**Fix:** add a step `RUSTFLAGS="--cfg loom" cargo test --release --test loom_queues` (67 s here).

### QA-07 (P2, VERIFIED by code): Rust differential tests can skip on a build failure
The `rust` fixture (`tests/test_lob_engine.py:93-98`) turns `EngineUnavailable` into a skip, and its message includes "build failed". A broken engine build would leave the Python job green. The separate `rust-engine` job would catch compile errors in debug, but not necessarily a failure specific to the build the replay harness performs.
**Fix:** skip only when cargo is absent; fail when the build fails; in CI require the engine.

### QA-08 (P2, VERIFIED by import emulation): `make install` then `make test` fails
`make install` installs only `[dev]`. With the non-`dev` packages hidden, collection stops with 20 errors (fastapi, httpx, hypothesis, z3 and others imported at module level). `install-all` and the README flow are not affected.
**Fix:** make `install` include `verify,app,quantum`, or guard the optional imports with `importorskip`. This was emulated with an import blocker, not with a fresh venv.

### QA-09 (P2, VERIFIED): no coverage measurement; plotting code is never imported by tests
No coverage tool is configured or installed, so there is no line coverage figure. Static import analysis of 172 non-`__init__` modules:
- 28 `axiom/viz/plots*` modules and `axiom/app/__main__.py` are never imported by any test. A plotting regression appears only when someone runs `make reproduce`.
- The other statically unreached modules (`analyses_quant_v2`, `simlab_quant_v2`, `simlab_replay`) are loaded dynamically by the registries. All 57 analysis ids and 21 simulator ids are named in tests.
- 620 of 1759 public top-level functions and classes are never named in test files. This is a heuristic that **overstates** the gap, because many run indirectly through registries, routes or callers. Modules worth checking with real coverage first: `axiom/formal/lob_smt.py`, `axiom/macro/dsge.py` (tested only where jax exists), `axiom/app/analyses_portfolio.py`, `axiom/app/extras.py`, `axiom/decide/pipeline.py`.

**Fix:** add `pytest-cov` to `dev`, publish branch coverage in CI, set a floor from the measured value; add a smoke test that runs each plot function on a small record with the Agg backend.

### QA-10 (P2, VERIFIED): property and fuzz testing is narrow
Hypothesis appears in only three files (`test_risk_gate`, `test_lob_engine`, `test_lob_formal`). There is no property testing of pricing (put-call parity, monotonicity, no-arbitrage bounds), indicators, or parsers (CSV/XLSX upload, webhooks, provider payloads).
**Fix:** add Hypothesis tests for those; add bounded fuzzing of the upload and webhook parsers asserting no 500 and no traceback in the response.

### QA-11 (P2, VERIFIED): API contract testing is example-based only
33 of 34 OpenAPI paths have a literal match in the tests (`/api/providers/{name}/test` does not; this text search can miss dynamically built URLs). Nothing checks responses against a schema, checks `docs/APP_API.md` against the live routes, or fuzzes request bodies. Many routes take an untyped `dict` body, so OpenAPI gives little contract.
**Fix:** a route-inventory test against `docs/APP_API.md`, a parametrized "malformed body gives 4xx, never 5xx" sweep over all POST/PUT routes, and response models over time.

### QA-12 (P2, VERIFIED): providers are tested only against hand-written mocks
The provider tests use `httpx.MockTransport` with synthesized payloads. This is appropriate for offline CI, but an upstream schema change would not be detected.
**Fix:** an opt-in `live` marker with a few schema checks run on a schedule with secrets, or recorded and dated sanitized fixtures.

### QA-13 (P2, VERIFIED): CI hardening and reproducibility gaps
In `ci.yml`: no `permissions:` block; no `timeout-minutes`; no `concurrency` group; actions pinned to tags, not SHAs; `dtolnay/rust-toolchain@stable` floats, so a new clippy lint can break `main`; no dependency lock or constraints file while all lower bounds are open-ended; no pip or cargo caching; no check that the paper and docs builds leave the tree unchanged. `on: [push, pull_request]` runs branch PRs twice. `pytest-xdist` is in the local venv but in no extra, so CI runs serially (281 to 385 s of test time per version).
**Fix:** add each of the above; commit a constraints file for one reference version and keep one unpinned "latest" job.

### QA-14 (P3, VERIFIED): browser tests are excluded by file name
The five `--ignore` flags are duplicated in `Makefile` and `ci.yml`. A new browser file would silently join the fast suite.
**Fix:** a `browser` marker and `-m "not slow and not browser"` in both places.

### QA-15 (P3, VERIFIED): several statistical thresholds are calibrated to observed output
Examples: `tests/test_app_risk_lab.py:211` (`t > 2.0`, "measured t = 2.9") and `:230`; `tests/test_app_pairs.py:359` and `:629`; loose ratios in `tests/test_hawkes.py:127` (`1.0 +/- 0.35`) and `:179` (`+/- 0.25`). Most have a written rationale or a standard-error basis, and seeds are fixed, so they are deterministic but sensitive to NumPy RNG or algorithm changes. I found no evidence of seed hunting; I did not test seed robustness.
**Fix:** periodically run the statistical tests over several seeds and record the pass rate.

### QA-16 (P3, VERIFIED): no release-profile Rust tests or MSRV in CI
`engine/README.md` documents `cargo test --release`; CI and `make engine` run debug only. `make ci` omits clippy.
**Fix:** add a release test step, declare `rust-version`, add clippy to `make ci`.

### QA-17 (P3, VERIFIED): warnings are not controlled
The baseline emits deprecation warnings (Starlette `TestClient`/httpx, scikit-learn `C`, statsmodels `acorr_lm`) that will become failures on upgrade. `axiom/execution/hjb.py:72-81` emits overflow and invalid-value `RuntimeWarning`s under `test_evt_bound_and_es_ci_and_hjb_exact_fill`, and `nan_to_num` hides the NaNs. Whether the result is wrong there is a HYPOTHESIS to be checked by the quant reviewer.
**Fix:** `filterwarnings = ["error", ...]` with explicit allowances; clamp the exponent in HJB.

## 4. What is in good shape

- No tautological asserts were found. The two self-comparisons located are a NaN check (`test_app_vol.py:247`) and a determinism check (`test_rhen_engine.py:68`).
- Many tests compare with closed forms, independent libraries or reference implementations, often with tight tolerances.
- The LOB engine has a Python reference, differential tests, mutant detection, fuzzing and loom negative controls.
- Python 3.10 compatibility: every file parses with the 3.10 grammar, a search for common 3.11+ stdlib names found none, and CI passes on 3.10 to 3.13.
- The CI checkout initializes the `third_party/rhen` submodule. The Rust job does not need it.
- CI failures in earlier runs (missing `tests` package, torch import in `test_rhen_import`) are resolved in the latest run.

## 5. Not checked

Line or branch coverage; the 115 torch/jax/ripser tests; TimesFM tests; `make data`, `make bench`, `make reproduce` (network, long, and they rewrite tracked results; only `make -n` parsed them); a fresh-venv install; LaTeX compilation.

## 6. Suggested order

1. QA-02, QA-01, QA-14 (browser job).
2. QA-03, QA-05, QA-06 (run the existing tests that CI skips).
3. QA-04, QA-07 (make green trustworthy).
4. QA-09, QA-13, then QA-10 and QA-11.
