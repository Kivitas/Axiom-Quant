# Architecture critique of `1ea729a..HEAD`

Method: read the diffed app/core code, built a wheel from a clean clone, installed `[app]` into a throwaway venv, and ran probes. The test suite and the Rust engine were not run; the quant and front-end changes were not reviewed.

**Holds up:** the wheel builds, installs and serves `/`, `/api/analyses`, `/api/simlab/simulators`; static files and `MANIFEST.json` are in it; `ruff check axiom` passes; an AST scan found no import that breaks the layer table; every id in `limits.MAX_ROWS` exists.

## Defects

### CA-01 (high) Size limits can be bypassed through the Simulation Lab
`axiom/app/analyses.py:647` is the only `limits.check_size` call. `axiom/app/routes/simlab.py:24` takes a slot but checks no size; `simlab.py:270,314` run the same code as the capped analysis.
Evidence (200 000 rows uploaded): `POST /api/analyses/paper_backtest/run` -> 422 `DataTooLarge` (cap 100 000); `POST /api/simlab/run {"simulator":"paper_trading",...}` -> 200, 2.6 s, **21 MB** response.
Also uncapped by construction (not timed): the other dataset simulators, indicators, compare, resample, replay.
Fix: call `check_size` where datasets are resolved (in `simlab.run_simulation`, or in `kernel.resolve_series/panel`), and test the simulator path.

### CA-02 (medium) Installed wheel records an unrelated project's git SHA as `code_version`
`axiom/core/registry.py:26-27` uses `parents[2]` as the repository root. From a wheel that is `site-packages`; with the usual `project/.venv`, git walks up into the user's project.
Evidence: wheel installed in `proj/.venv` of a fresh repo; `code_version()` returned that repo's HEAD exactly. This is false provenance. The overhaul added `paths.CHECKOUT_ROOT` and `codehash.package_hash()` but did not use them here.
Fix: run git only when `paths.CHECKOUT_ROOT` is set; otherwise return `axiom-<version>+<package_hash()[:12]>`.

### CA-03 (medium) Upgrading the package never delivers new or corrected data pins
`axiom/core/paths.py:29-37` copies the packaged manifest only when the target is absent, yet its docstring says "the committed pins always apply".
Evidence: with an existing `$AXIOM_HOME/data/MANIFEST.json` containing `{}`, the installed package reads 0 pins although it ships the full manifest. After an upgrade, stale or missing pins persist silently.
Fix: merge on load (packaged entries win; user-only entries are kept), and correct the docstring. Add a test with a pre-existing manifest.

### CA-04 (low) Path migration is incomplete
`core/paths.py` claims to decide where writable data lives, but `axiom/decide/tasks.py:45` still writes to `parents[2]/data/decisions` (in the wheel: `site-packages/data/decisions`). `lob/replay.py:15` (`site-packages/engine`, does not exist), `decide/rhen_import.py:15` and `paper/build.py:44` also assume a checkout.
Fix: use `paths.data_dir()` for outputs; for checkout-only features raise a clear "needs a source checkout" error.

### CA-05 (low) `clean(pd.NaT)` returns the string `"NaT"`, not null
`axiom/app/kernel.py`, `clean`: `pd.NaT` is a `datetime` instance, so the date branch catches it and the `o is pd.NaT` branch below is dead. Verified: `clean(pd.NaT) == 'NaT'`. It contradicts the docstring ("missing is missing"). Carried over by the move; I did not find a route that currently emits NaT.
Fix: test `o is pd.NaT` first.

### CA-06 (medium) User-facing docs were not updated, and some are false
`git diff 1ea729a..HEAD` is empty for `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `LIMITATIONS.md`, although the overhaul changes behaviour users will meet: size caps and 503 "Busy", the Host allow-list and `--allowed-host`/`--webhook-host` (a tunnel that worked before is now refused), and the data directory of an installed wheel.
`README.md:189` says "49 analyses, 17 simulators"; the registry has 57 and 21 (`README.md:57` is right). `AXIOM_DATA_DIR`, `AXIOM_ALLOWED_HOSTS` are absent from README.
Fix: add a CHANGELOG entry and a short README configuration section; correct line 189.

### CA-07 (low) Dead code left by the split
`axiom/app/simlab.py:278` `_PATHS` has no reference anywhere. Delete it.

## Preferences (not defects)
- `errors.py` imports `ApiError`/`json_reply` from `routes/common.py`, so the error layer depends on the route package. A top-level `http.py` would point the dependency the right way.
- `routes/replay.py:35` calls the private `ReplayManager._reply` and takes its lock in the route; a `rm.view(rid)` method belongs in `replay.py`.
- `docs/ARCHITECTURE.md` says "Nothing else needs registering" and then asks for a test id edit; categories in `static/js/meta.js:4-8` and caps in `limits.py` are also keyed by id strings. Say so, or move `max_rows` and category onto the `Analysis` record.
- `paths`, `codehash`, `security`, `limits`, `serialization` are small and each has one job; I see no case for removing them.

## Missed opportunities
- `acf`/`ljung_box` exist in `app/analyses_structure.py:722-728`, `stochastic/stylized_facts.py:67,107` and `econometrics/kalman.py:359`. Either share them or list them under "kept on purpose" as was done for Black-Scholes and drawdowns (I did not compare their outputs).
- Caps on the `Analysis`/`Simulator` record would have prevented CA-01.
- The CI wheel smoke test does not run the `axiom-app` entry point or check `code_version` outside a checkout.

## Resolution (2026-12-23, server side)

Tests: `tests/test_overhaul_critique_server.py`.

- CA-01 fixed: simulators, compare and replay call `check_size`.
- CA-02 fixed: git is asked only in a source checkout; otherwise `code_version` is version + source hash.
- CA-03 fixed: packaged pins are merged into an existing manifest (packaged entries win, user-only entries stay).
- CA-04 fixed: decision outputs go to `data_dir()`; the Rust engine, RHEN and default paper folders say they need a source checkout.
- CA-05 fixed. CA-07 fixed (`_PATHS` deleted).
- CA-06 not handled here (user-facing docs are another owner's; only `docs/APP_API.md` and `SECURITY.md` were updated).
- Preferences and missed opportunities: not changed.
