# Performance and reliability critique (independent audit)

Scope: `1ea729a..HEAD` (1e203b4) plus the working tree on 2026-12-23, which other work was modifying during the audit.
4-core VM, 1 BLAS thread, load average 5 to 8, so timings are upper-ish. Probe scripts: session scratchpad `crit_rel/`.

## Checked and holding
- Overhaul tests (backend, perf, arch, integration, quant): 273 passed, 1 skipped, three times with `-n 8`; first four files also once with `-n 4` (197 passed). No flake seen.
- `ruff check .` passes. `/api/health` and static files answer while all slots are busy.
- Re-measured claims: hurst 100,000 rows 0.86 s; regimes 250 0.22 s; regimes 10,000 3.9 s; rb_bootstrap 50,000 peak RSS 366 MB (claim 347); var_es garch_n 5,000 14.5 s (claim 8.2 to 15.2). dcc_garch 3,000x5 took 2.7 s against 1.0 to 1.3 claimed; under this load that is inconclusive.
- Manifest read-modify-write takes a thread lock and a directory flock; writes are atomic.

Not run: browser tests, slow tests, Rust, wheel build, the CI workflow itself.

## Findings

### CR-01 high: `/api/indicators` has no row cap, slot or response bound
Evidence: `routes/datasets.py` calls `kernel.guarded` only; no `limits.check_size`. Upload of 200,000 rows, then 20 x `sma`: 14.6 s, 983 MB peak RSS, 247 MB response. Uploads allow 2,000,000 rows, so linear extrapolation (not run) is about 10 GB for one request, enough to OOM-kill the process and lose every in-memory dataset. `replay/sessions` (bars up to `start`, which can be n-2), `compare` and `resample` also skip the cap and the slot (not measured).
Fix: cap rows x indicators (for example 2,000,000 output cells), refuse above it, and run these routes under `limits.slot()`.

### CR-02 high: requests waiting for a compute slot exhaust the server's thread pool
Evidence: `routes/analyses.py` and `routes/simlab.py` block a sync worker in `limits.slot()` for up to 30 s. Real uvicorn, 3 slots held, 45 `POST /api/simlab/run`: `GET /api/state` took 29.0 s. Every sync route shares the pool (datasets, uploads, saves). Some queued requests got their 503 only after 60 s. The UI appears frozen.
Fix: acquire in an `async` dependency (`anyio.Semaphore`) before dispatching to a thread, or bound the queue (acquire non-blocking once N are waiting, return 503 at once).

### CR-03 high: accepted inputs can hold a slot with no time limit or cancel
Evidence: `var_es` with `method=garch_n` on 100,000 rows (within `DEFAULT_MAX_ROWS`) was still running at 100 s; 5,000 rows take 14.5 s. Three such requests stop all analyses and simulations; a client disconnect does not cancel them. `PERFORMANCE_AUDIT.md` itself says "far too slow", yet the cap admits it, and `limits.py` states a budget "in the order of 10 s".
Fix: cap by (rows - window) / step refits (or set `MAX_ROWS["var_es"]` for GARCH methods, about 5,000 at step 1), and name `step` in the refusal.

### CR-04 medium: `POST /api/saves` raw-data stripping is O(lists x dataset columns), outside any slot
Evidence: `saves.strip_raw` compares every numeric list of 5+ items with every numeric column of every referenced dataset. Dataset 2,000 x 1,000: 100 short lists 0.76 s, 1,000 lists 7.55 s. The 25 MB body limit admits about a million such lists (extrapolated: hours of CPU, GIL held).
Fix: index columns by first value or a hash of the leading values before comparing; cap the number of numeric lists in a save.

### CR-05 medium: CI and tests have gaps and no hang protection
Evidence: `tests/test_audit_fixes_app.py:287` needs torch, but that file is not in the `ml` job list and the `python` job has no torch, so the test never runs in CI. No `pytest-timeout`; a deadlocked concurrency test burns the 30 to 45 minute job limit. No test covers CR-01, CR-02 or CR-03 (`test_heavy_job_slots_give_503` checks only the 503), and no perf regression guard asserts time or memory for the documented results.
Fix: add the file to the `ml` job; add `pytest-timeout` (for example `--timeout=300`); add tests with the fixes above and a generous budget check for the bootstrap RSS or chunk size.

### CR-06 low: saved research and reports have no count bound
Evidence: annotations (2,000) and watchlists (50) are capped; `saves.create` (20 MB each) and `extras.create_report` (30 MB each) are not. `list_saves` and `list_reports` read and parse every file on each call.
Fix: cap counts or total bytes; keep a small header index.

### CR-07 low: watchlist and annotation delete are not under `_STORE_LOCK`
Evidence (code reading, not reproduced): `update_watchlist` reads and writes under the lock, `delete_watchlist` unlinks without it, so a delete between the two is undone by the write.
Fix: take the lock in both delete functions.

### CR-08 low: `make ci` differs from CI
Evidence: `Makefile` `ci` runs lint, `test-fast` (no `-n auto`, no `OMP_NUM_THREADS=1`), engine (no clippy), papers, docs; it omits browser, slow, ml and wheel jobs.
Fix: match the flags, add `clippy`, and say in the Makefile which jobs are CI-only.

## Resolution (2026-12-23, server side)

Tests: `tests/test_overhaul_critique_server.py`.

- CR-01 fixed: indicators return at most 2,000,000 values; replay and compare use the row cap; all take a slot. Resample takes a slot but has no extra row cap (it is the remedy the refusals suggest).
- CR-02 fixed: slots are awaited on the event loop before a worker thread is used; the queue is bounded at 16.
- CR-03 fixed for `var_es` GARCH methods: refits are capped by window (266 at window 250) and the refusal names `step`. There is still no time limit or cancel for a running computation.
- CR-04 fixed: an index over the raw columns replaces the lists x columns scan, a save holds at most 50,000 numeric lists, and saving takes a slot.
- CR-05 partly fixed: `test_audit_fixes_app.py` is in the `ml` job, CI passes `--timeout` (`pytest-timeout` added to `dev`; not installed locally, so not tried), tests for CR-01..03 added. No general time/memory regression guard.
- CR-06 fixed: at most 500 saves and 200 reports.
- CR-07 fixed: both deletes take `_STORE_LOCK`.
- CR-08 fixed: `make ci` matches the pytest flags, runs clippy and lists the CI-only jobs.
