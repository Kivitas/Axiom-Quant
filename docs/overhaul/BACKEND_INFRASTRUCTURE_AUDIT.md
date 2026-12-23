# AXIOM backend and infrastructure audit

Scope: `axiom/app` (server, state, saves, uploads, bundle, replay, extras, analyses*, simlab*), `axiom/data`, packaging and CI.
No code was changed.

**Method.** Code reading, FastAPI `TestClient` fuzzing, and a real `uvicorn` server with a mock provider transport for latency
and concurrency. Python 3.13.18, FastAPI 0.168.4, Starlette 1.11.2, pandas 3.1.2, 4 CPUs, 15 GB RAM. Probe scripts are in
`/tmp/claude-0/s/001564373689/scratchpad/backend/` (`fuzz.py`, `p2.py` to `p9.py`). Timings are from this machine only.

**Caveats.** Other work was modifying the tree during the audit (`analyses_quant_v2.py`, `simlab_*.py`, `strategy.py`, several
pricing and risk modules), so results reflect the code at the time each probe ran. The first fuzz pass used the default provider
transport, so a few requests with dummy keys reached the real FRED API and got HTTP 400; later probes used a mock.

**Labels.** VERIFIED = reproduced by running code, or a plain fact of the code where noted "(code)". HYPOTHESIS = not reproduced.

**Severity.** P0 = exploitable or data-destroying now; P1 = serious security, correctness or availability defect;
P2 = robustness or contract defect; P3 = hygiene. No P0 was found. There is no database: state is in process memory plus JSON
files under `$AXIOM_HOME`.

## What holds up

- Error envelope `{error:{type,message}}` is consistent, validation errors do not echo input, and 500s do not leak messages.
- Save, report, annotation and watchlist ids are pattern-checked before path building. Writes are atomic with mode 0600.
- Provider keys are redacted from provider errors; `httpx` URL logging is filtered. Redirects are not followed (httpx default).
- `text/plain` JSON bodies are rejected (422), which blocks the simplest CSRF against JSON endpoints.
- Route handlers that compute are sync `def`, so they run in the thread pool. A 1 to 2 s simulation kept `/api/health` under 80 ms.
- Replay sessions (20) and the webhook inbox (200) are bounded. Polygon and Alpaca refuse truncated pages.
- Simulation output has no code path into `DatasetStore`.
- All 57 analyses on a clean 500-row random OHLCV dataset returned no 500.

## Summary

| ID | Sev | Status | Title |
|----|-----|--------|-------|
| BE-01 | P1 | VERIFIED | No Host/Origin check: DNS rebinding and cross-origin writes |
| BE-02 | P1 | VERIFIED | Portfolio analyses treat `volume` (and every numeric column) as an asset |
| BE-03 | P1 | VERIFIED | No compute budget: single requests run for minutes or exhaust memory |
| BE-04 | P1 | VERIFIED | No request body limit; upload cap applied after full receipt |
| BE-05 | P1 | VERIFIED | Degenerate but valid data gives 500 in many analyses and aborts research bundles |
| BE-06 | P2 | VERIFIED | Raw provider rows can be persisted in saves |
| BE-07 | P2 | VERIFIED | Saves of derived provider data lose the redistribution notice |
| BE-08 | P2 | VERIFIED | A malformed stored save breaks export and reports with 500 |
| BE-09 | P2 | VERIFIED | Wrong-typed input gives 500 |
| BE-10 | P2 | VERIFIED | One bad local file takes down a whole list endpoint |
| BE-11 | P2 | VERIFIED | Lost updates and limit overrun in local file stores |
| BE-12 | P2 | VERIFIED | Unbounded dataset registry |
| BE-13 | P2 | VERIFIED | Slow providers stall the whole API; no retry, deadline or size cap |
| BE-14 | P2 | VERIFIED | Errors are logged without traceback or request id |
| BE-15 | P2 | VERIFIED | Research-data cache is not concurrency-safe |
| BE-16 | P2 | HYPOTHESIS | Installed wheel would ship without the front end |
| BE-17 | P2 | HYPOTHESIS | Twelve Data history may be silently truncated |
| BE-18 | P3 | VERIFIED | API contract drift |
| BE-19 | P3 | VERIFIED | Health, configuration and deployment readiness gaps |
| BE-20 | P3 | VERIFIED | Empty provider responses become 0-row datasets; key test reports unverified success |

## Findings

### BE-01 (P1, VERIFIED): no Host or Origin validation
- **Where:** `axiom/app/server.py:126-131` (no middleware); `axiom/app/__main__.py:18`.
- **Evidence:** `GET /api/state` with `Host: evil.example` returned 200. `POST /api/providers/fred/key` with that host and origin
  returned 200. A cross-origin multipart `POST /api/uploads` and a body-less `POST /api/providers/fred/test` returned 200.
- **Impact:** A web page using DNS rebinding can read all loaded datasets and saved research, delete them, and spend the user's
  provider quota. Even without rebinding, simple requests can inject datasets and call `/test`. (Browser-side rebinding itself was
  not staged; the server-side acceptance is what was verified.)
- **Fix:** `TrustedHostMiddleware` allowing `127.0.0.1`, `localhost`, `[::1]` (and the test host, configurable). Reject
  state-changing requests whose `Origin` is present and not same-origin. Exempt nothing except the token-authenticated webhook,
  which needs its own host allowlist entry if exposed through a tunnel.
- **Test:** bad `Host` gives 400 on every route; foreign `Origin` on upload and `/test` gives 403; same-origin still works.

### BE-02 (P1, VERIFIED): `volume` silently used as a portfolio asset
- **Where:** `axiom/app/analyses.py:199`, default at line 250 (`cols = numeric_columns(ds)`).
- **Evidence:** upload `date,open,close,volume`; `POST /api/analyses/pf_frontier/run {"dataset_id":...}` returns 200 with
  `provenance[-1].columns == ['open','close','volume']`. With a constant volume column, 8 analyses (`pf_frontier`, `pf_risk`,
  `pf_hrp`, `pf_black_litterman`, `st_scenario`, `st_reverse`, `st_es_contribution`, `factor_grs_fmb`) return 500 `LinAlgError`.
- **Impact:** numerically wrong results that look valid. A note lists the column count but not that they are not assets.
- **Fix:** require explicit `columns` for panel analyses, or exclude OHLCV fields and refuse when fewer than two price series
  remain. Offer the multi-dataset `series` selector as the normal path.
- **Test:** an OHLCV dataset without `columns` returns 422; `volume` never appears in a default selection.

### BE-03 (P1, VERIFIED): no computation timeout or size budget
- **Where:** all of `analyses.run_analysis` (`analyses.py:1056`); `analyses_pairs.py:685` (`ou_bootstrap`, `n_boot x n` arrays),
  `analyses_pairs.py:721` (`causal_zscore`, `n x window`); no row limit per analysis.
- **Evidence (100,000 rows, about a 6 MB CSV):** `cdar_portfolio` 144.7 s. `regimes`, `cointegration`, `pairs_spread`,
  `st_tail_dependence`, `dcc_garch` and `hurst` each exceeded a 20 s probe alarm. `ou_fit` failed with
  `MemoryError: Unable to allocate 16.2 GiB` (12 GB ulimit). `hurst` scales 0.2 s at 2k rows, 14.6 s at 10k, 53.5 s at 20k
  (superlinear). Simulator `kelly_sim` at its maximum parameters took 14.5 s.
- **Impact:** one click can occupy a worker for minutes or get the process killed, losing all in-memory data. Intraday data
  reaches these sizes easily. Requests cannot be cancelled.
- **Fix:** a per-analysis `max_rows` (422 with counts); vectorisation in chunks; run heavy work in a `ProcessPoolExecutor` with a
  deadline, memory limit and a concurrency semaphore (504 or 503 with the reason).
- **Test:** parametrised over the registry: an oversized input returns 422 quickly; a stub slow job returns the timeout error
  and `/api/health` stays responsive.

### BE-04 (P1, VERIFIED): no request size limit
- **Where:** `server.py:60` (`BODY`), `server.py:527` (read after multipart spooling), `uploads.py:19,94-104`.
- **Evidence:** a 30 MB JSON body to `/api/watchlists` was parsed on the event loop (`/api/health` max 635 ms, RSS +136 MB)
  before returning 422. A 300 MB upload was fully received before the 50 MB rejection (13 s, RSS 355 to 648 MB). A 64 KB zstd
  Parquet file was accepted and expanded to 3,000,000 x 5 rows (peak RSS 1.2 GB). Larger bombs were not tried.
- **Fix:** ASGI middleware that counts streamed bytes: about 1 to 5 MB for JSON (saves up to 20 MB), 51 MB for uploads. For
  Parquet check row, column and uncompressed size from metadata before reading; for xlsx check zip member sizes.
- **Test:** oversize JSON and upload give 413 early (including chunked); a high-ratio Parquet gives 422 without materialising.

### BE-05 (P1, VERIFIED): degenerate valid data gives 500
- **Where:** analysis functions; `bundle.py:133-148` catches only the typed errors.
- **Evidence:** a constant price column gives 500 in `volatility`, `regimes`, `portfolio`, `lead_lag`, `granger`,
  `cointegration`, `kalman_hedge`, `ou_fit`, `pairs_spread`, `pf_hrp`, `pf_frontier`, `pf_black_litterman`, `factor_grs_fmb`,
  `rb_bootstrap`, `hurst`, `variance_ratio`, `acf_arch` (ValueError, LinAlgError, IndexError, TypeError, ZeroDivisionError), and
  all three research bundle presets. Huge values (near 1e308) or one `inf` break `granger`, `cointegration`, `pairs_spread`.
  Two collinear columns gave `LinAlgError` in the panel analyses. Simulator `order_book` with every parameter at its minimum
  returns 500 `ValueError`.
- **Fix:** shared pre-checks (zero variance, non-finite, collinearity, magnitude) raising `InsufficientDataError` or
  `InvalidInputError`; in `run_analysis` map `LinAlgError`/`ZeroDivisionError` to 422; in the bundle record any section exception
  as `status:"error"` and log it.
- **Test:** registry-wide parametrised test over these datasets asserting status in {200, 422}.

### BE-06 (P2, VERIFIED): raw provider rows can be saved
- **Where:** `saves.py:132-152,215-230`.
- **Evidence** (each returned 200 with provider values present in the stored file):
  (a) `include_data:true` with a request referencing a derived-from-provider dataset plus any upload: the provider check looks
  only at `kind=="provider"` and stripping is disabled entirely;
  (b) a 39-of-40 slice of a provider column;
  (c) the same response saved after the dataset was deleted.
- **Impact:** breaks the stated policy that raw provider rows are not saved. Needs a crafted or stale client response.
- **Fix:** follow `parent` provenance to the origin kind; strip raw data whenever any referenced origin is a provider; refuse
  saves whose `dataset_ids` cannot be resolved; detect contiguous sub-slices, or better, build saves server-side from a cached
  result id.
- **Test:** the three cases above must not contain the values or must return 422.

### BE-07 (P2, VERIFIED): derived datasets lose provider provenance in saves
- **Where:** `saves.py:155-156,236-238`.
- **Evidence:** resample a FRED dataset, save a result referencing it: `notices == []`.
- **Fix:** resolve provider names recursively through `parent_provenance`.
- **Test:** the save and its report carry the provider notice.

### BE-08 (P2, VERIFIED): stored saves are not schema-checked
- **Where:** `saves.py:182-184` (only shape of `response` checked), `saves.py:415-431,559-570`; `extras.py:623-638,690-701`.
- **Evidence:** `POST /api/saves` with `response:{"result":{"tables":[1]}}` returns 200; its `export?format=html` returns 500.
  The same applies to md, to reports built from it, and to non-list `series`/`text`.
- **Fix:** validate `result.tables/series/text` at save time, and make renderers skip wrong types (existing files).
- **Test:** hostile shapes give 422 on create; a hand-written bad file still exports.

### BE-09 (P2, VERIFIED): wrong types and unencodable text give 500
- **Evidence:**
  | Request | Error | Where |
  |---|---|---|
  | `resample {"rule":[]}` | TypeError | `extras.py:320` |
  | watchlist item `{"provider":[]}` | TypeError | `extras.py:223` |
  | fetch `{"params":{"symbol":"y"}}` | 500 (duplicate argument) | `server.py:283` |
  | lone surrogate `\ud800` in save, watchlist or report title | UnicodeEncodeError | `saves.py:266`, `extras.py:55` |
  | JSON nested 2,000 deep in a save | 500 | `saves.py` recursive walkers |
  | provider response of 100,000 nested `[` | RecursionError (all 10 adapters) | `base.py:388` catches only `ValueError` |
  | Polygon search payload `{"results":1,"status":"OK"}` | TypeError | `polygon.py` `parse_search` |
- **Fix:** `isinstance` checks before set or dict membership; reserve `symbol,start,end,asset_class,interval` in `params`; reject
  surrogates; add a nesting limit; catch `RecursionError` and adapter `TypeError/KeyError` as `ProviderSchemaError`. Typed Pydantic
  request models would remove most of this class.
- **Test:** turn `fuzz.py` cases into a parametrised test asserting no 500.

### BE-10 (P2, VERIFIED): one bad file breaks listing
- **Where:** `saves.py:291-298`, `extras.py:246-251,570-576`.
- **Evidence:** a file containing `[]` in `saves/`, `watchlists/` or `reports/` makes the matching list endpoint return 500.
  `create_watchlist` calls the list, so it breaks too (code).
- **Fix:** also catch `TypeError`/`AttributeError` and validate dict shape; report skipped files.
- **Test:** list returns the good entries with a bad file present.

### BE-11 (P2, VERIFIED): races on local files
- **Where:** `extras.py:271-285` (read-modify-write), `extras.py:262-267` and `172-175` (check then create).
- **Evidence:** concurrent name-only and items-only `PUT` lost one update in 37 of 100 trials. 120 concurrent creates on top of one
  existing list ended at 57 watchlists (limit 50). The annotation file cap has the same pattern (code). Replay uses a per-session
  lock and was not found racy.
- **Fix:** a lock per store (per id for updates); use an `updated_at`/ETag precondition for multi-tab edits.
- **Test:** the two concurrency probes as tests.

### BE-12 (P2, VERIFIED): datasets grow without bound
- **Where:** `state.py:84-123`; `extras.py:396` (derived datasets add more).
- **Evidence:** 100 uploads of 3.9 MB were all retained (101 datasets, RSS +183 MB). No count or byte cap exists. Each add also
  serialises the whole frame to CSV for hashing (`state.py:47`).
- **Fix:** total byte and count budget returning 413/409 with guidance (no silent eviction); report usage in `/api/state`.
- **Test:** exceeding the budget is refused and existing datasets remain.

### BE-13 (P2, VERIFIED): provider calls
- **Where:** `base.py:258,369-386`; `server.py:294-343`.
- **Evidence:** with 40 fetches waiting 8 s each, `/api/health` took 6.9 s (all thread-pool tokens in use). Code: one attempt, no
  backoff, `Retry-After` ignored, 30 s is a per-operation httpx timeout rather than a total deadline, response size unbounded, a new
  client per call; batch fetch of 10 symbols has no overall deadline (up to about 300 s).
- **Fix:** semaphore for outbound calls; make `health` `async def`; shared client; bounded retry with jitter for idempotent GETs
  on network errors and 502/503; cap streamed response bytes; batch deadline.
- **Test:** mock transport: health stays fast under 50 slow fetches; retry count; oversize response gives a typed error.

### BE-14 (P2, VERIFIED): unhandled errors are undiagnosable
- **Where:** `server.py:193-196`.
- **Evidence:** log output is only `unhandled UnicodeEncodeError on POST /api/saves`. No traceback, request id or duration. The
  app configures no logging for `axiom.*` loggers (code).
- **Fix:** log a scrubbed traceback (frames without values), return an `error.id`, add `--log-level`.
- **Test:** a forced exception logs the function name and id, and never the key.

### BE-15 (P2, VERIFIED): `data.store.fetch` under concurrency
- **Where:** `axiom/data/store.py:37-43,95-97`; `ROOT` at line 25.
- **Evidence:** 30 concurrent fetches of different ids (stubbed download, temporary directory): the manifest kept 4 of 30 entries
  and 5 calls raised `JSONDecodeError`. Writes of data and manifest are not atomic (code). `ROOT` is `parents[2]`, which for an
  installed package points into site-packages (code). The app server does not import this module; research scripts do.
- **Fix:** file lock, temp file plus `os.replace`, configurable data directory.
- **Test:** the concurrency probe keeps 30 of 30.

### BE-16 (P2, HYPOTHESIS): front end missing from the wheel
- **Where:** `pyproject.toml` (`packages.find` with no `package-data`).
- **Evidence:** `axiom_quant.egg-info/SOURCES.txt` lists no `axiom/app/static` file. A wheel could not be built (setuptools is not
  installed in `.venv`, and installing was out of scope). If confirmed, a non-editable install serves the JSON API only.
- **Fix:** `[tool.setuptools.package-data] "axiom.app" = ["static/**/*"]`.
- **Test:** CI builds the wheel, installs it in a clean venv and checks `GET /` returns 200.

### BE-17 (P2, HYPOTHESIS): Twelve Data truncation
- **Where:** `axiom/data/providers/twelvedata.py`, `build_request` and `parse`.
- **Evidence:** no `outputsize` is sent and no truncation is detected, unlike Polygon and Alpaca. The provider's documented default
  and maximum (from memory, not checked here) suggest short or capped history without warning.
- **Fix:** check current docs, send `outputsize`, and refuse or flag a full page.
- **Test:** mock a full page and expect the typed error.

### BE-18 (P3, VERIFIED): contract drift (`docs/APP_API.md` vs code)
All 49 API routes are mentioned in the document or its addenda, but:
- Upload form fields `date_column` and `sort_by_date` are undocumented (`server.py:525-526`).
- Fetch and upload also return `dataset_id`, `label`, `columns`, `rows`; dataset GET also returns `total_rows, offset, limit, dataset`.
- `DELETE .../key` returns `session_key_cleared`, and `key_present` can stay true through env or keyring, not `false` as written.
- `/api/health` also returns `code_version`.
- Unknown replay session: `GET` gives 422 `InvalidInput` (not 404), while `DELETE` gives 200 `{deleted}` (`replay.py:241-246,314`).
- `openapi_url=None` and `dict` bodies mean no machine-checkable schema (`server.py:128`).

**Fix:** update the document; return 404 for unknown replay ids; add response models and a test comparing the route list and
schemas with the document.

### BE-19 (P3, VERIFIED, code): operations
- `/api/health` is a static `ok:true`: no dataset memory, writability of `AXIOM_HOME`, or worker saturation.
- Configuration is only `--port` and `AXIOM_HOME`; limits are constants; host is fixed to loopback.
- No lock or constraints file, container image or release job. The `app` extra includes `playwright` (a test tool) at runtime.
- CI excludes the five browser and end-to-end test files.
- State, keys and replay sessions live in one process, so multiple workers would break it; this should be stated.
- `AXIOM_HOME` itself was created with mode 0755 (subdirectory 0700, files 0600).

**Fix:** readiness details in health; a settings object; a lock file; split the test extra; an e2e CI job. **Test:** settings
override test; health reports an unwritable home.

### BE-20 (P3, VERIFIED): weak success signals
- `{"observations":[]}` (FRED) or `[]` (Tiingo, EODHD, FMP) creates a 0-row dataset with 200.
- `POST /api/providers/nasdaqdata/test` returns `ok:true` with a dummy key because no request is made (`base.py:453-454`).

**Fix:** return a typed "no data for this range" error; return `ok:null, status:"not verifiable"`. **Test:** both cases.

## Data provenance

Kinds (`provider`, `upload`, `derived`, `simulation`) are kept apart, and mixed panels list each source. No silent mixing of
simulated and real data was found in the dataset store. The gaps are in persistence (BE-06, BE-07) and in column semantics (BE-02).
Saves trust the client-supplied response, so a save is a record of what the client sent, not a server attestation (code); exports
should say so or saves should be built from server-side results.

## Suggested order

1. BE-01, BE-02.
2. BE-04, BE-03 (shared limits and execution layer).
3. BE-05, BE-09, BE-08, BE-10 (one fuzz-derived test module).
4. BE-06, BE-07, BE-11, BE-12, BE-13, BE-14.
5. The rest.

## Resolution (2026-12-23)

Tests: `tests/test_overhaul_backend.py`, `tests/test_overhaul_backend_browser.py`. Final run (uncommitted tree with concurrent work
by others): non-slow non-browser 2542 passed, 14 skipped; slow 14 passed, 8 skipped; browser 51 passed. CI itself has not run.

| ID | Status | Note |
|----|--------|------|
| BE-01 | Fixed | Host allow-list, Origin / Sec-Fetch-Site check (`app/security.py`); webhook-only tunnel hosts. |
| BE-02 | Fixed | `volume` (and open/high/low when `close` exists) no longer chosen by default; rv_/chain_/microstructure unaffected. |
| BE-03 | Partly | Row/column caps, regimes restart budget, 3 job slots, bundle time budget. No per-job deadline or process isolation; caps come from single-core timings and `dcc_garch` / `regimes` at the cap can still take tens of seconds. Simulator parameter caps are unchanged. |
| BE-04 | Fixed | Streaming body limit; Parquet/XLSX/CSV row, column, cell and expanded-size caps. Parquet is counted batch by batch, so one batch of very large strings can overshoot before rejection. |
| BE-05 | Fixed | Numerical failures become 422; bundle records failing sections. Results on degenerate data are not otherwise validated. |
| BE-06 | Partly | Provider ancestry followed; contiguous sub-slices stripped; unresolved provider/derived ids refused. Values that are subsampled, reordered, rescaled or placed in table rows are not detected; saves still trust the client's response. |
| BE-07 | Fixed | Provider notice follows `parent_provenance`. |
| BE-08 | Fixed | Shapes checked on save; renderers normalise old files. |
| BE-09 | Fixed | See fuzz tests. |
| BE-10 | Fixed | |
| BE-11 | Fixed | Single-process lock; two server processes sharing one `AXIOM_HOME` can still race. |
| BE-12 | Fixed | Count and byte budget, 409, no eviction. Usage is not reported in `/api/state`. |
| BE-13 | Fixed | Retry, deadline, size cap, outbound semaphore, batch deadline. `Retry-After` is ignored; a client per call remains. |
| BE-14 | Fixed | Redacted traceback and error id. |
| BE-15 | Fixed | Atomic writes and lock (`flock` on POSIX only). |
| BE-16 | Fixed | Confirmed; wheel now ships `static/` (built and served from a clean venv). |
| BE-17 | Fixed | `outputsize=5000` sent, full page refused (limit taken from the adapter's own documented spec; no live call). |
| BE-18 | Documented | Addendum in `docs/APP_API.md`; replay status codes unchanged. |
| BE-19 | Partly | `--log-level`, host options, async health. No readiness checks, lock file or settings object. |
| BE-20 | Partly | Empty provider responses are now 502; `nasdaqdata` key test still reports `ok:true` without a request. |
