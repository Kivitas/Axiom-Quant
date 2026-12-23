# AXIOM QUANT: defensive security review

Date: 2026-12-23. Scope: `axiom/app`, `axiom/data`, the static frontend, report/export builders, CI, packaging, git history.
This is a point-in-time review. It does **not** establish that the project is secure.

**Method.** Source reading; probes with FastAPI `TestClient` and a local `python -m axiom.app` server, using a throwaway
`AXIOM_HOME` and dummy keys; `pip-audit` on the frozen `.venv` package list; pattern scan of the git history.
No outside service was probed. Installed stack: FastAPI 0.168.4, Starlette 1.11.2, uvicorn 0.58.0. No code was changed.

**Labels.** VERIFIED = reproduced by running it. HYPOTHESIS = from reading the code or known behaviour, not reproduced.

**Threat model.** Single user, server on loopback. Attackers considered: (a) a web page open in the same browser, (b) another
local user or process, (c) a crafted file the user uploads or opens, (d) a hostile or faulty provider, (e) supply chain.

## Summary

| ID | Sev | Status | Finding |
|----|-----|--------|---------|
| SEC-01 | P1 | VERIFIED | No Host check: DNS rebinding reaches the whole API |
| SEC-02 | P1 | VERIFIED | Cross-site requests reach upload and body-less POSTs |
| SEC-03 | P1 | VERIFIED | Allowed FastAPI versions (e.g. 0.110) accept cross-site JSON |
| SEC-04 | P1 | VERIFIED | Small Parquet file expands to gigabytes of memory |
| SEC-05 | P2 | VERIFIED (part) | No request-body size limit; other resource use unbounded |
| SEC-06 | P2 | VERIFIED (headers) | App pages and API send no CSP, anti-framing or nosniff headers |
| SEC-07 | P2 | HYPOTHESIS | No authentication: any local process or user can use the API |
| SEC-08 | P2 | VERIFIED | Markdown exports pass raw HTML and `javascript:` links through |
| SEC-09 | P2 | VERIFIED | Full tracebacks with exception text are logged despite the "no message" intent |
| SEC-10 | P2 | HYPOTHESIS | `torch>=2.2` floor allows the `weights_only=True` RCE (CVE-2025-32434) |
| SEC-11 | P2 | HYPOTHESIS | CI: no `permissions:`, mutable action tags, unpinned installs |
| SEC-12 | P3 | VERIFIED | Malformed input yields 500s (export, provider `params`) |
| SEC-13 | P3 | VERIFIED (scan) | One dependency advisory (pillow); no lock file; Rust not audited |
| SEC-14 | P3 | HYPOTHESIS | TimesFM weights not revision-pinned; unbounded research downloads |

No P0 was found. That means none was found by these checks, not that none exists.

## Findings

### SEC-01 (P1, VERIFIED): DNS rebinding
`axiom/app/server.py:126-131` (`create_app` adds no middleware); `axiom/app/__main__.py:18`.
- **Evidence.** `GET /api/state` with `Host: evil.example:8765` returns 200, both in `TestClient` and on the real server
  (`Host: attacker.test`).
- **Impact.** A page whose domain is re-pointed to 127.0.0.1 is same-origin with the app. It can read datasets (including
  private uploads), saves and reports, delete them, set the webhook token or provider keys, and spend the user's provider
  quota with keys held in memory or the environment. No endpoint returns a stored key. Browser private-network protections
  vary and were not tested.
- **Fix.** `TrustedHostMiddleware` allowing only `127.0.0.1`, `localhost`, `[::1]` (check that the Starlette version parses
  the IPv6 form), plus `testserver` only in tests.
- **Test.** Foreign `Host` gets 400 on `/`, a GET, a POST and a DELETE.

### SEC-02 (P1, VERIFIED): cross-site request forgery
`axiom/app/server.py:524-541` (multipart upload), `289-292` (`/test`); no `Origin` or `Sec-Fetch-Site` check anywhere.
- **Evidence.** `POST /api/uploads` multipart with `Origin: http://evil.example` returns 200 and creates a dataset.
  `POST /api/providers/fred/test` with the same Origin reaches the handler (401 only because no key was set).
- **Impact.** Any web page can, without rebinding and without reading the response, inject attacker data into the dataset
  list, trigger authenticated provider calls, and deliver the SEC-04 memory bomb.
- **What already holds.** On FastAPI 0.168.4, JSON endpoints reject no-Content-Type, `text/plain` and form bodies (422).
  DELETE/PUT need a preflight, which gets 405 with no CORS headers.
- **Fix.** Middleware that rejects unsafe methods when `Origin` is present and not the app's own, or `Sec-Fetch-Site` is
  `cross-site`/`same-site`; also require a custom header (e.g. `X-Axiom-CSRF`) that `static/js/api.js` and the other
  `fetch` calls send. Exempt only the token-authenticated webhook receiver.
- **Test.** Cross-origin multipart upload and `/test` get 403; same-origin still works.

### SEC-03 (P1, VERIFIED): dependency floor re-opens JSON CSRF
`pyproject.toml:32` (`fastapi>=0.110`).
- **Evidence.** In a scratch venv with FastAPI 0.110.0, a POST **without** `Content-Type` and with a foreign Origin returned
  200 for `/api/webhooks/tradingview/token`, `/api/providers/fred/key` and `/api/watchlists`. A browser can send that as a
  simple request (`fetch` with an untyped Blob, `mode: "no-cors"`). `text/plain` was rejected.
- **Impact.** On such an install any web page can replace provider keys or set a webhook token it knows.
- **Fix.** Raise the floor to a release with strict JSON content type (verify the exact first version from FastAPI release
  notes) and add the SEC-02 guard, which does not depend on the framework.
- **Test.** POST each JSON endpoint without Content-Type and expect rejection; run one CI job at minimum versions.

### SEC-04 (P1, VERIFIED): decompression bomb on upload
`axiom/app/uploads.py:49,82,100` (only compressed size is checked); `axiom/app/state.py:47` then serialises the whole table
to CSV to hash it, and `copy()` at `state.py:112` duplicates it.
- **Evidence.** A 340 KB zstd Parquet (20 M rows x 4 zero columns) parsed to a 640 MB DataFrame, process peak RSS about
  1.6 GB, before storage and hashing. The 50 MB upload limit allows far larger expansions (not run). A 767 KB XLSX expanded
  to 13 MB of XML with modest memory; larger XLSX bombs are a HYPOTHESIS.
- **Impact.** Memory exhaustion of the app or machine; reachable from any web page via SEC-02.
- **Fix.** Before decoding: Parquet metadata (`pyarrow.parquet.ParquetFile(...).metadata`: rows, columns, total
  uncompressed row-group bytes) and XLSX zip `infolist()` (total size and ratio), with hard caps; cap rows x columns for CSV
  too, and cap total memory across stored datasets.
- **Test.** Generated high-ratio Parquet and XLSX are rejected with `UploadError` without a large RSS increase.

### SEC-05 (P2, VERIFIED in part): unbounded bodies and resources
- VERIFIED: an 80 MB JSON body to `/api/indicators` was read and parsed before validation. There is no global body limit
  (`server.py:126`), so `saves.MAX_BYTES` applies only after the body is in memory (`saves.py:266-268`).
- HYPOTHESIS: multipart uploads are spooled to disk in full before `server.py:527` reads `MAX_BYTES + 1`; number of
  datasets, saves and reports is unlimited; no rate or concurrency limit outside the webhook (`state.py:210`), so parallel
  `simlab` runs at `n_paths` 5000 x `n_steps` 5000 (`simlab.py:302,363`) can exhaust memory; analysis run time grows with an
  uncapped row count; `french.py:12-18` reads a zip member with no size cap.
- **Fix.** ASGI body-size middleware (per route: small for JSON, ~51 MB for upload); count and byte quotas; a semaphore for
  heavy jobs; a cap on the product `n_paths * n_steps`.
- **Test.** Oversized body gets 413 before the handler; over-quota requests get a typed error.

### SEC-06 (P2, VERIFIED headers, HYPOTHESIS exploit): no browser hardening headers
`axiom/app/server.py:74-75,674`.
- **Evidence.** `/` and `/api/health` responses carry no `Content-Security-Policy`, `X-Frame-Options`,
  `X-Content-Type-Options`, `Referrer-Policy` or `Cross-Origin-Resource-Policy`. Only the export routes set two of these.
- **Impact.** The app can be framed and clicked through (delete actions); no second line of defence if an XSS is added.
- **Fix.** One middleware: `default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline';
  object-src 'none'; base-uri 'none'; frame-ancestors 'none'`, plus `nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cross-Origin-Resource-Policy: same-origin`. Exercise the UI in a browser under the policy.
- **Test.** Header assertions on `/`, a JS asset, an API GET and an error response.

### SEC-07 (P2, HYPOTHESIS): no authentication
`axiom/app/server.py` (no auth dependency on any route except the webhook receiver).
- **Impact.** On a shared machine, container or forwarded port, any local user or process can read data and use the keys.
  The bind address is correctly `127.0.0.1` (VERIFIED: listener `0100007F:22C3` for port 8899), so this needs local access.
- **Fix.** Random per-launch token printed with the URL, exchanged for an `HttpOnly; SameSite=Strict` cookie. It also
  strengthens SEC-01 and SEC-02.
- **Note.** TradingView alerts, to my knowledge, cannot set custom headers, so the header-token webhook
  (`server.py:398-405`) would need a relay. Verify this, and never document exposing the port to receive alerts.
- **Test.** Requests without the cookie/token get 401.

### SEC-08 (P2, VERIFIED): HTML in Markdown exports
`axiom/app/saves.py:364-435`, `axiom/app/extras.py` `report_md`.
- **Evidence.** A save whose title and notes contain `<script>`, `<img onerror>` and `[c](javascript:...)` produced `.md`
  save and report exports containing them verbatim.
- **Impact.** Script runs if the file is rendered by a viewer that allows raw HTML. Fields include provider-supplied labels
  and uploaded column names, not only the user's own text. The app itself serves these as attachments.
- **Fix.** One `md_escape` for every interpolated string (HTML-escape `<`, `>`, `&`; escape link syntax and newlines in
  headings and table cells). Use fences longer than any backtick run inside JSON blocks.
- **Test.** Hostile strings in every field; no raw tag or live link in the output.

### SEC-09 (P2, VERIFIED): traceback logging
`axiom/app/server.py:193-196`.
- **Evidence.** On the real server, the request in SEC-12 logged `unhandled TypeError ...` followed by the full traceback and
  `TypeError: Provider.fetch_series() got multiple values for argument 'symbol'`. Starlette's server-error layer re-raises
  after the `Exception` handler, and uvicorn logs it.
- **Impact.** Exception text may hold user data or a secret and is not scrubbed. No key appeared in this reproduction.
- **Fix.** Catch in an outer ASGI/HTTP middleware that does not re-raise, or add a logging filter on `uvicorn.error` that
  drops `exc_info` / scrubs with `state.keys.scrub`.
- **Test.** Force an exception containing a sentinel; `caplog` across all loggers must not contain it.

### SEC-10 (P2, HYPOTHESIS): vulnerable torch versions permitted
`pyproject.toml:25,29`; `axiom/decide/hybrid.py:216`.
- **Evidence.** The loader correctly passes `weights_only=True`, but CVE-2025-32434 allows code execution through that path
  in torch before 2.6. Not reproduced; torch is not in the scanned `.venv`.
- **Fix.** Require `torch>=2.6`; keep the "no untrusted checkpoints" warning.
- **Test.** Assert the packaging floor.

### SEC-11 (P2, HYPOTHESIS): CI hardening
`.github/workflows/ci.yml:2,11-18,42-43`.
- No `permissions:` block (token scope falls back to repo/org default). Actions referenced by mutable tags or branch
  (`@v4`, `@v5`, `dtolnay/rust-toolchain@stable`). Unpinned `pip install`. Recursive submodule checkout runs third-party code
  in the job's context. `persist-credentials` is left on.
- **Fix.** `permissions: contents: read`; pin actions to commit SHAs with Dependabot; `persist-credentials: false`; a
  constraints file; add `pip-audit` and `cargo audit` jobs.
- **Good.** Triggers are `push`/`pull_request` only (no `pull_request_target`), and no secrets are referenced.

### SEC-12 (P3, VERIFIED): unvalidated shapes give 500
- A save with `response.result = {"tables": ["a"], "series": 5}` is accepted, then `?format=html` export fails with
  `AttributeError` (500) (`saves.py:415-428,559-568`). Report export uses the same unchecked access.
- `params: {"symbol": "a"}` or `{"self": "a"}` on fetch gives `TypeError` (500) (`server.py:283,331`; `_validate_fetch_args`
  does not reserve these names). Add `symbol`, `start`, `end`, `self` to the refused names.
- **Fix/test.** Validate result shapes at save time; both cases return 422.

### SEC-13 (P3, VERIFIED scan): dependencies
- `pip-audit` (59 pinned packages, `--no-deps`): one advisory, `pillow 13.0.0`, `CVE-2026-137940`, with no fix version
  listed. I did not assess its reachability.
- No Python lock or constraints file, so users and CI resolve different versions.
- Not done: `cargo audit` of `engine/Cargo.lock`; review of the Rust `unsafe` code; review of the `third_party/rhen`
  submodule; optional extras not installed in `.venv` were not scanned.

### SEC-14 (P3, HYPOTHESIS): supply-chain and download limits
- `axiom/forecasting/timesfm_wrapper.py:114` loads `google/timesfm-3.0-pytorch` without a `revision`; pin a commit.
- `axiom/data/store.py:46-65` reads responses with no size cap (offline research path, fixed hosts).
- `axiom/paper/build.py:700-708` runs LaTeX without `-no-shell-escape`; add it (sources are repo-owned).

## Checked and found sound (within what was tested)

- **Bind address:** hard-coded `127.0.0.1`; no CORS middleware and no `Access-Control-Allow-Origin` observed.
- **Docs endpoints:** `docs_url`, `redoc_url`, `openapi_url` disabled.
- **Frontend XSS:** no `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `eval`, `new Function` or `srcdoc` under
  `static/js`; `ui.el` inserts text nodes; external docs links require `https://` and use `rel="noopener noreferrer"`.
  This was a pattern search plus partial reading, not a browser test.
- **HTML exports:** hostile strings in title, notes, tables, series names and text produced no raw `<script>` or `<img>` in
  save or report HTML; both carry a restrictive CSP and are served as attachments with `nosniff`.
- **CSV/formula injection:** no CSV export exists in the server, and no `text/csv` export was found in the frontend.
- **Path traversal:** strict ID regexes plus parent-directory checks for saves, reports, watchlists; `store.fetch` checks
  containment; tried encoded traversal IDs got 404/422.
- **Local files:** atomic writes, mode 0600.
- **SSRF:** provider hosts are hard-coded; symbols go into query parameters or quoted path segments; redirects are not
  followed (httpx default). A `..` symbol may change the path on the *same* provider host in adapters using
  `quote(..., safe="")`; consider rejecting it everywhere, as the Alpaca adapter does.
- **Secrets:** keys held in memory; parameter names resembling secrets refused; provider errors redacted; validation errors
  do not echo input; key responses return only booleans.
- **Webhook receiver:** disabled by default, constant-time token comparison, 64 KB streamed limit, rate limit, ring buffer.
- **Deserialization:** no `pickle`, `joblib`, `yaml.load` or `allow_pickle` use found; `torch.load` uses
  `weights_only=True` (but see SEC-10); the Hugging Face encoder pins a revision and fetches safetensors only.
- **Subprocesses:** argument lists, no `shell=True`.
- **Git history:** pattern scan of all 49 reachable commits found no real-looking credentials or key files (only test
  fixtures matched). A regex scan cannot prove absence; consider `gitleaks` in CI.

## Suggested order

1. SEC-01, SEC-02, SEC-03, SEC-06 together (one security middleware module, plus the dependency floor).
2. SEC-04 and SEC-05 (limits).
3. SEC-09, SEC-08, SEC-10, SEC-11.
4. SEC-07 (decide on the launch token), then the P3 items.

Also update `SECURITY.md` once fixed: loopback binding alone does not protect against SEC-01 or SEC-02.

## Resolution (2026-12-23)

| ID | Status | Note |
|----|--------|------|
| SEC-01 | Fixed | Host allow-list. `testserver` is accepted only for Starlette's in-process test client. |
| SEC-02 | Fixed | Origin / Sec-Fetch-Site check. No custom CSRF header was added. |
| SEC-03 | Fixed | `fastapi>=0.132` (checked: 0.131 accepts an untyped JSON POST, 0.132 rejects it); `starlette>=1.3.1`, `python-multipart>=0.0.31`, `pyarrow>=17`. No minimum-versions CI job. |
| SEC-04 | Fixed | See BE-04. |
| SEC-05 | Partly | Body, upload, dataset and job limits. No cap on the number of saves/reports or on `n_paths * n_steps` (`simlab.py` not in scope). |
| SEC-06 | Fixed | CSP needs no `unsafe-inline`; checked in Chromium across all pages with an upload (not every button). |
| SEC-07 | Not fixed | No launch token: it changes how every client and the UI connect and needs a product decision. Documented in `SECURITY.md`. |
| SEC-08 | Fixed | |
| SEC-09 | Fixed | Unhandled errors are caught before uvicorn; messages and tracebacks redacted by pattern (not a guarantee). |
| SEC-10 | Fixed | `torch>=2.10` (CVE-2025-32434 and CVE-2026-24747), `transformers>=4.53`, `pytest>=9.0.3`. Not install-tested: torch/transformers are absent here. transformers advisories fixed only in 5.x remain (`<6` allows 5.x, the floor does not require it). |
| SEC-11 | Partly | `permissions: contents: read`, `persist-credentials: false`, timeouts. Actions not SHA-pinned; no constraints file or audit job. |
| SEC-12 | Fixed | |
| SEC-13 | Not fixed | pillow advisory has no fixed version listed; no lock file; Rust not audited. |
| SEC-14 | Partly | Download and zip-member caps. TimesFM revision pin and `-no-shell-escape` are in modules outside this pass. |

Architecture items handled here: ARCH-01 (wheel), ARCH-02 (`core/paths.py`, pins shipped; `lob/`, `decide/`, `paper/` still use
checkout paths), ARCH-03 (extras), ARCH-04 (`code_version` hashes all of `axiom/**/*.py`), ARCH-07 (serialisers moved; `_PackDict`
unchanged), ARCH-11 (dataset caps). QA: 01, 02, 05, 06, 08 (by configuration; no fresh-venv install), 14 fixed; 03 and 07 not
fixed; 04 cause found (`portfolio/optimizers.risk_parity` line search, not changed here).
