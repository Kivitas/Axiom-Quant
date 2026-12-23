# Security critique (independent review, 2026-12-23)

Scope: `axiom/app` (security, limits, uploads, errors, routes, saves, extras, state), provider transport, static JS, CI, `pyproject.toml`.
Method: code reading, probes against a local server on 127.0.0.1 and `TestClient`, and 195 passing tests
(`test_uploads`, `test_app_saves`, `test_overhaul_backend`, `test_v2_stock_hub_and_security`, `test_overhaul_integration`).
This is a bounded review, not a statement that the app is secure. No code was changed.

## Findings

### CS-01 (high): a small .xlsx makes the server allocate hundreds of MB to GB
- Evidence: a 126 KB workbook (3,000 cells that share one 32,000-character string) uploaded to `/api/uploads` returned 200. Peak RSS grew by 514 MB and the response was 640 KB.
- Cause: `_check_xlsx` bounds the unzipped XML and the cell count, not the expanded text. `state._add` then calls `table_sha256` (`df.to_csv` into one string, then `.encode`) **before** `_check_budget`.
- Extrapolation (not run): growth is linear, so about 100,000 such cells would need more than 10 GB. The process would die and lose every loaded dataset.
- Fix: count string lengths per cell in `_check_xlsx` against a byte limit. Check the dataset budget before hashing, and hash in chunks. Truncate long cells in `preview_rows`.

### CS-02 (high): Parquet list or nested columns are fully decoded before the size limit applies
- Evidence: a 627-byte file (one `list<int64>` row with 20 million zeros; footer `total_byte_size` 111) reached an Arrow peak of 502 MB. It was refused only after decoding (limit lowered to 20 MB for the test).
- Cause: the footer size is the encoded size. Only top-level string and binary columns are read dictionary-encoded, and `num_rows` does not count list elements. Memory grows with the element count, so larger counts exhaust memory (not run).
- Fix: reject nested types (the analyses need flat columns), or bound `md.row_group(i).column(j).num_values` before decoding.

### CS-03 (medium): no concurrency bound on uploads, resample, compare or indicators
- Evidence: `limits.slot()` is used only for analyses, the bundle and simulations (`routes/analyses.py`, `routes/simlab.py`). `routes/datasets.py` has none. Each upload may use about 500 MB or more, and the dataset budget is checked after parsing.
- Fix: put uploads behind a 1-2 slot semaphore and the other dataset computations behind `limits.slot()`.

### CS-04 (medium, deployment): the Host check is not authentication
- Evidence: a request with `Host: 127.0.0.1` and `X-Forwarded-For: 203.0.113.9` got 200 from `/api/state`. A tunnel or proxy that rewrites `Host` to loopback, or a raw TCP forward where the client chooses `Host`, exposes the whole unauthenticated API, including use of stored provider keys.
- `SECURITY.md` says this (keep the public Host, forward only the webhook path). Nothing enforces it.
- Fix: serve the webhook on a separate port that has only that route, or refuse non-webhook requests that carry forwarding headers. A per-run session token would be stronger.

### CS-05 (low): log redaction misses `Authorization: Bearer <token>`
- Evidence: `security.redact("Authorization: Bearer sk_live_ABCDEF123456")` returns `Authorization: *** sk_live_ABCDEF123456`; `Token abcdef1234567890` is unchanged.
- This affects only secrets that are neither a stored session key nor a secret-named environment variable.
- Fix: add a pattern for `(Bearer|Token|Basic)\s+\S+`, and cover it with a test.

### CS-06 (low): raw data can survive "raw data is not saved"
- Evidence: an uploaded column of 1,100 zeros followed by 1..60; a save carrying its last 63 values kept them. `saves._is_slice` tries only the first 1,000 candidate start positions.
- The client also supplies `response`, so stripping is a safeguard against accidents, not a control.
- Fix: search all candidates (for example, anchor on the rarest value in the window).

### CS-07 (low): CI and dependency supply chain
- `ci.yml`: actions are pinned by movable tags, and `dtolnay/rust-toolchain@stable` is a branch. There is no lock or constraints file, no dependency audit step, and `torch` comes unpinned from a second index. Sound: `contents: read`, `persist-credentials: false` on every checkout, no secrets used.
- Fix: pin actions to commit SHAs, add a constraints file and `pip-audit`.

### CS-08 (low): declarations for upload parsers
- `openpyxl` has no version floor, and `defusedxml` is neither declared nor installed (openpyxl recommends it against XML expansion attacks; no such attack was tried here).
- `.xls` is listed in `uploads.SUPPORTED`, but `xlrd` is not in the `app` extra.
- Fix: add `defusedxml` and a floor; declare `xlrd` or drop `.xls`.

### CS-09 (low): slow or waiting requests are unbounded
- Evidence: a POST that sent headers and no body was still held after 8 s. Also, `limits.slot` waiters each hold a worker thread for up to 30 s (code reading).
- Only local clients can do this by default. Fix: a body-read timeout and a non-blocking or short slot wait.

### CS-10 (low): parsing strictness
- With two `Origin` headers, only the first is checked: same-origin then `evil.com` got 200. Browsers do not send this; refuse duplicates anyway.
- `ID_RE`, and likely the other `^...$` id patterns, accept a trailing newline (`abc%0A` reaches the file lookup and returns 404; no traversal). Use `fullmatch`.

## Checked and held in these tests
- Host: duplicate or missing `Host` (rejected by h11), `localhost.`, `localhost:abc`, `127.0.0.1@evil.com`, comma lists, `[::1].evil.com`, `testserver` on a real server, and the webhook host on other routes were all refused. An absolute-form URI got 404.
- Origin: `null`, and an empty `Origin` with `Sec-Fetch-Site: cross-site`, got 403. A request with neither header is allowed by design (non-browser clients).
- Body limits: an oversize `Content-Length` and a 3 MB chunked body got 413. Deep nesting, a huge integer and a gzip-encoded request body got 400. No request decompression was observed.
- Path handling: id allow-lists plus a parent-directory check; a static `..%2f` probe got 404.
- XSS: the static JS uses `textContent` and `createElement`, and no `innerHTML` or `eval` sink turned up in a grep. Hostile titles, cells and notes produced no live `<script>` or `<img>` in save or report HTML and Markdown exports (JSON code fences excluded from the check), and no Markdown `javascript:` link.
- Secrets: keys stay in memory; validation errors do not echo input; the provider transport redacts the resolved key and secret from error text (code reading).
- CSV uploads have row and cell caps applied during the read.

## Not tested
- A real browser (CSP enforcement, DNS rebinding, the browser test files), and other OSes or Python versions.
- Known-vulnerability lookup for dependencies (no external services), and the claimed advisory floors.
- `httptools` or WebSocket-enabled uvicorn installs (neither package is installed); duplicate `Host` handling may differ there.
- Real tunnels, live providers, redirect behaviour with keys, and keyring lookups.
- CPU cost of each analysis, simulator, replay and report at its limits; disk growth from many saves or reports.
- XML expansion inside xlsx; the Rust engine; code outside the app and provider layers.
- Hand-edited save or report files (report section `index` is written to HTML unescaped; the export CSP blocks scripts when honoured).

## Resolution (2026-12-23, server side)

Tests: `tests/test_overhaul_critique_server.py`.

- CS-01 fixed: xlsx text is counted per cell (shared strings repeat) and capped at 50 MB before pandas reads the file; the dataset budget is checked before hashing; the hash is streamed; long preview cells are cut and say so. openpyxl still loads the unique shared-string table itself (capped at 100 MB unzipped).
- CS-02 fixed: nested columns, oversized fixed-width binary and `DELTA_BYTE_ARRAY` encoding are refused from the footer, before decoding.
- CS-03 fixed: uploads take one of 2 slots; indicators, resample, compare, replay start and saves share the 3 compute slots.
- CS-04 fixed as a safeguard, not as authentication: proxy headers with a loopback `Host` get 403 except on the webhook path (`AXIOM_ALLOW_FORWARDED=1` opts out). A raw TCP forward adds no headers and is still not detected.
- CS-05 fixed: `Bearer` / `Basic` / `Token` values are redacted.
- CS-06 fixed: every position of every column is searched.
- CS-07 partly fixed: a `pip-audit` CI job was added (not run here). Actions are NOT pinned to SHAs (they could not be looked up and verified offline) and there is NO constraints file (the local environment's versions do not all install on the 3.10 matrix entry).
- CS-08 fixed: `openpyxl>=3.1` and `defusedxml>=0.7` declared (defusedxml is not installed in the local environment), `.xls` dropped on the server; `static/js/data.js` still lists `.xls` in its file picker (UI).
- CS-09 fixed: the whole request body must arrive within 60 s (408); at most 16 requests wait for a slot, without holding threads.
- CS-10 fixed: duplicate `Origin` / `Sec-Fetch-Site` refused; id patterns use `fullmatch`.
