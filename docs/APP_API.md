# AXIOM app: HTTP contract (backend <-> frontend). Binding for both workers.
Base: `http://127.0.0.1:8765`. JSON only. Server: FastAPI (+uvicorn). Frontend: static files in axiom/app/static served at `/`.
All series are `{"dates": [ISO strings], "columns": {name: [number|null]}}`; null = missing (never filled). Every response that carries
data or model output includes `"provenance": [Provenance...]`; nothing numeric is ever embedded in the frontend or backend source.

Provenance (provider data): `{kind:"provider", provider, endpoint, params, retrieved_at, sha256, rows}`;
(upload): `{kind:"upload", filename, sha256, uploaded_at, rows, cols, transformations:[str]}`;
(simulation): `{kind:"simulation", simulator, params, seed, watermark:"SIMULATION - not market data", on_real_data: false|{dataset_ids:[...]}}`.

GET  /api/state                      -> {datasets:[{id, label, kind, rows, cols, provenance}], providers:[{name, env_var, key_present, status}]}   (empty lists by default)
POST /api/providers/{name}/key       body {key} -> {key_present:true}      (key kept in server process memory only; never persisted, logged or echoed)
DELETE /api/providers/{name}/key     -> {key_present:false}
POST /api/providers/{name}/fetch     body {symbol, start?, end?, params?} -> {dataset_id, preview_rows:<=20, provenance}   errors: HTTP 4xx/5xx with {error:{type, message}} where type is the typed provider error name; never a fallback
POST /api/uploads                    multipart file (+ optional sheet) -> {dataset_id, preview_rows:<=20, provenance}   errors same shape
GET  /api/datasets/{id}?limit&offset -> {series, provenance}               (raw table always viewable)
DELETE /api/datasets/{id}
GET  /api/analyses                   -> [{id, title, description, inputs:[{name, kind:"series"|"panel", min_rows}], params:[{name,type,default,min,max}]}]
POST /api/analyses/{id}/run          body {dataset_id, column(s), params} -> {result:{tables:[...], series:[...], text:[...]}, provenance:[dataset provenance + code_version + params]}
GET  /api/simlab/simulators          -> [{id, title, params:[...], needs_dataset:false|true}]
POST /api/simlab/run                 body {simulator, params, seed, dataset_id?} -> {result, provenance:[simulation provenance], watermark:"SIMULATION - not market data", banner:"..."}
                                     with dataset_id => "simulation on real data" (e.g. paper trading) and the banner says "simulated trading on real data - no real orders".
GET  /api/health                     -> {ok:true, version}
Empty state: with nothing connected/uploaded, /api/state lists no datasets and every analysis run returns 409 {error:{type:"NoDataError"}}.
Frontend rules: first visit to the Simulation Lab opens a blocking modal ("Simulations are not real market data...") that must be acknowledged each session; every simulation chart carries a permanent watermark "SIMULATION - not market data" (and "SIMULATED ON REAL DATA - no real orders" for dataset-driven runs); no chart is drawn without data from the API; empty pages show "Connect a provider" / "Upload a file".

## Addendum (2026-11-25): multi-asset data, indicators, strategy tester, saved research, branding
Branding: app name **AXIOM**, developer **kivitas**. `GET /api/health` -> {ok, version, app:"AXIOM", developer:"kivitas"}. Every export/report header reads
"AXIOM by kivitas". The UI shows the name in the nav and footer. No other personal details anywhere.

Multi-asset (TradingView-style). Providers are the only source; NO bundled symbol lists (symbol search calls the provider's own search endpoint).
POST /api/providers/{name}/fetch  body {symbol, asset_class?: "stock"|"etf"|"index"|"crypto"|"fx"|"commodity"|"macro", interval?: "1d"|"1h"|"15m"|"5m"|"1m"|"1w"|"1mo", start?, end?, params?}
  -> OHLCV columns when the provider supplies them (open, high, low, close, volume), else value. A provider/asset_class/interval it does not support raises 422 UnsupportedRequestError (never a silent substitute).
GET  /api/providers/{name}/search?q=&asset_class=  -> {results:[{symbol,name,asset_class,exchange,currency}], provenance}  (provider-reported only)
GET  /api/providers/capabilities -> {providers:{name:{asset_classes:[...], intervals:[...], search:bool, verified:"docs"|"unverified"}}}
POST /api/indicators  body {dataset_id, indicators:[{name, params}]} -> {series:[{title, panel:"price"|"separate", columns, x}], provenance}
  names: sma, ema, wma, rsi, macd, bollinger, atr, stochastic, adx, donchian, vwap (needs volume), obv, rolling_vol. Computed only from the dataset.
Strategy tester = simulator id "strategy_tester" (needs_dataset true, via /api/simlab/run). params: rule in {buy_hold, sma_cross, ema_cross, rsi_reversion, bollinger_reversion,
  macd_cross, donchian_breakout, momentum, vol_target}, the rule's own params, initial_cash, fee_bps, slippage_bps, allow_short, position_fraction, stop_loss_pct?, take_profit_pct?.
  Signals use data through bar t and trade at bar t+1 open (or close if no open). Result: metrics table vs buy-and-hold, equity and drawdown series, trades table, price series + entry/exit markers
  `markers:[{x, side:"buy"|"sell", price}]`. Watermarked "SIMULATED ON REAL DATA - no real orders". Optional `compare_rules:[...]` runs several rules and reports the count tried (multiple-testing honesty note).
Saved research (local files, never a cloud service): AXIOM_HOME env (default ~/.axiom) /saves/<id>.json
POST /api/saves  body {kind:"analysis"|"simulation"|"strategy_test", title, notes?, request, response, include_data?:false} -> {save_id, saved_at}
GET  /api/saves -> [{save_id, kind, title, saved_at, watermark?}]      GET /api/saves/{id} -> full save      DELETE /api/saves/{id}
GET  /api/saves/{id}/export?format=json|md|html -> downloadable file. Header "AXIOM by kivitas", title, notes, saved_at, code version, params, provenance (dataset ids + hashes, provider, endpoint, retrieved_at),
  results (tables/series), and for simulations the watermark text + banner on top and in every chart. Raw provider rows are NOT saved by default (provider terms often forbid redistribution);
  `include_data:true` is allowed only for the user's own uploads. A saved simulation is never loadable as a dataset. Saves containing provider-derived output carry a notice that redistribution is subject to the provider's terms (UNVERIFIED per provider).

## Addendum (2026-11-27): drawings, resample, compare, replay, watchlists, reports
All errors keep the `{error:{type,message}}` shape. Local files live under `$AXIOM_HOME` (atomic writes, mode 0600, strict ids, size limits).
Annotations (drawings), key = the dataset's provenance `sha256` (64 lowercase hex): `GET /api/annotations/{sha}` -> `{sha256, annotations, updated_at}` (empty list if none);
`PUT /api/annotations/{sha}` body `{annotations:[{id, type: trend|hline|vline|rect|fib|measure|text, points:[{t: bar date label, p: price}], text? (text type only, <=280 chars, control chars rejected), color?: c1..c6|text|amber}]}` (<=500 items, <=512 KB, unique ids; points: 2 for trend/rect/fib/measure, 1 otherwise);
`DELETE /api/annotations/{sha}` -> `{deleted, existed}`. Drawings render as SVG text only and are included in SVG/PNG chart exports; a saved chart/replay carries them in `request.annotations`.
Resample: `POST /api/resample {dataset_id, rule: 1m|5m|15m|30m|1h|2h|4h|1d|1w|1mo}` -> `{dataset_id, label, rows, preview_rows, provenance:[{kind:"derived", parent:{dataset_id, sha256, table_sha256}, transformation:{type:"resample", rule, aggregation, ...}, parent_provenance, sha256 (of the derived table)}]}`.
open=first, high=max, low=min, close=last, volume=sum (all-missing stays missing), other numeric columns = last; bars are left-labelled, weeks start Monday. 422 if the rule is not coarser than the dataset's bar size (never upsamples, never fabricates bars) or the dataset has no dates.
Compare: `POST /api/compare {datasets:[{dataset_id, column?}] (2..5)}` -> `{result:{tables (OLS hedge ratio: beta, alpha, R2), series (percent rebased to 100; ratio A/B; spread A - beta*B)}, labels, beta, provenance}`; rows matched on exact timestamps.
Replay (in-memory sessions; the client only ever receives bars <= cursor): `POST /api/replay/sessions {dataset_id, start, initial_cash?, fee_bps?, slippage_bps?, allow_short?}` -> `{replay_id, cursor, total_bars, series (bars 0..cursor), state, costs, watermark, banner, provenance}`;
`POST /api/replay/sessions/{id}/step {n<=500}` -> `{cursor, new_bars, new_from, state}`; `POST .../orders {side: buy|sell|close, qty?}` places an order at the cursor (fills at the next bar's open + slippage, rejected orders are logged with a reason); `GET`/`DELETE /api/replay/sessions/{id}`.
`state` = cash, shares, avg_price, equity, realized/unrealized P&L, fees, orders (pending|filled|rejected), markers, equity_series, `orders_string`.
Scoring: simulator `manual_replay` via `/api/simlab/run` (needs_dataset) with params `orders` ("bar:side[:qty];..."), `start_bar`, `end_bar` (-1 = last), costs; reads bars 0..end_bar only; result = metrics vs buy-and-hold, trades, order log; watermarked "SIMULATED ON REAL DATA - no real orders"; save with kind `strategy_test`.
Watchlists: `GET /api/watchlists` -> `{watchlists:[{id,name,items,created_at,updated_at}]}`; `POST` `{name, items?}`; `PUT /api/watchlists/{id}` `{name?, items?}`; `DELETE`. Item = `{provider, symbol, asset_class?}` only; any other field (prices etc.) is rejected.
Reports: `POST /api/reports {title, notes?, save_ids:[1..30]}` -> `{report_id, created_at, sections}`; `GET /api/reports`; `GET /api/reports/{id}`; `DELETE`; `GET /api/reports/{id}/export?format=html|md|json` (header "AXIOM by kivitas", table of contents, per-section provenance, watermark top and bottom of every simulation section and inside its charts, no raw provider rows; never loadable as a dataset).
`GET /api/state` datasets also carry `first_bar`/`last_bar` (ISO, null if no date column); dataset kind may be `derived`.

## Addendum (2026-12-21): Alpaca dual-secret, key test, batch fetch, TradingView CSV/webhooks, research bundle, quant_v2 packs
- `POST /api/providers/{name}/key` accepts optional `secret` (atomic validation before mutating `KeyStore`) for dual-secret providers (`alpaca`: `APCA-API-KEY-ID` + `APCA-API-SECRET-KEY`). Secret-only updates are permitted when the primary key is already configured.
- `GET /api/providers/capabilities` adds sibling `"meta": {name: {ticker_hint, rate_limit_note, docs_url, auth_fields, ...}}` without altering the 4-key `providers[name]` schema.
- `POST /api/providers/{name}/test` -> `{ok, status, latency_ms?, ...}` (raises scrubbed typed error on HTTP failure).
- `POST /api/providers/batch-fetch` body `{provider, symbols: [1..10], asset_class?, interval?, start?, end?, params?}` -> `{provider, results: [{symbol, ok, dataset_id?, label?, rows?, error?}]}` (deduplicates symbols case-insensitively, aborts remaining symbols on `MissingApiKeyError`/`ProviderRateLimitError`, scrubs session + env/keyring secrets).
- `POST /api/uploads` auto-detects TradingView CSV exports (`time` UNIX s/ms or ISO UTC + OHLC + optional `Volume`), maps `time` -> `date` and lowercases OHLCV headers, rejects case-colliding columns, logs transformations, and scans full content for `SAVE_MARKER`.
- TradingView (no public retail OHLCV API; no scraping):
  - `GET /api/integrations/tradingview` -> `{public_ohlcv_api: false, official_statement, supported_workflows, official_capabilities, webhook_endpoint, webhook_header, webhook_enabled, alert_count}`.
  - `POST /api/webhooks/tradingview/token` body `{token}` (16..512 non-space printable chars) -> `{enabled: true}`; `DELETE` disables.
  - `POST /api/webhooks/tradingview` requires `X-Axiom-Webhook-Token` header (`hmac.compare_digest`; 403 disabled, 401 invalid, 429 >60/min, 413 >64 KB streamed cap, scalar-only fields, scrubbed before slicing, strictly isolated from `DatasetStore`) -> `{accepted: true, alert_id}`.
  - `GET /api/webhooks/tradingview?limit=1..200` -> `{alerts, note}`; `DELETE` clears inbox.
- `POST /api/research/bundle` body `{dataset_id, column?, preset?: "full_stock"|"quick"|"risk_focus", params?}` -> `{bundle_id, preset, dataset_id, label, column, sections: [{id, title, status: "ok"|"skipped"|"error", result?, provenance?, reason?}], summary: {ok, skipped, error}, provenance}`.
- `POST /api/saves` adds `kind: "research_bundle"` (non-simulation; blocks simulation payloads/provenance/sections and walks `resp` for `dataset_id`s to prevent provider-data bypass); exported in JSON/MD/HTML with escaping and series summaries.
- Analysis pack `quant_v2`: `johansen_vecm`, `factor_grs_fmb`, `har_rv`, `dcc_garch`, `iv_gmm_reg`, `macro_recession_rules`, `coherent_risk_cdar`, `cdar_portfolio`.
- Simulation Lab pack `quant_v2` (21 total simulators, pure `needs_dataset=False`): `american_exotics_pricer`, `rates_bond_lab`, `sabr_smile_lab`, `heston_qe_lab`.

## Addendum (2026-12-23): request security, limits and error contract

**Access.** `Host` must be `127.0.0.1`, `localhost` or `[::1]` (any port), a name from `--allowed-host` / `AXIOM_ALLOWED_HOSTS`, or,
for `POST /api/webhooks/tradingview` only, a name from `--webhook-host` / `AXIOM_WEBHOOK_HOSTS`; otherwise 400 `BadHost`.
`POST/PUT/PATCH/DELETE` with an `Origin` other than `http(s)://<Host>`, or `Sec-Fetch-Site: cross-site|same-site`, get 403
`CrossOrigin` (the token-authenticated webhook is exempt). Clients that send no `Origin` are unaffected. Every response carries
CSP `default-src 'self'; ...; frame-ancestors 'none'`, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.
There is **no authentication**.

**Tunnels.** Run with `--webhook-host <public name>`; the tunnel must pass the public `Host` through (do not rewrite it to
localhost, which would expose the whole API) and should forward only the webhook path.

**Limits** (413/409/422/503; nothing is truncated):
- Bodies: 2 MB JSON, 25 MB `/api/saves`, 51 MB `/api/uploads` -> 413 `PayloadTooLarge`.
- Uploads: 2,000,000 rows, 1,000 columns, 10,000,000 cells, 500 MB decompressed -> 422 `UploadError`.
- Datasets in memory: 100 and 1024 MB (`AXIOM_MAX_DATASETS`, `AXIOM_MAX_DATASET_MB`) -> 409 `DatasetLimit`.
- Analyses: 100,000 rows by default, lower for expensive ones (`axiom/app/limits.py`) -> 422 `DataTooLarge`; the research bundle
  marks such a section `skipped`, and has a 120 s budget between sections.
- 3 concurrent analyses / bundles / simulations; 8 concurrent provider calls -> 503 `Busy`.
- Provider calls: one retry on network errors and 502/503/504, 60 s deadline, 50 MB response cap, 90 s per batch.

**Errors.** All errors are `{"error": {"type", "message"}}`; `InternalError` (500) adds `id`, which appears in the server log next
to a redacted traceback. A computation that fails numerically on the data is 422 `InvalidInput`. Request JSON may nest at most 40
levels; strings must be valid Unicode and integers 64-bit. Fetch `params` may not be named `self`, `symbol`, `start`, `end`.
A provider answer with no rows is 502. Saves are refused when a referenced provider or derived dataset is no longer loaded, or
when `result.tables/series/text` are malformed.

**Panel analyses without `columns`** skip `volume` (and `open/high/low` when `close` exists); if fewer than two remain: 422.

**Drift noted earlier.** Upload also accepts form fields `date_column`, `sort_by_date`; fetch/upload also return
`dataset_id, label, columns, rows`; `GET /api/datasets/{id}` also returns `total_rows, offset, limit, dataset`; key `DELETE` returns
`{key_present, session_key_cleared}` (`key_present` may stay true via environment or keyring); `/api/health` also returns
`code_version`; an unknown replay session is 422 on `GET` and 200 on `DELETE`.

## Addendum (2026-12-23, after the first critique cycle)

### `POST /api/uploads`
* Optional form field `date_order` = `dmy` or `mdy` (anything else: 422 `UploadError`). Without it, ISO dates and columns that
  can only be read one way are parsed automatically; a column that can be read both ways with different results is refused with
  a 422 `UploadError` whose message names `date_order`. A `date_order` that the data contradicts is refused.
* The response adds `column_types` (`{name: "numeric"|"date"|"text"|"boolean"|"empty"}`) and `warnings` (strings; also listed
  in `provenance.transformations` with the prefix `WARNING:`). Thousands separators are removed only when unambiguous, and said.
* Preview cells over 1000 characters are cut and say so. Parquet nested columns, `DELTA_BYTE_ARRAY` encoding and files with
  more than 50 MB of expanded text are refused. `.xls` is not supported.

### Limits and refusals
* Uploads (2 at a time), analyses, bundles, simulations, indicators, resample, compare, replay start and saves (3 at a time)
  queue for a slot; 503 `Busy` after 30 s or when 16 are already waiting.
* 422 `DataTooLarge`: simulators, compare and replay use the row caps of analyses; indicators return at most 2,000,000 values;
  `var_es` with `garch_n` / `fhs` is limited in the number of GARCH refits (raise `step`).
* 422 `InvalidInput`: at most 500 saved items, 200 reports and 50,000 numeric lists per save.
* 403 `Forwarded`: proxy headers with a loopback `Host` (see SECURITY.md). 408 `RequestTimeout`: the body took over 60 s.

## Addendum (2026-12-26): cancellable runs, re-running a save, CSV dialects, catalogue

### Runs that can be cancelled
* `POST /api/analyses/{id}/run`, `/api/research/bundle`, `/api/simlab/run` and `/api/saves/{id}/rerun` accept the header
  `X-Axiom-Job: <id>`, 8 to 64 characters from `A-Z a-z 0-9 _ -` (else 422 `InvalidInput`). An id used by a run that has not
  finished is refused with 409 `InvalidInput`. Without the header the run gets an id of its own.
* `GET /api/jobs` -> `{"jobs": [{"job", "what", "elapsed_s", "status"}]}`; `status` is `queued` or `running`, `what` a short
  description such as `analysis regimes`, `elapsed_s` counts from the request, waiting included.
* `DELETE /api/jobs/{id}` -> `{"job": id, "cancelled": bool}`, with the same `Host` / `Origin` checks as every other write.
  `true`: that run answers 409 `Cancelled`, also if its computation failed or timed out just as the request arrived.
  `false`: no such run, it has already finished, or it cannot be stopped (below).
* `python -m axiom.app` computes in separate worker processes. A run past the limit (`AXIOM_COMPUTE_TIMEOUT_S`, default 120
  seconds of computing, waiting not included) answers 504 `ComputeTimeout`; a worker that dies, for example out of memory,
  answers 500 `WorkerCrashed`. Closing the connection cancels the run. In each case the process is killed, its slot is freed and
  the next run works. A worker process that is not ready within 60 seconds of being started also answers 504 `ComputeTimeout`,
  with a message saying that the computation was not started; this time does not count towards the compute limit. A bundle starts no new section after 75 % of the limit (at most 120 s).
* `create_app()` as a library (`isolate=False`) computes in threads, which cannot be killed: a queued run can be cancelled, a
  running one cannot (`"cancelled": false`), there is no time limit, and closing the connection does not stop a run.
* A worker receives the request body and the datasets named in it. Provider keys and other secrets are not sent to it.

### `POST /api/saves/{id}/rerun`
Body `{"dataset_id"?: str}`, or none. Repeats the stored request of an analysis, comparison, simulation, strategy test or research
bundle, in the same queue and with the same limits as any run, and answers
`{"response": <the new answer>, "comparison": {"dataset_match", "dataset_checked", "code_match", "identical", "differences": [{"path", "saved", "now"}],
"n_differences", "not_compared": [path], "n_not_compared", "notes": [str]}}`.
* Datasets are found among the loaded ones by the SHA-256 of the table, else of the raw file or response. `dataset_match` is true
  only if every table is known to be the same. A save that records no table hash (hand-made or incomplete provenance) is never
  matched on the raw hash alone: `dataset_match` and `dataset_checked` are false and a note says that it could not be checked. None found: 409
  `DatasetMissing`.
* `dataset_id` uses another loaded dataset instead (only for a save made from exactly one); with other data `dataset_match` is false.
* `identical`: no difference among the compared values. It says nothing about the data: read it together with `dataset_match`.
  Numbers are compared at relative tolerance 1e-9. Time stamps, ids, provenance and the code version are ignored at the top
  level of the answer and of each bundle section only; a column or other name of yours spelled like one of them is compared. Raw price series, which saves
  never keep, and counts of the session (table blocks with `"session": true`) are listed in `not_compared`. At most 50 differences are returned; `n_differences` is the full count. A key missing
  on one side is shown as `"(absent)"`; long texts are cut and lists or objects are described.
* Saves of chart drawings, or of an analysis this version does not have: 422 `InvalidInput`.

### `POST /api/uploads`: `delimiter` and `decimal` (CSV only)
* `delimiter`: `comma` | `semicolon` | `tab` | `pipe`; `decimal`: `point` | `comma`. Omitted (or empty): `,` and `.`. The choice is
  recorded in `provenance.transformations`. With any other file type they are refused.
* `decimal=comma` reads `1.234,56` as 1234.56 if the points group thousands correctly; `1.5`, `0.123`, `1.23,4` or `1,234.56` in such a
  column refuse the file. A column with points and no comma (`1.234`) is read as 1234 with a warning.
* `decimal=comma` in a comma-separated file needs the decimal commas inside quotes and the same number of fields in every row.
* `decimal=comma` also reads `inf`, `-inf` and `infinity` as numbers; they do not change how the other values are read.
* `decimal=point` given explicitly also reads a column of correctly grouped `1,234` / `2,345` as 1234 and 2345, and says so.
  Without the option such a column stays text with a warning (a comma could be either sign).
* Refused, with a message that names the option to set: a file that splits into columns only with another delimiter (or into
  more of them); a file whose header and first row another delimiter splits into the same two or more columns while the fields
  read with the current one still hold that character outside quotes (`Datum;Kurs, EUR` read at commas); and, with a
  `delimiter` other than `comma` but no `decimal`, numbers that can be read two ways (`1,5`, `1.234`). A comma does not count
  against a chosen `semicolon`, `tab` or `pipe` that splits header and first row evenly, nor with `decimal=comma`. Fields in
  quotes never count.

### `GET /api/analyses`, `GET /api/simlab/simulators`
Each analysis has `category` (at most eight names) and `shape`: `series` (one numeric column), `panel` (two or more), `ohlc` (columns
open, high, low, close) or `chain` (an option chain). Every parameter of analyses and simulators has a readable `label`.
