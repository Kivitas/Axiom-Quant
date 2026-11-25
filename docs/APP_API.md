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
