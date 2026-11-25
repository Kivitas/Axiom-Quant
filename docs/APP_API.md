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
