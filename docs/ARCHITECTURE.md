# AXIOM Quant architecture

One Python distribution. Library packages do the mathematics; `axiom.app` is a local web workbench over them: one server
process, plus worker processes for heavy computations when started with `python -m axiom.app`.
The data rules it enforces are in [APP_DATA_POLICY.md](APP_DATA_POLICY.md), the HTTP contract in [APP_API.md](APP_API.md).

## Layers

| Layer | Contents | May import |
|---|---|---|
| `axiom/core` | paths, code hash, provenance, registry, rng, `stats`, `special` | `core` only |
| `axiom/<domain>` | pricing, risk, econometrics, ... | `core`, other domains; never `app` |
| `axiom/data` | pinned research data and keyed providers | `core` |
| `axiom/app` | the server, analyses, simulators, static front end | all of the above |

## Inside `axiom/app`

| Module | Role |
|---|---|
| `server.py` | `create_app()`: state, security middleware, error handlers, routers, static files |
| `routes/*.py` | one `router(state) -> APIRouter` per resource; `common.py` has request checks and the JSON reply |
| `errors.py` | exception type -> HTTP status and `{"error": {type, message}}` |
| `kernel.py` | parameter specs, dataset resolution, result blocks, `Analysis`, `Simulator`, `guarded`, pack discovery |
| `analyses.py`, `analyses_*.py` | analyses (`analyses.py` holds the built-ins, `run_analysis` and the `ANALYSES` registry) |
| `simlab.py`, `simlab_*.py` | simulators, the same way (`SIMULATORS`) |
| `state.py`, `uploads.py`, `saves.py`, `extras.py`, `replay.py` | in-memory datasets and keys; user files |
| `security.py`, `limits.py` | request filtering and redaction; size, concurrency and time limits |
| `jobs.py` | named, cancellable runs; the pool of `spawn` worker processes (one private pipe each; cancel and timeout kill the worker) |
| `rerun.py` | repeat a saved request and compare the two answers |
| `catalog.py` | category, data shape and parameter labels the front end shows for each analysis |
| `strategy.py` | strategy tester; the session trial log lives in the server process, not in a worker |

`create_app(isolate=False)`, the default for library users and tests, computes in threads, which cannot be killed.

Import rule: packs import `kernel`, never `analyses.py` or `simlab.py` (those import the packs). `tests/test_overhaul_arch.py`
checks this, that the app's import graph has no cycle, and that `core` stays a leaf.

`CODE_VERSION` in every provenance record hashes all `axiom/**/*.py`, so a moved or changed file changes it.

## Add an analysis

Create `axiom/app/analyses_<topic>.py` (or append to an existing pack). Registration is automatic; also add an entry to
`catalog.CATALOG` (a test requires it) and labels for new parameter names.

```python
from axiom.app.kernel import INPUT_KIND, Analysis, P, Resolved, kv_block, need_rows, prep_series


def a_mean(res: Resolved, p):
    data = prep_series(res, p["input_kind"])  # drops missing values and says so
    need_rows(len(data.values), 30, "mean")
    return {"tables": [kv_block("Mean", {"mean": data.values.mean() * p["scale"]})], "series": [], "text": data.notes}


ANALYSES_EXT = [Analysis("my_mean", "Mean return", "What it computes, in one sentence.", "series", 30,
                         [INPUT_KIND, P("scale", "float", 1.0, 0.0, 1e6)], a_mean)]
```

* `kind` is `"series"` (one column) or `"panel"` (two or more; use `prep_panel`).
* Compute only from `res` and the typed parameters. No default data, no filling of missing values, randomness only from a
  `SEED` parameter.
* Import heavy library modules inside the function.
* If the run time grows quickly with input size, add a budget in `limits.py`.
* Add a test against a known truth, and add the id to `tests/test_overhaul_arch.py`.

## Add a simulator

The same, in `axiom/app/simlab_<topic>.py`, exposing `SIMULATORS_EXT: list[kernel.Simulator]`. The function is
`fn(params, seed, res) -> {"tables", "series", "text"}`; `res` is `None` unless `needs_dataset` or `accepts_dataset` is set.
`run_simulation` adds the watermark, banner and provenance. A simulator never writes to the dataset store.

## Add a route

Add it to the matching module in `routes/`, or create a module with `router(state)` and include it in `server.create_app`.
Take JSON bodies with `BODY`, reply with `json_reply`, raise `ApiError` or a typed error handled in `errors.py`.
Then update the route table in `tests/test_overhaul_arch.py` and `APP_API.md`.

## Two implementations kept on purpose

* **Black-Scholes:** `app/analyses_vol.py` and `pricing/bs.py` agree inside the domain but not at `T = 0`, `sigma = 0` or
  non-finite input (the app returns NaN; the library returns intrinsic value or raises).
* **Drawdown episodes:** `app/analyses_structure.py`, `geometry/fisher.py`, `decide/pipeline.py` and `rmt/real.py` take
  different inputs (wealth, percent returns, a return series, log wealth) and apply different episode rules.
