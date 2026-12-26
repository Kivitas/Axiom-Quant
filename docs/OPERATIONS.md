# Operating AXIOM: install, configure, test, deploy, troubleshoot

AXIOM is a research library (`axiom/`) plus a single-user local dashboard (`axiom/app`). The dashboard has **no login**.

## Install

Step-by-step instructions for Windows, macOS 12 or newer and Linux: **[INSTALL.md](INSTALL.md)**. The commands below are for macOS
and Linux; on Windows use `.venv\Scripts\python` for `.venv/bin/python`, and run the `Makefile` recipes directly.

Python 3.10 or newer. Rust (cargo) is needed only for the matching engine in `engine/`.

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
cd Axiom-Quant
make install-all        # .venv with the dev, verify, app and quantum extras
```

Dashboard only: `python3 -m venv .venv && .venv/bin/pip install -e '.[app]'`.

Optional extras (see `pyproject.toml`): `econ`, `bayes` (jax), `decide` (torch, transformers), `forecast` (TimesFM; its weights
are under a non-commercial licence), `geometry`, `crosscheck`. For a CPU-only machine install torch first from
`https://download.pytorch.org/whl/cpu`.

## Run

```bash
.venv/bin/python -m axiom.app --port 8765     # or: make app
```

Open `http://127.0.0.1:8765`. The server binds to `127.0.0.1` only. `--log-level debug` shows more detail.

Analyses, research bundles and simulations run in worker processes. One is kept warm; more start on demand, up to the three
compute slots. On the development machine a worker took about 180-210 MB and 1-3 s to start.

## Configuration

Settings are environment variables; `.env.example` lists them. AXIOM does not load `.env` files itself.

| Variable | Meaning | Default |
|---|---|---|
| `<PROVIDER>_API_KEY` (and `ALPACA_SECRET_KEY`) | your own market-data keys; the OS keyring (service `axiom`) also works if `keyring` is installed | none |
| `AXIOM_HOME` | saves, reports, drawings, watchlists | `~/.axiom` |
| `AXIOM_DATA_DIR` | pinned research datasets | `<checkout>/data`, else `$AXIOM_HOME/data` |
| `AXIOM_MODEL_CACHE` | downloaded model weights | `~/.cache/axiom_models` |
| `AXIOM_MAX_DATASETS`, `AXIOM_MAX_DATASET_MB` | datasets held in memory | 100, 1024 |
| `AXIOM_COMPUTE_TIMEOUT_S` | seconds one computation may take in a worker (waiting not counted) | 120 |
| `AXIOM_ALLOWED_HOSTS` / `--allowed-host` | extra `Host` names with full access | loopback only |
| `AXIOM_WEBHOOK_HOSTS` / `--webhook-host` | tunnel names that may only post TradingView alerts | none |
| `AXIOM_ALLOW_FORWARDED=1` | accept proxy-forwarded requests on a loopback `Host` | off |

## Data handling

* Uploaded datasets and provider fetches live **in memory** and are lost on restart. Saves and reports are files under
  `AXIOM_HOME`; they do not contain raw provider rows. "Run again" on a saved result needs the data loaded again; it compares the
  new result with the saved one and says when the dataset or the code differs.
* Upload dates: ISO (`YYYY-MM-DD`) is safest. Day/month order is never guessed: if a file can be read both ways the app asks.
  A newest-first file is sorted and the sort is listed among the transformations; a shuffled file is reordered only if you tick
  "Sort rows by date".
* CSV dialects: choose the column separator (comma, semicolon, tab, pipe) and the decimal mark (point or comma). Nothing is
  guessed: a file that needs another setting is refused with a message naming it (details in [APP_API.md](APP_API.md)).
* Limits: files up to 50 MiB, 2 000 000 rows, 1 000 columns, 10 000 000 cells. Analyses accept at most 100 000 rows, and the
  slower ones less (`axiom/app/limits.py`). Inputs over a limit are refused, never truncated. Three computations and two uploads
  run at once; further requests wait up to 30 s and then get "busy".
* Cancel stops a running computation by killing its worker; so does closing the connection. A run past
  `AXIOM_COMPUTE_TIMEOUT_S` is stopped the same way. Uploads and chart requests are not covered.

## Test

```bash
make lint
make check-docs                                  # documented counts, routes and links
make test-fast                                   # no network needed
.venv/bin/python -m playwright install chromium  # once
make test-browser
.venv/bin/python -m pytest -m slow
make engine                                      # needs cargo
```

Tests that need torch, jax, ripser or transformers skip when those are absent; CI's `ml` job runs them. `make ci` runs a local
subset of `.github/workflows/ci.yml`.

`make data` and `make reproduce` are not part of testing. `reproduce` needs the `forecast`, `bayes`, `decide` and `geometry`
extras and the exact pinned raw files (see the README on revised series).

## Deploy

There is no multi-user or public deployment. Do not expose the port: anyone who can reach it can read loaded data and use your
keys. To use it from another machine of your own, keep it on `127.0.0.1` and forward the port over SSH
(`ssh -L 8765:127.0.0.1:8765 you@host`). A private authenticating reverse proxy needs `--allowed-host NAME` and
`AXIOM_ALLOW_FORWARDED=1`; the proxy then carries all the access control. For TradingView alerts see [APP_API.md](APP_API.md) and
[SECURITY.md](../SECURITY.md).

To build a wheel: `pip wheel . --no-deps -w dist`, then `pip install 'dist/<name>.whl[app]'` and run `axiom-app`.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Installation problems | see [INSTALL.md](INSTALL.md#problems) |
| `externally-managed-environment` from pip | install into a virtual environment, as above |
| `No module named fastapi` | install the `app` extra into the interpreter you are running |
| `BadHost` in the browser | open `http://127.0.0.1:<port>`, or add the name with `--allowed-host` |
| `Forwarded` (403) | a proxy or tunnel added forwarding headers; see Deploy |
| Address already in use | pick another `--port` |
| Upload says a date column is ambiguous | choose Day first or Month first and retry |
| "dates are not in ascending order" | tick "Sort rows by date" (or sort the file) and upload it again |
| Upload says the file looks semicolon-separated | set the column separator, and the decimal mark if numbers look like `1.234,56` |
| `DataTooLarge` | resample to coarser bars or upload a shorter sample |
| `Busy` (503) | wait for running computations, or cancel them |
| `ComputeTimeout` (504) | use a shorter sample or smaller settings, or raise `AXIOM_COMPUTE_TIMEOUT_S` |
| `WorkerCrashed` (500) | the computation's process died, often out of memory: use a smaller input |
| `DatasetMissing` on "Run again" | load the same data the result was saved from |
| `DataIntegrityError` | a pinned public dataset changed upstream; report it, do not edit the hash to get past it |
| `tests/test_rhen_*` skip or fail to import | `git submodule update --init` and install the `decide` extra |
