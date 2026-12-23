# Contributing to AXIOM

Thank you for your interest in contributing to **Axiom-Quant**.

## Principles

Every contribution must preserve AXIOM's four core engineering rules:

1. **No fabricated data.** Simulator outputs are flagged `synthetic=True`; real public datasets are hash-pinned in `data/MANIFEST.json`.
2. **No hand-typed results.** Figures, tables, and papers are generated directly from recorded JSON runs in `benchmarks/results/`.
3. **Validate against a known answer.** Closed forms, exact identities, convergence orders, or cross-implementation checks accompany every new model.
4. **Report failures honestly.** Negative results, degeneracies, and limitations belong in the benchmark record and `LIMITATIONS.md`.

## Development Setup

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
cd Axiom-Quant
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,verify,app,quantum]"
```

Optional extras in `pyproject.toml`:
- `econ`: `statsmodels`, `arch`, `scikit-learn` (cross-checks)
- `bayes`: `jax` (autodiff HMC/NUTS, DSGE, Fisher geometry)
- `decide`: `torch`, `transformers` (RHEN & Arlo decision engines)
- `forecast`: `torch`, `timesfm`, `huggingface_hub`
- `verify`: `hypothesis`, `z3-solver` (risk gate & matching-engine proofs)
- `app`: `fastapi`, `uvicorn`, `pandas`, `pyarrow`, `openpyxl`, `httpx`
- `dev`: `pytest`, `ruff`, `playwright`, cross-check libraries
- `quantum`: `sympy`
- `geometry`: `POT`, `ripser`, `gudhi`
- `crosscheck`: `iisignature`

## Verification

```bash
make lint        # ruff check .
make test-fast   # non-browser, non-slow pytest suite
make engine      # Rust limit-order-book tests (cargo test)
make papers      # build number-bound papers (--no-compile)
make docs        # build static docs site into docs/site/
```

Run the full CI check locally with `make ci`.

Browser and slow tests, configuration and troubleshooting: [docs/OPERATIONS.md](docs/OPERATIONS.md). Layering of the app:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Pull Requests

- Keep changes focused, typed, and clean under `ruff`.
- Add unit tests validating new numerical/econometric routines against known answers and edge cases.
- Update `README.md` and `LIMITATIONS.md` whenever capabilities, assumptions, or known caveats change.
- Never commit API keys, secrets, raw downloaded datasets (`data/raw/`), or generated `docs/site/` output.
