# Contributing to AXIOM (module contract)

Historical instructions for adding research modules in parallel. General contribution rules: [../CONTRIBUTING.md](../CONTRIBUTING.md).

Python env: `.venv/bin/python` (numpy, scipy, matplotlib, pytest, scikit-learn, ruff installed; do not pip install anything else unless essential, and say so).
Run from the repository root. Use `PYTHONPATH=.` when running scripts.

## Integrity rules (non-negotiable)
1. **No fabricated data.** Everything here is simulated: every `record_run` uses `Provenance(synthetic=True, ...)`.
   Never present simulator output as evidence about real markets. Economic interpretations are *model analogies*; say so.
2. **No hand-typed results.** Every number in a report or figure comes from a recorded JSON run (`axiom.core.registry.record_run` / `load_run`).
3. **Validate against a known answer first** (closed form, exact enumeration, analytic spectrum, convergence order, independent implementation), then benchmark.
4. **Report failures.** If something does not converge, does not match, or does not win, record and state it. Do not tune tolerances to make a test pass; if a tolerance must be loosened, justify it from measured convergence/statistics in a comment.
5. **Facts about the outside world** (literature values, "known" constants) that you cannot verify by computation must be marked `UNVERIFIED` in comments/report. Exact math results you can verify numerically should be verified numerically.
6. Statistical tests must be seeded and use principled tolerances (standard errors, not magic numbers).

## File ownership (workers run in parallel: touch ONLY your own files)
You create new files only. Do NOT edit or reformat any existing file (`benchmarks/run_all.py`, `scripts/build_report.py`, `axiom/viz/plots.py`, README, LIMITATIONS, pyproject, other modules). Do NOT run `git add/commit`. The orchestrator integrates and commits.

Your deliverables, with `<name>` = your module name:
- `axiom/<pkg>/<name>.py` — the implementation (type hints, docstrings stating the math, assumptions and limits).
- `tests/test_<name>.py` — pytest tests (known-answer, convergence order, conservation/invariants, input validation). Mark long ones `@pytest.mark.slow`. Whole file should run in under ~60 s.
- `benchmarks/phase2_<name>.py` — defines `def run(quick: bool) -> list[dict]` that runs the experiments, stores each result with `record_run(name, config, metrics, Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=..., note=...))` and returns the list of records. `quick=True` uses smaller sizes (CI smoke run, a few seconds). Full run should take well under 3 minutes.
- `axiom/viz/plots_<name>.py` — figure functions that take a loaded record and a path; reuse `from axiom.viz.plots import _style, _save, PALETTE` (footer with provenance is added by `_save`).
- `scripts/report_<name>.py` — `def build(fig_dir: pathlib.Path) -> list[str]` that loads your records with `load_run`, writes figures into `fig_dir`, and returns markdown lines (a section starting with `## `) in the style of `scripts/build_report.py`: tables built from record values, figures linked as `figures/<file>.png`, an explicit "where it does not work / limits" paragraph.
Look at the existing `benchmarks/run_all.py`, `scripts/build_report.py`, `axiom/viz/plots.py` and `tests/` for the house style.

## Definition of done
- `.venv/bin/python -m pytest tests/test_<name>.py` passes; `.venv/bin/python -m ruff check <your files>` is clean (line length 120).
- `PYTHONPATH=. .venv/bin/python -c "import benchmarks.phase2_<name> as b; b.run(True)"` works, then the full run (`run(False)`), then `scripts/report_<name>.build(Path('docs/figures'))` works and you have LOOKED at each generated figure (open the PNG) and fixed anything misleading (clipped data, mislabeled axes, unreadable legends).
- Final reply to the orchestrator (under 400 words): what you implemented; test status; the key measured results; every failure/limitation/surprise found; anything UNVERIFIED; the exact list of files you created. Do not claim anything you did not measure.

## Real data (added in Phase 3)
Use ONLY `axiom.data` (`fred.series`, `fred.vintage` for real-time ALFRED vintages, `french.daily_factors`, `store.fetch` for any other
public file). Never read data from anywhere else and never type data in by hand.
- Every real dataset is pinned by SHA-256 in `data/MANIFEST.json` (committed); raw files are in `data/raw/` (gitignored). Loading verifies the hash.
  If a pinned dataset changed upstream, `DataIntegrityError` is raised: do not work around it; report it.
- A record that uses real data must use `axiom.data.store.provenance_for([...dataset ids...])` (synthetic=False). A record that uses
  simulator output uses `Provenance(synthetic=True, ...)`. Never mix them in one record: split into two records.
- Unit tests must NOT need the network: validate algorithms on simulated data with known truth. Real-data experiments live in the
  benchmark file (they need the network or the warm cache) and must say plainly what the data is, the sample window, and the leakage risk.
- Missing observations stay NaN (never filled silently). Dates, vintages and sample windows are recorded in the record's config.
- The data may extend to late 2026 (the pinned vintage). A model pretrained on older data (e.g., TimesFM) must be evaluated on windows after
  its documented data cutoffs, and the leakage risk stated.
- Rust is available (`cargo`, crates download works); heavy extras (torch, timesfm, z3-solver, ripser, POT, pennylane, qiskit, gudhi, jax)
  can be pip-installed from PyPI into `.venv` when your module needs them — say so in your report and add them to a new optional extra by
  telling the orchestrator (do NOT edit pyproject.toml yourself).
- Shared-CPU etiquette: 4 cores are shared by several workers; keep full benchmarks to ~3-4 minutes and avoid thread oversubscription
  (set `OMP_NUM_THREADS=1` for numpy-heavy loops where it helps).

## App data policy (owner requirement, 2026-11-24): READ docs/APP_DATA_POLICY.md
The app (dashboard, API, any user-facing surface) may display ONLY data that came from a provider API with the user's own key or from
a file the user uploaded. No demo data, placeholders, bundled samples or simulated series. Empty state by default; failures raise and
are shown, never replaced by stand-ins. Research benchmarks may keep using pinned public datasets, but they are not app content.

## Phase 7 addendum (quantum / games / gauge)
- File naming: benchmarks/phase7_<name>.py. Packages already exist: axiom/quantum, axiom/games, axiom/gauge (add your module; do not edit __init__.py).
- Quantum code is CLASSICALLY SIMULATED (numpy statevectors/tensors; pennylane/qiskit only as optional cross-checks, pip-installable, tell the orchestrator).
  Never claim quantum advantage from wall-clock. Report oracle/query complexity or resource counts, and ALWAYS include the strongest classical baseline
  and state plainly when the quantum/physics framing adds nothing. Verify every algorithm against an exact/analytic answer first.
- Physics-analogy models on markets (gauge, Feynman, Ising-like): fit/test only on real FRED data via axiom.data (hash-pinned) or on simulators with known truth;
  null results are valid results and must be recorded.
