# Contributing to AXIOM (module contract)

Python env: `/home/user/axiom/.venv/bin/python` (numpy, scipy, matplotlib, pytest, scikit-learn, ruff installed; do not pip install anything else unless essential, and say so).
Run from `/home/user/axiom`. Use `PYTHONPATH=.` when running scripts.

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
