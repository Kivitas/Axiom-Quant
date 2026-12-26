# Final test report (2026-12-24)

## Local (4-core Linux VM, Python 3.13, `OMP_NUM_THREADS=1`)

| Check | Result |
|---|---|
| Baseline before changes, `pytest -n 4 -m "not slow"` without browser files | 2320 passed, 14 skipped |
| Same selection plus the browser files at the end | 2753 passed, 15 skipped |
| Line coverage (measured 13 tests earlier) (`--cov=axiom`) | 69% overall (35 318 statements); 95% for `axiom/app` |
| `ruff check .` | clean |
| Fresh clone: `make install-all lint test-fast engine papers docs`, app start and `/api/health` | all succeed |
| Fresh clone: `make data` | **fails**: a pinned FRED series (`VIXCLS`) was revised upstream |
| Fresh clone: `make reproduce` | **fails**: needs `timesfm` (forecast extra), and the data above |

## CI on `ddde928` (all ten jobs passed)

| Job | Result |
|---|---|
| Python 3.10 / 3.11 / 3.12 / 3.13 | 2671 to 2672 passed, 32 to 33 skipped |
| Browser (Chromium) | 51 passed |
| Slow tests and Loom | 14 passed, 8 skipped; Loom 8 passed |
| ML-dependent tests | 227 passed, 1 skipped |
| Rust engine, wheel smoke test | passed |
| Dependency audit | no known vulnerabilities, 1 documented exception |

Later commits are covered by the CI run on the branch head; check it before relying on this table.

## Not covered

Live provider calls, TimesFM weights, Firefox and Safari, screen readers, touch gestures, sustained load, macOS 12 to 14 and
desktop Windows (CI covers macOS 15 and Windows Server 2025 since 2026-12-26). A browser test (`test_chart_theme_aware`) failed once early on and was not reproduced; it was hardened
without a confirmed cause. Coverage measures execution, not correctness. Some statistical tests use thresholds set from observed
output (QA-15).
