# Overhaul progress

Branch: `claude/determined-edison-68qm7c`, starting from `1ea729a`. Working tree was clean at start.

| Phase | Name | Status |
|---|---|---|
| 0 | Repository discovery | in progress |
| 1 | Master architecture and execution plan | pending |
| 2 | Architectural overhaul | pending |
| 3 | Quantitative engineering overhaul | pending |
| 4 | Data and computational infrastructure | pending |
| 5 | Frontend and UX overhaul | pending |
| 6 | Backend and security | pending |
| 7 | Performance optimization | pending |
| 8 | Comprehensive testing | pending |
| 9 | Independent critique | pending |
| 10 | Critique remediation | pending |
| 11 | Second independent review | pending |
| 12 | Documentation | pending |
| 13 | Production readiness | pending |

## Log

### Phase 0
- Environment: Python 3.13, `.venv` with extras `dev,verify,app,quantum`; submodule `third_party/rhen` initialised.
- `ruff check .` passes on the untouched tree.
- Eight specialist audits dispatched; reports are written into this directory.
- Baseline on the untouched tree: 2320 passed, 14 skipped, 0 failed in 217 s
  (`pytest -n 4 -m "not slow"`, the five browser test files excluded, `OMP_NUM_THREADS=1`; xdist installed in `.venv` only).
### Phases 2-6 (first implementation wave)
- Quant: QNT-01..22 fixed with regression tests; QNT-23 fixed at integration.
- Backend, security, packaging, CI: see the Resolution sections of the backend and security audits.
- Frontend: see the Resolution section of the frontend audit (some P2 items partial).
- Integration fixes: risk-parity line search unstable to 1-ulp input changes; study weight cache keyed on last 5 rows only;
  Heston lab showed Monte Carlo prices as the analytic curve when q != 0.
- Integrated run: 2596 passed, 14 skipped, 1 failed (`test_chart_theme_aware`, browser). Did not reproduce in 5 loaded
  repeats; the test now waits for the first redraw. Cause unconfirmed.
- CI itself has not run; slow tests were last run by the backend workstream (14 passed, 8 skipped).
