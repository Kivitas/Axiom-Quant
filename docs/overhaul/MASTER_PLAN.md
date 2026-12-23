# AXIOM overhaul: master plan

Synthesised from the audits in this directory, starting from commit `1ea729a`.
Finding IDs refer to those reports, which hold the evidence.

## What the product is

A local research workbench: load your own or provider data, analyse it, challenge the result, record it, reproduce it.
It is not a market terminal, a broker or a technique showcase. The library stays usable without the app.

## Rules for every task

- Verify the finding before fixing it; write a failing test first.
- Never substitute a fallback or synthetic value silently: raise, or return an explicit flag.
- Baseline to hold: 2320 passed, 14 skipped, 0 failed (non-slow, non-browser); browser 50 passed; Rust 23 + 8 loom.
- One owner per file at a time. Workstreams do not commit; the orchestrator reviews, integrates and commits.

## Workstreams

| WS | Owner | Scope (files) | Findings |
|---|---|---|---|
| Q | Quant engineer | math packages, `app/{analyses_*,simlab*,strategy}.py` | QNT-01..23 |
| F | Frontend engineer | `app/static/**` | UX-01..33 |
| B | Backend and security engineer | `app/{server,uploads,saves,state,bundle,extras,replay,analyses}.py`, `data/`, `core/`, packaging, CI | BE-01..20, SEC-01..14, ARCH-01..04/07/11, QA-01..08 |
| P | Performance engineer (after Q and B) | hot paths named by the audit | PERF-* |
| A | Architect (after Q, B, P) | app kernel and router split, de-duplication | ARCH-05/06/08/09 |

## Tasks

### P0: correctness, security, operations

| Task | Problem | Solution | Tests / done when | Risk | WS |
|---|---|---|---|---|---|
| Analyses runnable from UI defaults | 36 of 57 fail on default form state (UX-01) | role-aware column preselection | browser matrix: every analysis runs or asks for a named choice | guessing a wrong column; require choice when ambiguous | F |
| No silent wrong column | paper trading ran on `open` (UX-02) | prefer close/adj close, show column used | browser test | low | F |
| Installed package serves the UI | wheel has no `static/` (ARCH-01) | package data | build a wheel, inspect contents | low | B |

### P1: core correctness and architecture

| Task | Problem | Solution | Done when | WS |
|---|---|---|---|---|
| Fix numerical defects | QNT-01..07 (Kelly, drawdown probability, pairs sizing, bond schedule, Merton truncation, Nelson-Siegel, American at sigma=0) | root-cause fixes | independent reference test each | Q |
| Block cross-origin and rebinding access | no Host/Origin check (SEC-01/02, BE-01) | middleware, security headers | hostile-origin tests; UI has no CSP violations | B |
| Bound resource use | no body, row, decompression or compute limits (SEC-04, BE-03/04) | enforced limits with clear 4xx | limit tests; never truncate silently | B |
| Volume is not an asset | panel analyses take every numeric column (BE-02) | exclude volume-like columns by default | test | B, F |
| Honest provenance | `code_version` hashes one file (ARCH-04) | hash all math sources | changing a math file changes it | B |
| Installed-mode data pins and extras | ARCH-02/03 | resolve manifest from package; declare deps | tests | B |
| Dependency floors | old FastAPI accepts cross-site JSON (SEC-03) | raise floor | pyproject updated | B |
| CI runs what ships | browser, slow, loom tests never run (QA-01/05/06); flaky test (QA-04) | CI jobs, root-cause the flake | workflow updated; cause documented | B |
| Usable core journey | UX-03..17 | see report | browser tests | F |

### P2: depth, performance, maintainability

- QNT-08..16, remaining UX P2, BE-05..17 P2, SEC-05..11.
- Performance: only items with a measured baseline in `PERFORMANCE_AUDIT.md`, re-measured with the same script.
- Architecture: move shared helpers out of `analyses.py`, split `create_app` into routers, delete duplicated
  numerics only behind agreement tests. No new framework.

### P3: deferred unless cheap

Sandbox or removal of off-mission modules (needs an owner decision, see `DECISIONS.md`), session trial log, new analyses.

## Sequence

1. Q, F, B in parallel (disjoint files).
2. Integrate, full suite, browser suite, commit per workstream.
3. P, then A, sequentially.
4. Five fresh critics, remediation, second review.
5. Documentation and final reports.
