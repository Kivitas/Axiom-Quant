# Overhaul progress

Branch: `claude/determined-edison-68qm7c`, starting from `1ea729a` (working tree clean at start). No pull request, merge or
deployment.

| Phase | Name | Status |
|---|---|---|
| 0 | Repository discovery | done |
| 1 | Master architecture and execution plan | done (`MASTER_PLAN.md`) |
| 2 | Architectural overhaul | done for the app layer; some architecture findings left (see `REMAINING_ISSUES.md`) |
| 3 | Quantitative engineering overhaul | done for audited findings; CM-11 unverified |
| 4 | Data and computational infrastructure | partly: limits and provenance done; no persistence, cancel or live-provider check |
| 5 | Frontend and UX overhaul | done for audited defects; several items partial |
| 6 | Backend and security | done except authentication (owner decision) |
| 7 | Performance optimization | done for measured hotspots |
| 8 | Comprehensive testing | done |
| 9 | Independent critique | done |
| 10 | Critique remediation | done for high findings; low and partial items listed |
| 11 | Second independent review | done, plus a targeted third check |
| 12 | Documentation | done |
| 13 | Production readiness | done: see `RELEASE_READINESS.md` |

## Log

| Phase | Commits | Changes | Checks at that point |
|---|---|---|---|
| 0-1 | `a79211b` | eight audits, repository map, master plan, risk register, decisions | baseline: ruff clean; 2320 passed, 14 skipped |
| 3, 5, 6, 8 | `9168b3c`, `0a7289b`, `a2611bd` | quantitative fixes, UI fixes, request security, limits, packaging, CI jobs, integration fixes | 2596 passed, 14 skipped, 1 unreproduced browser failure |
| 7 | `afc8d8f`, `dcbda6a` | vectorised hotspots, bounded bootstrap memory; test fix for Python < 3.12 | CI green |
| 2, 8 | `7814851`, `1e203b4` | ML test job; app kernel and route split | 2656 passed; CI green |
| 9-10 | `35a9437`, `85297b1` | math, server and UX critique fixes | 2709 passed, 15 skipped |
| 11 | `1c3ca26`, `b63bdfb` | second-review fixes, documented Pillow exception | 2724 then 2740 passed |
| 11 | (following `48fef4d`) | targeted third check: seven findings fixed (tests only, not re-reviewed) | 2753 passed, 15 skipped |
| 12 | `7bbf5ee`, `ddde928` and later | operations and methodology guides, env example, README, changelog, limitations | fresh-clone command run; CI green on `ddde928` |

Files changed per phase are in the commits above (`git show --stat <commit>`).

## Next, if work continues

See `REMAINING_ISSUES.md`, in order. Commands: `make lint`, `make test-fast`, `make test-browser`.
