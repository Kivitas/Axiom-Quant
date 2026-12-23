# Decisions

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 2026-12-23 | Product framing: local research workbench | strongest existing capabilities are provenance, overfitting checks and risk tools |
| D2 | 2026-12-23 | No off-mission module or simulator is deleted | deletion is a product choice for the owner |
| D3 | 2026-12-23 | Keep the dependency-free frontend; no framework migration | it works, is small and needs no build step |
| D4 | 2026-12-23 | Fix defects before refactoring; refactor only behind tests | 2320 passing tests are the safety net |
| D5 | 2026-12-23 | Parallel work in one tree with disjoint file ownership; only the orchestrator commits | avoids merge conflicts and unreviewed commits |
| D6 | 2026-12-23 | No deployment, publishing or pull request; push to `claude/determined-edison-68qm7c` only | authorisation limits |

## Open owner questions (not blocking)

1. Who is the primary user?
2. May uploaded datasets persist on disk?
3. Is the library its own product, or only the app's engine?
