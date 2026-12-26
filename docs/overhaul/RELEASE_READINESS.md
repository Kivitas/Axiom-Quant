# Release readiness (2026-12-24)

**Verdict:** ready for owner review and for continued use as a local single-user research tool. **Not ready** to be published as
a release with its recorded research numbers, or to be offered to other users over a network.

| # | Check | Result |
|---|---|---|
| 1 | A new developer can run it | Yes on Linux, macOS 15 and Windows Server 2025 (CI runs the commands of `docs/INSTALL.md`) |
| 2 | Builds | Yes: wheel smoke test, Rust engine |
| 3 | Core features work | Upload, chart, analyses, simulators, strategy tester, save and report are tested; live providers are **not** |
| 4 | Critical calculations validated | Mostly; exceptions in `FINAL_QUANT_VALIDATION_REPORT.md` |
| 5 | Broken links or controls | Local links in the main docs resolve; known partial UX items remain |
| 6 | API contracts consistent | One error shape; `docs/APP_API.md` has dated addenda and is not generated from the server |
| 7 | Errors handled | Fuzzed request shapes return 4xx, not 500, in the tests |
| 8 | Secrets protected | Keys in memory only, logs redacted by pattern, no secrets found in the diff; no authentication |
| 9 | Dependencies justified | Yes; no lock file; one documented advisory exception |
| 10 | Mobile | Checked at 390 px in Chromium emulation, not on a device |
| 11 | Documentation accurate | Updated and commands run; `make data` / `make reproduce` documented as failing from a clean clone |
| 12 | Known critical bugs | None reported |
| 13 | Tests reproducible | Yes locally and in CI; one early flake unexplained |
| 14 | Performance improvements measured | Yes, one machine |
| 15 | Deployment configuration | Local only; there is no multi-user or public deployment |

## Before a release

1. Decide on the recorded real-data results that could not be regenerated (`../BENCHMARK_REGENERATION.md`): keep them marked as older,
   or pin the current input files and replace them.
2. Review the branch diff, especially the changed numerical results (`../../CHANGELOG.md`).
3. Verify the providers you intend to advertise with real keys.
