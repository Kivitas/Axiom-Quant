# Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Math fixes change numbers already recorded in `docs/RESULTS.md` and papers | medium | high | reduced 2026-12-26: regenerated where input files could be recovered, the rest marked as older (`../BENCHMARK_REGENERATION.md`) |
| R2 | Host/Origin checks break the TradingView webhook through a tunnel | medium | medium | configurable allowed hosts; webhook test |
| R3 | Strict CSP breaks the UI | medium | medium | browser check for violations |
| R4 | New limits reject legitimate large datasets | medium | medium | explicit errors, documented limits |
| R5 | closed: torch, jax and ripser tests now run in CI's `ml` job (227 passed, 1 skipped on `ddde928`) | - | - | - |
| R6 | No live provider calls can be verified without keys | certain | medium | state as unverified; during the audit some requests with dummy keys reached FRED |
| R7 | Concurrent agents edit one tree | low | medium | disjoint ownership; full suite after integration |
| R8 | Ephemeral container loses uncommitted work | low | high | commit and push at each stable point |
