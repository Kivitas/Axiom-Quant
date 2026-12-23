# AXIOM Quant: product strategy audit

Date: 2026-12-23. Scope: README, LIMITATIONS, docs/PLAN, APP_API, APP_DATA_POLICY, the dashboard code, a skim of `axiom/`, and a sample of screenshots.

**What was checked and what was not.** I listed the analysis and simulator registries from a running in-process server and ran all three tearsheet presets on a seeded random-number upload (all sections returned `ok`). I did not run the test suite, open the UI in a browser, or call any data provider. UI observations come from committed screenshots and the current JavaScript. Some screenshots are older than the code (for example, their navigation has no Compare or Layout). There is no user research in the repository; every statement about users below is an **assumption**.

## 1. What the product should become

**A local, single-user research workbench that takes a series you own to a defensible, reproducible, honestly caveated research note.**

The journey to make excellent: **load → inspect → analyse → challenge → record → reproduce.**

Assumed primary user: a technically literate researcher, student or independent quant who brings their own data and wants to know whether an apparent effect survives scrutiny. This needs confirming by the owner.

It should not try to be a market-data terminal (no live feeds, and no provider has been called live), an execution system (all execution work is simulated), or a showcase of every technique in the library.

The library (research platform) and the app (workbench) are two products in one repository. Keep both, but say so, and do not treat "not in the app" as a defect by default.

## 2. Strongest existing capabilities

| Strength | Evidence | Why it matters |
|---|---|---|
| Provenance and no fabricated data | Empty state by default; hashes, transformations, params and code version on every result (APP_DATA_POLICY; screenshot `app_current_desktop_dark_04`) | The clearest differentiator. Protect it in every change. |
| Honest negative results | Nothing beats 1/N, buy-and-hold or trailing volatility (README table; LIMITATIONS 20, 21, 29, 32) | Credibility. The app should bring this discipline to the user's own data. |
| Overfitting defences | Deflated Sharpe, PBO, purged/CPCV; app `rb_bootstrap`, `rb_walkforward`; strategy tester discloses configurations tried | The most valuable and least commodity part of the app. |
| Volatility and tail risk | EWMA/GARCH, HAR-RV, DCC, VaR/ES back-tests, EVT, coherent risk; all in the app | Coherent cluster; the research also found volatility to be the one informative decision task (LIMITATIONS 27). |
| Tearsheet bundle | 14 sections ran `ok` in `full_stock`, 5 in `quick`, 8 in `risk_focus` | Best entry point; currently buried as a button on Analyses. |
| Chart and replay | Indicators, drawings, compare, resample, multi-chart, server-side replay that hides future bars | Already broad enough. Polish, do not extend. |
| Data safety | Keys in memory only; typed errors with no fallback; strict upload parsing; webhook isolation | A sound base. |

## 3. Confusing, incoherent or surplus

### 3.1 Analyses
- **57 analyses in one `<select>`.** Category rules are hard-coded ID lists in `static/js/analyses.js` (`CAT_RULES`), not registry metadata. "Pairs" and "Econometrics" overlap, and five option-chain analyses (which need a special data shape) sit beside single-price-series tools. Under "All" nothing says which analyses fit the selected dataset.
- **Overlapping entries:** `portfolio`, `pf_hrp`, `pf_frontier`, `cdar_portfolio`; `cointegration` and `johansen_vecm`; `rolling_beta`, `kalman_hedge`, `pairs_spread` and the `pairs_tester` simulator; `rb_kelly`, `coherent_risk_cdar` (fractional Kelly) and `kelly_sim`.
- **Several ways to backtest:** `paper_backtest` (Analyses), `paper_trading`, `strategy_tester`, `pairs_tester` and replay (Lab/Chart). `paper_backtest` renders under Analyses without the Lab watermark or acknowledgement, although the same activity is treated as simulation elsewhere. This is inconsistent with data policy §6 as a user would read it.
- **Raw parameter names** as labels (`lam`, `input_kind`, `periods_per_year`). The committed strategy-tester screenshot shows every rule's parameters at once, but current `strategy.js` hides those not used by the selected rule (when the server tags them), so that screenshot is out of date.

### 3.2 Modules unrelated to the workbench mission
| In app | Recommendation |
|---|---|
| `ising` | Move out of the app. It is a model analogy, not calibrated to data (LIMITATIONS 11). |
| `amplitude_estimation` | Move out. Classically simulated, no advantage claimed (37). |
| `kyle`, `glosten_milgrom`, `order_book`, `almgren_chriss`, `hawkes` | Teaching material. Keep behind a "Model sandbox" group or remove from the default list. |

In the library, `quantum/` (tensor networks, DMRG, Lindblad/TEBD), `statphys/` (spin glasses, Jarzynski), `gauge/`, `games/` (quantum games, Arrow-Debreu, Gale-Shapley, VCG), `tda/`, `signatures/` and much of `macro/growth_and_open.py` dilute the positioning. **Do not delete them** (tests, papers and recorded results depend on parts of the tree; I did not map every dependency). Label them "research annex" in the README and stop adding to them.

### 3.3 Unreachable library capabilities
Not imported by the app: `risk/gate` (the formally verified risk gate), `decide/`, `formal/`, `engine/` (Rust), `geometry/`, `tda/`, `signatures/`, `bayes/`, `macro/dsge`, VAR/BVAR/SVAR, local projections, `econometrics/causal` and `diagnostics_panel`, `rmt/spectral`, `pricing/fourier_and_surfaces`, `stochastic/jumps_and_svj`, `pde/`, `mc/`, `execution/hjb` and `mfg`.

Most should stay unreachable. Candidates worth exposing, only after P0 and P1:
1. **VAR with impulse responses and local projections** for macro panels; fits FRED data.
2. **Unit-root tests** (ADF/KPSS/PP) as a pre-check before regression and cointegration.
3. **Nonlinear shrinkage covariance** as an option inside existing portfolio analyses, not a new menu item.

Do not expose causal inference (needs panel/treatment design the UI cannot elicit safely), DSGE, TimesFM-dependent decision engines, or TDA/signatures (the project's own results show no added value over volatility).

### 3.4 Duplicate implementations
The app has its own Black-Scholes price/Greeks/implied vol and SVI fit (`app/analyses_vol.py`) beside `pricing/bs.py` and `pricing/fourier_and_surfaces.py`, its own Engle-Granger and Kalman hedge (`app/analyses_pairs.py`) beside `econometrics/`, and its own local-vol grid beside `dupire_local_vol_fn`. Some may differ on purpose (American quotes, simulated critical values). The risk is two answers to one question. Compare them with agreement tests, then keep one.

### 3.5 Documentation drift
- README Layout says 49 analyses, 17 simulators, 9 provider adapters; the registry and table say 57, 21 and 10.
- LIMITATIONS 3 says Halton is not implemented, but `mc/variance_reduction.py` has `halton_scrambled`. LIMITATIONS 6 ("no Dupire calibration", about the PDE module) should be reworded given the Dupire local-vol code elsewhere.
- README labels sections "v0.2.0" while adding "v0.2.1" rows; package version is 0.2.0.
- APP_API says "nothing numeric" and "JSON only" but has grown by dated addenda; consolidate it, ideally generated from the server.

## 4. Meaningful gaps (in order of user impact)
1. **Work does not survive a restart.** Datasets are an in-memory dict (`app/state.py`), and saves strip raw rows by default. A user cannot resume a study.
2. **No "re-run".** `saved.js` has no rerun action, although saves hold the request and dataset hashes. This breaks the reproducibility promise at the last step.
3. **No live provider verification** (LIMITATIONS 41, 43). "10 providers" is unproven. Needs the owner's keys.
4. **No applicability guidance.** The UI shows a minimum-row notice but does not say which analyses suit the dataset (price vs returns vs panel vs option chain) before the user picks.
5. **Results lack a plain verdict.** Diagnostics exist but are not surfaced. In screenshot `..._04`, GARCH `alpha` is 0 and "at bounds", and the forecast chart is still drawn with no prominent warning.
6. **Multi-testing is tracked within one run only.** The strategy tester says earlier attempts are unknown to it.
7. **Data alignment for panels** (several single-asset datasets into one panel) appears limited to Compare; panel analyses take columns of one dataset. Verify before building.

### UI defects seen
- Data page puts ten provider cards (plus watchlist, batch fetch and TradingView cards in current code) **above** the datasets and upload. A first-time user with a CSV must scroll past all of them.
- Forecast chart y-axis labels are clipped to identical strings (`19143031`) when the range is very narrow (screenshot `..._04`; `chart.js` uses a fixed 58 px left margin (44 px compact)). Reconfirm on current code.
- `static/js/app.js` calls `setActiveDataset` without importing it, so the `typeof` guard makes the router's `?ds=` handling dead code. The single-analysis form also prefers the previously active dataset over the URL's `ds`.
- On 390 px the navigation overflows horizontally and the chart controls push the chart below the first screen.

## 5. Prioritised recommendations

### P0: trust and correctness
1. Fix the clipped axis labels, and show model-fit warnings (at bounds, not converged, too few rows) prominently above results.
2. Reconcile app and library numerics with agreement tests (BS, IV, SVI, Engle-Granger, Kalman).
3. Fix documentation drift; derive counts from the registries and test them.
4. Treat every backtest path consistently: one labelling rule, including `paper_backtest`.
5. Fix the `?ds=` deep link.

### P1: make the core journey excellent
6. Data page: datasets and upload first; unconfigured providers collapsed (configured ones already sort first).
7. Dataset overview after load (frequency, gaps, missing values, detected shape) with "what you can run" and a one-click tearsheet.
8. Put category, data shape and requirements in registry metadata; filter the picker by the active dataset. Replace ID lists in JS.
9. **Re-run from a save**: check the dataset hash, ask the user to reload if absent, and show what differs. Then consider opt-in local persistence of the user's own uploads (owner decision; keep provider data unpersisted unless terms are checked).
10. Human-readable parameter labels and help; regenerate the stale screenshots.
11. Merge the duplicate entries in §3.1 and remove `paper_backtest`/`paper_trading` in favour of the strategy tester, keeping old saves readable.

### P2: depth where it fits
12. Move off-mission simulators to a collapsed sandbox or remove them from the app.
13. Session-level trial log so Deflated Sharpe can use the number of configurations actually tried.
14. Verify providers live with the owner's keys; label unverified ones in the UI until then. Consider not adding any more providers.
15. Unit-root tests and shrinkage options inside existing flows.

### P3: only with evidence of demand
16. VAR/local projections for macro panels.
17. Read-only risk-gate check on a user-typed portfolio, with its proof limits stated (LIMITATIONS 34).
18. Publish the library as a documented package separate from the app.

**Do not do:** AI chat or generated commentary, live order routing, bundled demo data (breaks the data policy), more indicators or asset classes, or new exotic-physics or quantum modules.

## 6. Roadmap
Estimates are rough engineering effort, not measured, and assume one maintainer with coding agents.

| Stage | Content | Exit criterion | Rough size |
|---|---|---|---|
| 1. Trust | P0 1-5 | Agreement and doc-count tests pass; defects reproduced then closed | Days |
| 2. Core journey | P1 6-11 | A new user goes from CSV to saved, re-runnable tearsheet without reading docs | 2-4 weeks |
| 3. Focus | P2 12-14 | Smaller default menu; trial log; providers verified or labelled | 1-3 weeks |
| 4. Selective depth | P2 15, P3 | Only items a real user asked for | Open |

**Validate the assumptions first:** before stage 2, watch a few target users (3-5 is a suggestion) load their own file and reach a result. If they are mainly students learning the methods, the sandbox simulators deserve more weight than recommended here.

## 7. Open owner decisions
1. Who is the primary user?
2. May the user's uploads be persisted locally (opt-in)?
3. Stay local and single-user? (Plain HTTP on 127.0.0.1 assumes it; LIMITATIONS 43.)
4. Is the research library a product of its own or supporting evidence for the app?
