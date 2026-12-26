# Changelog

All notable changes to **Axiom-Quant** are documented here.

## [Unreleased]

### Added
- [docs/INSTALL.md](docs/INSTALL.md): step-by-step installation for Windows 10/11, macOS 12 or newer and Linux.
- `scripts/check_install.py`: starts the app, loads a file, runs one analysis and stops, to check an installation.
- CI installs and tests on macOS 15 (Apple silicon and Intel) and Windows Server 2025.

### Changed
- Recorded benchmark results were run again with the corrected code wherever their exact input data could be recovered; the rest are
  listed as older in `docs/RESULTS.md`. What changed and what did not: [docs/BENCHMARK_REGENERATION.md](docs/BENCHMARK_REGENERATION.md).
- Decision-task records store file paths relative to the data folder instead of absolute paths of the machine that ran them.

### Fixed
- `kalman.fit_mle`: 0.3.0 scaled the diffuse prior with the data, which put rounding noise into the numerical gradient, so the fit could
  stop early for data at a high level. Trend-cycle model of US log GDP: log-likelihood -480.20 without standard errors, now -479.72 with
  them. The fit also reports convergence correctly (20 of 20 simulated local-level series, before 0 of 20).
- Windows: saving could fail while another program had the file open; very long URLs gave an internal error; the paper builder used the
  system text encoding and failed when its output was on another drive.

## [0.3.0] - 2026-12-26

### Changed: numbers you may see differ
These are corrections. Results saved or recorded with earlier code can differ on a re-run. The stored benchmark, decision and
evidence results under `benchmarks/results/` (and the figures and `docs/RESULTS.md` built from them) were **not** regenerated in this release (see Unreleased above).
"Before" means commit `5822d7c`.

| Function | Before | After |
|---|---|---|
| `jumps_and_svj.bates_call`, `calibrate_*` (Heston cumulants) | wrong second cumulant and a wrong small-`kappa` branch: the COS price was wrong for slow mean reversion and `nan` at `kappa=0`. S0=K=100, T=1, r=3%, kappa=0.05, theta=v0=0.04, xi=0.4, rho=-0.7, no jumps: 2.9554, the no-arbitrage lower bound the price was clipped to | 8.4700, equal to the Heston integral. `bates_call` now takes its cumulants from the characteristic function and doubles the number of COS terms until settled |
| `jumps_and_svj.kou_call_cos` | fixed 256 terms; too few at short maturity and low volatility. One-day example (sigma 0.05): 0.1781 | terms doubled until settled: 0.1604 (Lewis integral 0.1605) |
| `tail_and_backtests.fit_gev` | could stop at its start value for heavy tails (a sample drawn with xi=0.6: xi=0.00, log-likelihood 372.9) | fitted in unit-free form: xi=0.54, log-likelihood 435.8 |
| `tail_and_backtests.fit_gpd_mle` | stopped short of the maximum for short tails; depended on the units of the data; wrong likelihood to first order near xi=0 | extra derivative-free step, fit on `y / mean(y)`, corrected expansion |
| `hawkes.expected_count` | cancellation near the critical branching ratio (mu=beta=1, alpha=1-1e-11, T=10: 9.9999) | 60.0000. An integer `mu` no longer truncates `intensity_at` |
| `almgren_chriss` closed forms | rounding error for small `kappa*T` (example variance off by 2.5%) | the small-`kappa*T` limit is used below 1e-4 |
| `american_and_exotics.psor_american`, put with `r < 0` | lower boundary used the intrinsic value and the last boundary point was a number (deep in the money, r=-20%, T=5: 96.07) | European lower boundary (267.90); boundary `nan` where there is no early exercise |
| `garch.fit_garch`, `robust_se`, DCC | estimates and standard errors depended slightly on the units of the returns | fitted on standardised returns, reported in the input's units |
| `kalman.fit_mle` | the diffuse prior could be informative for data with a high level or large units | the prior variance scales with the data; the returned model carries it |
| `iv_gmm.iv_2sls`, J test with `hc1` / `hac` | J at the 2SLS estimate, over-rejecting: 10.8% at nominal 5% in a 4 000-draw heteroskedastic simulation | J at the two-step GMM estimate: 4.8% in the same simulation (the coefficients are still 2SLS) |
| `causal.sun_abraham` | event-study standard errors ignored that cohorts share the controls, and counted the unit effects nested in the clusters | `w'Vw` with the full covariance, and nested effects left out of the small-sample factor. On a balanced 60-unit, 6-period design the second change alone makes standard errors about 9% smaller |
| `causal.callaway_santanna` | a group of one unit was given zero variance | its standard error is `nan` |
| `causal.synthetic_control` | weights depended on the units of the outcome | unit-free; warns if the optimiser does not converge |
| `panel_fe_re` (Hausman) | the statistic and degrees of freedom depended on units | unit-free |
| `growth_and_open.dornbusch_overshoot`, `phi > 0` | wrong eigenvalue; default overshoot ratio 2.224 | 2.093. With `phi = 0`, `delta` is not used, so results jump between `phi = 0` and small `phi > 0` (two different models) |
| `growth_and_open.rck_saddle_path` | wrong path when starting far above the steady state | the search bracket is widened |
| `rmt.core.mp_cdf` | numerical integration, inaccurate at the hard edge (`q=1`, x=1: 0.6064) | closed form: 0.6090 |
| `statphys.noneq_langevin.crooks_test` | sign error in the BAR estimator with unequal forward and reverse sample sizes | corrected |

### Changed: API
- `rmt.core.mp_cdf` no longer takes `n_grid`.
- CSV uploads: a file whose header and first row split into columns with another delimiter, while that character stays unquoted
  inside the fields read, is now refused with a message naming the `delimiter` option.
- `jumps_and_svj.kou_call_cos` and `bates_call` default to `N=None` (chosen by the function).
- `backtest.sharpe_inference.sharpe_inference` returns `nan` for fields whose variance is not positive (series with few active
  periods), with the reasons in `undefined`.

### Added: library
- `axiom/backtest/multiple_testing.py`: Hansen's SPA test, White's Reality Check, Romano-Wolf StepM, Holm / BH / BY adjusted p-values.
- `axiom/backtest/sharpe_inference.py`: Sharpe standard error under skewness, kurtosis and AR(1), PSR, minimum track record,
  minimum detectable Sharpe.
- `axiom/risk/ebacktest.py`: anytime-valid e-backtests of VaR and ES forecasts.
- `axiom/forecasting/online_conformal.py`: conformal PI control and decaying-step online conformal thresholds.
- `axiom/portfolio/shrinkage.py`: quadratic-inverse shrinkage (QIS) covariance.
Their measured limits are in LIMITATIONS 54 to 58.

### Added: app
- `python -m axiom.app` computes in worker processes: a run can be cancelled and stops after `AXIOM_COMPUTE_TIMEOUT_S` (default 120 s).
- A saved analysis, comparison, simulation, strategy test or research bundle can be run again and compared with what was saved.
- CSV uploads take a column delimiter and a decimal mark (`decimal=point`, when chosen, reads grouped `1,234` as 1234); the
  upload form also has "sort rows by date". Re-running a save compares your columns even if they are named like metadata keys.
- Four analyses: data-snooping tests (`strategy_spa`), Sharpe inference, VaR/ES e-backtest, online conformal bound. QIS is a
  covariance choice in the portfolio analyses.
- The strategy tester records the distinct configurations tried on a table in the session and reports a deflated Sharpe ratio.
- The analysis picker groups by category, marks what the loaded data cannot run, and parameters have readable labels.

### Added: CI and tooling
- `scripts/check_docs.py` (`make check-docs`) checks documented counts, API routes and relative links against the code.
- Coarse time and memory regression guards; all browser tests run in CI; `cargo audit` of the Rust dependencies.
- Test suites at release (Linux, Python 3.12): 3084 fast tests passed and 10 skipped; 99 browser tests passed.

## [0.2.1] - not released separately, included in 0.3.0

### Changed: behaviour you may notice (engineering review, 2026-12)
- The app refuses inputs over per-analysis size limits, bounds concurrent work ("busy"), and checks `Host`, `Origin` and proxy headers. A tunnel that exposed the whole API no longer does; use `--webhook-host`.
- Uploads never guess day/month order (`date_order`), sort newest-first files (stated), and refuse numbers that are neither `YYYYMMDD` nor unix time as dates. `.xls` is not accepted.
- Some results changed because they were wrong: see `docs/overhaul/QUANT_RESEARCH_AUDIT.md` and `docs/overhaul/FINAL_CRITIQUE/MATHEMATICS_CRITIQUE.md` (Kelly sizing on simple returns, HAR-RV default, unit-root and rank tests, event studies, McCrary, and others).
- Renamed result keys: drawdown probabilities are now `prob_ever_below_start_*`.
- Higher minimum versions for the `app` extra (security fixes); installed wheels now include the web front end.

### Added — Deep Quant / Math / Physics pillars
- `axiom/pricing/fourier_and_surfaces.py`: COS method, Carr-Madan FFT, Lewis (2001) pricing, SVI surface with butterfly `g(k)` check, exact SVI risk-neutral density, Dupire local-vol (Crank-Nicolson).
- `axiom/stochastic/jumps_and_svj.py`: Merton, Kou, Bates (SVJ) characteristic functions, COS calibration.
- `axiom/mc/variance_reduction.py`: scrambled Halton, Latin hypercube, PCA/Brownian-bridge paths, RQMC with standard errors, pathwise & Vibrato Greeks, bridge-corrected barriers.
- `axiom/risk/tail_and_backtests.py`: Ferro-Segers extremal index, declustered POT, bounded GPD MLE with Fisher SEs, GEV, CAViaR (SAV/AS), Dynamic Quantile test, Acerbi-Szekely Z1, exact FZ0 joint (VaR, ES) score + Diebold-Mariano comparison, Berkowitz, Basel traffic light.
- `axiom/rmt/spectral.py`: Tracy-Widom F1/F2 (Bornemann quadrature), BBP inversion, Ledoit-Wolf (2020) analytic nonlinear shrinkage, free additive/multiplicative convolution.
- `axiom/geometry/spd_ot.py`: SPD manifold geometry (AIRM / log-Euclidean / Bures-Wasserstein), Frechet mean, curvature, unbalanced Sinkhorn, exact LP EMD with duals, Gromov-Wasserstein.
- `axiom/statphys/noneq_langevin.py` (BAOAB, Jarzynski/Crooks, FDT, MFPT, Eyring-Kramers), `axiom/statphys/critical_and_spinglass.py` (Onsager free energy, Wolff cluster, SK exact/RS/TAP/parallel tempering), `axiom/quantum/open_and_ite.py` (Lindblad, CPTP/Choi, noisy EWL, MPS/TEBD).
- `axiom/econometrics/causal.py`: 2x2 DiD (cluster/HC1 SEs), Callaway-Sant'Anna (2021) group-time ATT(g, t), Sun-Abraham (2021) interaction-weighted event study, sharp & fuzzy RDD (local-linear 2SLS Wald + delta-method SEs) with Imbens-Kalyanaraman bandwidth & McCrary density test, and Abadie-Diamond-Hainmueller synthetic control with placebo test.
- `axiom/econometrics/diagnostics_panel.py`: one-way FE/RE (Swamy-Arora) & Hausman test, one-way/two-way (CGM) clustered SEs, Driscoll-Kraay panel HAC SEs, Andrews Sup-Wald & Bai-Perron DP structural breaks, Koenker-Bassett quantile regression (HiGHS LP), Clark-West nested forecast test, and Hansen-Lunde-Nason Model Confidence Set.
- `axiom/macro/growth_and_open.py`: Ramsey-Cass-Koopmans steady state & saddle-path shooting, linear IS-LM, Mundell-Fleming (floating/fixed), Dornbusch overshooting, Hodrick-Prescott filter, and Hamilton (2018) regression filter.
- `axiom/games/market_design.py`: VCG auction (unit-demand/multi-unit LP with Clarke pivot payments), Gale-Shapley stable matching, and Arrow-Debreu Cobb-Douglas pure-exchange competitive equilibrium.

### Fixed
- CI: `tests/test_rhen_import.py` now skips without `torch`; `risk_parity()` solves in unit-diagonal correlation space so results are scale-invariant to ~1e-13 across Python versions.
- `axiom/geometry/spd_ot.py`: fixed sign flip in AIRM `spd_sectional_curvature` (skew-symmetric commutator norm squared is `sum(comm * comm)`, not `sum(comm * comm.T)`).
- `bs.py` dividend yield `q`, put Greeks, `implied_vol`; `baw_american` for `r <= 0` (CRR fallback floored at European); CRR probability guard; Heston parameter validation; GPD `xi` bound; HJB fill probability `-expm1`.
- `diagnostics_panel.py`: use consistent within-group variance `sigma2_u` in RE covariance for PSD Hausman difference matrix.
- Math/physics/econ audit fixes across `rmt`, `wasserstein`, `hmc`, `tnet`, `cn`, `ising`, `gaugeqft`, `schrodinger`, `fokker_planck`, `qfin_qubo`, `bvar`, `iv_gmm`, `vol_multivariate`, `local_projections`, `unitroot`, `cointegration`, `garch`, `svar`, `dsge`, `recession`, `games`, `validation`.
- New tests: `tests/test_pillar_quant_deep.py`, `tests/test_pillar_math_physics_deep.py`, `tests/test_pillar_physics_deep.py`, `tests/test_pillar_econ_deep.py`.

## [0.2.0] - 2026-12-21

### Added — Quantitative Finance, Econometrics, Macro & Risk
- `axiom/pricing/sabr.py`: Hagan (2002) lognormal & normal implied volatility, shifted SABR for negative forwards, bounded nonlinear least-squares calibration, and correlated Monte Carlo simulator.
- `axiom/pricing/rates.py`: Vasicek (1977) and CIR (1985) zero-coupon bonds & exact European bond options, Nelson-Siegel / Nelson-Siegel-Svensson yield curves + calibration, and fixed-income bond pricing, YTM, Macaulay/modified duration, convexity, DV01, and key-rate durations.
- `axiom/pricing/american_and_exotics.py`: CRR binomial tree, Barone-Adesi-Whaley (1987) American approximation, Projected SOR (PSOR) Crank-Nicolson free-boundary American PDE solver, and Reiner-Rubinstein (1991) continuous single-barrier closed forms (with Broadie-Glasserman-Kou discrete monitoring shift).
- `axiom/stochastic/heston_qe.py`: Andersen (2008) Quadratic-Exponential (QE-M) Heston Monte Carlo scheme with martingale correction.
- `axiom/econometrics/factors.py`: Time-series factor regressions (OLS & Newey-West HAC), exact Gibbons-Ross-Shanken (1989) `F`-test, and Fama-MacBeth (1973) two-pass regression with Shanken (1992) errors-in-variables correction.
- `axiom/econometrics/cointegration.py`: Engle-Granger two-step cointegration test (with half-life), Johansen (1988/1991) trace & max-eigenvalue rank tests, and VECM estimator with exact levels-VAR conversion.
- `axiom/econometrics/iv_gmm.py`: 2SLS and two-step/iterated efficient linear GMM (classical, HC1, HAC) with first-stage `F` / Cragg-Donald, Hansen `J`, and Durbin-Wu-Hausman diagnostics.
- `axiom/econometrics/vol_multivariate.py`: Corsi (2009) HAR-RV realized volatility and Engle (2002) two-step QML DCC-GARCH(1,1).
- `axiom/risk/coherent_and_drawdown.py`: Cornish-Fisher VaR, Acerbi (2002) exponential & power spectral risk measures with coherence-axiom checker, Chekhlov-Uryasev-Zabarankin (2005) CDaR portfolio LP, and fractional Kelly growth/drawdown bounds.
- `axiom/macro/recession.py`: Binary probit MLE (Newton-Raphson with analytical Fisher SEs, marginal effects, Brier score, ROC-AUC), static/inertial Taylor rule estimator, and Okun's law regression.

### Fixed — Numerical, Statistical, Security & Contract Hardening
- Hardened numerical edge cases across pricing (`bs.py`), stochastic models (`heston.py`, `hawkes.py`, `rough.py`, `stylized_facts.py`), PDEs (`cn.py`, `fokker_planck.py`, `schrodinger.py` `21!` overflow), execution (`almgren_chriss.py`, `hjb.py`, `mfg.py`), RMT (`rmt/real.py` Sharpe denominator, missing rebalance dates, `N=1`), statphys (`ising.py`), games, quantum finance, tensor networks, gauge QFT, and QMC.
- Fixed econometric/statistical bugs in `portfolio/optimizers.py` (`max_sharpe` negative-sum sign flip), `econometrics/var.py` (`bootstrap_irf` bias correction), `econometrics/local_projections.py` (`p==0` wrap-around), `econometrics/kalman.py` (Hessian PD check & Joseph update), `econometrics/regime_switching.py`, `econometrics/garch.py`, `econometrics/bvar.py`, `econometrics/unitroot.py`, `macro/dsge.py` (JAX double-`where` safe gradients), `macro/scenarios.py` (feasibility check), `risk/copulas.py` (log-space Clayton), `risk/evt.py`, `risk/var_es.py`, `geometry/fisher.py` (stationarity), `tda/persistence.py`, `bayes/`, `forecasting/`, `backtest/`, and `signatures/`.
- Fixed app, provider, data-store, paper, decide, and Rust engine bugs: `saved.js` top-level `notices`/`provenance`/`banner` contract, `forms.js` `choices`/`list`/nullable serialization, `data.js` intervals & FMP search, thread-safe `_PackDict` & replay locking, URL symbol escaping and caller param-override protection across all 9 providers, hash verification before overwriting cache in `store.py`, path-traversal protection, `weights_only=True` in `hybrid.py`, HTML attribute escaping in `paper/convert.py`, and AVX2 runtime gating inside safe `pub fn` wrappers in `engine/src/simd.rs`.
- Added regression tests (`tests/test_audit_fixes_quant.py`, `tests/test_audit_fixes_econ.py`, `tests/test_audit_fixes_app.py`, `tests/test_quant_econ_deepening.py`).
- Fixed pytest collection errors on clean environments (`pythonpath = ["."]`, `pytest.importorskip` guards for optional `torch`/`jax`, graceful skip when `third_party/rhen` is uninitialized).

### Added — Stock Analysis Hub, Multi-Provider & TradingView Integration
- `axiom/data/providers/alpaca.py`: Dual-secret Alpaca Markets adapter (`APCA-API-KEY-ID` + `APCA-API-SECRET-KEY`), strict symbol/feed/adjustment validation, truncated `next_page_token` refusal, `/v2/assets` filtered search, and `/v2/clock` key test (total **10 providers**).
- `axiom/data/providers/__init__.py`: Sibling `PROVIDER_META` dictionary (`ticker_hint`, `rate_limit_note`, `docs_url`, `auth_fields`) kept strictly separate from `CAPABILITIES`.
- `axiom/data/providers/base.py`: Dual-secret resolution, `test_key()`, and longest-first multi-secret redaction covering raw, URL-encoded, and JSON-escaped forms; `alphavantage.py` opt-in `outputsize` allowlist; `fmp.py` `Note`/`Information` rate-limit detection.
- `axiom/app/uploads.py`: Auto-detection and parsing of TradingView CSV exports (`time` UNIX s/ms or ISO UTC + OHLC + optional `Volume`) with collision checks and provenance transformation logs.
- Isolated TradingView Pine alert webhook inbox (`GET /api/integrations/tradingview`, `POST/DELETE /api/webhooks/tradingview/token`, `POST/GET/DELETE /api/webhooks/tradingview`) using constant-time `hmac.compare_digest`, streaming 64 KB cap, scalar-only fields, 60/min rate limit, and full `DatasetStore` isolation.
- `POST /api/providers/{name}/test` and `POST /api/providers/batch-fetch` (1–10 symbols, deduplication, fail-fast on missing key/rate limit, per-symbol error isolation & scrubbing).
- `axiom/app/analyses_quant_v2.py` (**8 new analyses**, 57 total): `johansen_vecm`, `factor_grs_fmb`, `har_rv`, `dcc_garch`, `iv_gmm_reg`, `macro_recession_rules`, `coherent_risk_cdar`, `cdar_portfolio`.
- `axiom/app/simlab_quant_v2.py` (**4 new simulators**, 21 total): `american_exotics_pricer`, `rates_bond_lab`, `sabr_smile_lab`, `heston_qe_lab`.
- `axiom/app/bundle.py` + `POST /api/research/bundle` (**One-Click Full Stock Analysis Tearsheet** with `quick`, `risk_focus`, `full_stock` presets) and `research_bundle` save/export support in `saves.py` (JSON/Markdown/HTML).
- Dashboard UX upgrades: `activeDatasetId` & `?ds=` deep-linking across Chart/Analyses/Compare/Lab/Palette, searchable/categorized Analyses picker, Chart indicator presets (`Trend`, `Momentum`, `Volatility`) & quick-action links, 1-click Watchlist `Fetch`/`Open`, keyed-first provider sorting, date range presets, persistent batch-fetch summary, and TradingView integration card.
- Security/critique hardening + regression suite (`tests/test_v2_stock_hub_and_security.py`): streaming webhook body cap, `research_bundle` simulation-watermark guard, TradingView CSV HTTP upload double-parse fix, full-buffer `SAVE_MARKER` scan, atomic dual-secret rotation, case-insensitive provider parameter allowlists, scrub-before-slice, and HTTP 422 pre-validation across `quant_v2` analyses.

### Changed — Tooling, CI & Documentation
- Bumped package and Rust crate version consistently to `0.2.0`; replaced deprecated `project.license` table in `pyproject.toml`.
- Upgraded `.github/workflows/ci.yml` (recursive submodule checkout, Python 3.10-3.13 matrix, Rust engine job, paper & docs-site build checks).
- Expanded `Makefile`, updated `CITATION.cff`, `NOTICE.md`, `README.md`, `LIMITATIONS.md`, `docs/APP_API.md`, `scripts/build_report.py`, and `scripts/build_docs_site.py`.
- Added `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.
