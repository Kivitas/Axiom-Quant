# Changelog

All notable changes to **Axiom-Quant** are documented here.

## [0.2.1] - Unreleased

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
