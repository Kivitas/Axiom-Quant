# Changelog

All notable changes to **Axiom-Quant** are documented here.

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

### Changed — Tooling, CI & Documentation
- Bumped package and Rust crate version consistently to `0.2.0`; replaced deprecated `project.license` table in `pyproject.toml`.
- Upgraded `.github/workflows/ci.yml` (recursive submodule checkout, Python 3.10-3.13 matrix, Rust engine job, paper & docs-site build checks).
- Expanded `Makefile`, updated `CITATION.cff`, `NOTICE.md`, `README.md`, `LIMITATIONS.md`, `scripts/build_report.py`, and `scripts/build_docs_site.py`.
- Added `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, and `.github/PULL_REQUEST_TEMPLATE.md`.
