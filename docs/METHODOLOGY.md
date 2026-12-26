# Methodology: main models, assumptions, checks and limits

This covers the engines behind the dashboard and the core of the library. It is a map, not a proof: each module's docstring states
the mathematics, `tests/` holds the known-answer checks, and [LIMITATIONS.md](../LIMITATIONS.md) lists caveats in detail.
References are the ones the code cites; they have **not** been re-checked against the original publications in this review.
"Checked" below means an automated test compares the code with a closed form, an identity, a simulation with known truth or
another library. It does not mean a model fits any market.

## Derivatives and rates

| Engine | Model and main assumptions | Checked by | Limits |
|---|---|---|---|
| Black-Scholes and Greeks (`pricing/bs.py`) | lognormal spot, constant rate, yield and volatility, European | finite differences, parity, `T=0` / `sigma=0` limits (`test_bs_and_greeks.py`) | implied volatility raises when the price is outside no-arbitrage bounds |
| SABR, Hagan (2002) (`pricing/sabr.py`) | asymptotic expansion | ATM continuity, calibration round trip, Monte Carlo | can imply negative densities at extreme parameters |
| American (`pricing/american_and_exotics.py`) | CRR tree, Barone-Adesi-Whaley, PSOR finite differences | mutual agreement | BAW is an approximation |
| Fourier (`pricing/fourier_and_surfaces.py`) | COS (Fang & Oosterlee 2008), Carr-Madan, SVI (Gatheral & Jacquier 2014) | closed-form cases | SVI fits are unconstrained; violations are reported |
| Heston, rough Bergomi (`stochastic/`) | characteristic function; Andersen (2008) QE-M Monte Carlo | Black-Scholes limit, cross-method agreement | no market-smile calibration for rough Bergomi |
| Rates (`pricing/rates.py`) | Vasicek, CIR, Nelson-Siegel(-Svensson), bond analytics | parity, curve recovery, numerical duration | single-curve |

## Risk and portfolios

| Engine | Model and main assumptions | Checked by | Limits |
|---|---|---|---|
| VaR / ES and backtests (`risk/var_es.py`, `tail_and_backtests.py`) | historical, normal, GARCH, filtered historical; Kupiec (1995), Christoffersen, Acerbi & Szekely (2014) | `test_var_family.py`, `test_backtest_risk.py` | the Christoffersen test is over-sized in simulation; non-converged fits are reported |
| EVT (`risk/evt.py`) | peaks over threshold (generalised Pareto), Hill (1975) | simulated tails | threshold choice drives results |
| Mean-variance, min-variance, risk parity, CVaR, HRP, Black-Litterman (`portfolio/`) | returns stationary enough to estimate moments | `test_portfolio.py`, `test_app_portfolio.py` | expected-return error dominates; infeasible problems raise |
| QIS shrinkage (`portfolio/shrinkage.py`), Ledoit & Wolf (2022) | independent rows, finite fourth moments | simulated truth | not compared with the authors' output; do not invert when assets are close to observations |
| E-backtests of VaR / ES (`risk/ebacktest.py`), Wang, Wang & Ziegel | bets use only past losses; ES test presumes the VaR forecast | simulated size; closed forms | one-sided; a small e-value is not evidence for the model |
| Covariance cleaning (`rmt/`) | Marchenko-Pastur, Ledoit-Wolf (2004, 2020), Tracy-Widom (Bornemann 2010) | `test_rmt.py`, scikit-learn cross-check | the LW (2020) case with more assets than observations is **not** verified against a reference |

## Forecast bounds

| Engine | Model and main assumptions | Checked by | Limits |
|---|---|---|---|
| Online conformal thresholds (`forecasting/online_conformal.py`), Angelopoulos et al. | any score sequence; no exchangeability | the papers' deterministic coverage bounds | long-run average coverage only |

## Econometrics

| Engine | Main assumptions | Checked by | Limits |
|---|---|---|---|
| GARCH/GJR/EGARCH, DCC (Engle 2002), HAR-RV (Corsi 2009) | stationarity; HAR defaults to levels, log form is smearing-corrected | simulated parameters, `arch` cross-checks | two-step DCC standard errors ignore first-step error |
| ADF, KPSS, PP, Engle-Granger, Johansen, VECM | linear model, no breaks | size checks on random walks | Johansen null is simulated, or lag-free with the Reinsel-Ahn (1992) correction when simulation would be too slow; constant input raises |
| Factors, GRS, Fama-MacBeth (with Shanken 1992) | stable betas | `test_quant_econ_deepening.py` | GRS assumes i.i.d. normal errors and excess returns supplied by you |
| DiD, Callaway-Sant'Anna, Sun-Abraham, RDD, McCrary, synthetic control (library only) | parallel trends / continuity | `test_pillar_econ_deep.py`, `test_overhaul_critique_math.py` | McCrary refuses discrete running variables and over-rejects under strong skew |
| VAR, SVAR, BVAR, local projections, IV/GMM, Kalman, regimes | identification is an assumption you supply | known-truth simulations | see LIMITATIONS 17 |

## Backtesting and execution

* Signals use information up to bar `t` and trade at `t+1` (open, else close). Fees and slippage are parameters you set; market
  impact, borrow cost and financing are not modelled.
* SPA (Hansen 2005), Reality Check (White 2000), StepM (Romano & Wolf 2005) and Holm / BH / BY (`backtest/multiple_testing.py`):
  stationary bootstrap over the strategy columns you supply. Cross-checked with `arch`; size simulated. Conservative when
  observations / mean block length is below about 20 (LIMITATIONS 54).
* Sharpe ratio standard error, PSR, minimum track record and detectable Sharpe (`backtest/sharpe_inference.py`): first order,
  skewness, kurtosis and AR(1). Checked by simulation and the reference values of the authors' code (the paper was not read).
  Over-rejects in short, skewed samples (LIMITATIONS 55).
* Purged and combinatorial cross-validation, Deflated Sharpe and PBO are in `backtest/validation.py`. They reduce, but do not
  remove, selection bias: report how many variants you tried.
* Uploaded or provider data may already contain survivorship bias or restatements; AXIOM cannot detect that. No corporate-action
  adjustment or trading calendar is applied.
* Execution models (`execution/`: Almgren-Chriss, Obizhaeva-Wang, Avellaneda-Stoikov) are uncalibrated theory.

## Simulations and reproducibility

Simulator output is labelled "SIMULATION - not market data". Random simulations take a seed; saved results record parameters,
data hashes and a hash of the source code. Bit-identical results across platforms or library versions are not guaranteed.
