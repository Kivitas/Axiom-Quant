# Quantitative research audit: mathematical correctness

Scope: bugs in the mathematics, not style. Code was audited at commit `1ea729a`. No source file was changed.
Probes ran with `PYTHONPATH=. .venv/bin/python` on the repository's own venv. No packages were installed.

**Labels.** VERIFIED means the behaviour was reproduced by running code; the output shown is the actual output
(rounded where marked). HYPOTHESIS means it was found by reading the code and not executed. "Found correct" below means
"agreed with the stated cross-check on the inputs tried". It is not a proof of the model.

**Severity.** P0: data loss or a wrong headline number on every run. P1: materially wrong result under ordinary inputs.
P2: wrong or misleading result at boundaries, or silent non-convergence or substitution. P3: minor.
No P0 was found.

Line numbers refer to files under `axiom/`.

---

## P1

### QNT-01 (P1, VERIFIED): Kelly leverage in the app is computed from log returns
`app/analyses_quant_v2.py:362,376-378` (`_run_coherent_risk`, `input_kind="price"`, which is the default).
`_ret_series` returns log returns. Their mean is passed to `fractional_kelly` as the GBM drift `mu`.

Reproduction: 200,000 simulated daily simple returns, annual mean 10%, volatility 40%; full Kelly, rf=0.
```
app kelly lev 0.1283      correct 0.6287   (mean/var of simple returns)
```
Expected: `f* = (mu - rf)/sigma^2`, where `mu` is the arithmetic drift. The mean log return estimates `mu - sigma^2/2`,
so the app's leverage is low by 0.5 in units of leverage (theory: 0.02/0.16 = 0.125). It can also flip sign for
positive-drift assets when `mu < sigma^2/2`. `growth` and `sharpe` in the same table inherit the error.

Fix: use `expm1(r)` for the Kelly inputs, as `analyses_portfolio.a_kelly` already does, or add `0.5*var`.
Test: a synthetic price series with a known mean and variance; assert the leverage equals `mean/var` of simple returns.

### QNT-02 (P1, VERIFIED): "probability of drawdown" is the probability of falling below the starting wealth
`risk/coherent_and_drawdown.py:205-218`; shown to users through `_run_coherent_risk`.
`(1-D)^(2/c-1)` is the probability of ever falling to `(1-D)` times the **initial** wealth. It is not the probability of
a drawdown of D from the running peak, which over an infinite horizon is 1 for this process.

Reproduction: `fractional_kelly(.08, .2, 1.0)` gives `prob_drawdown_20pct = 0.8`. Simulation of the same process
(weekly steps, 4000 paths):
```
T=10y  P(dd from peak>=20%)=1.0   P(below 80% of start)=0.718
T=200y P(dd from peak>=20%)=1.0   P(below 80% of start)=0.7745
```
Fix: rename to "probability of ever falling D below starting wealth" (keys, docstring, table), or compute a
finite-horizon peak drawdown probability by simulation and label the horizon.
Test: assert the label; assert a simulated long-horizon peak drawdown probability is not presented as `(1-D)^(2/c-1)`.

### QNT-03 (P1, VERIFIED): pairs tester on raw prices trades the wrong hedge
`app/simlab_pairs.py:99-101`, reached with `log=false` (`:261`; the default is `true`).
With raw prices `beta` is a **share** ratio (`py - beta*px`). The sizing uses `(1, -beta)` as **dollar** weights,
which is only right for log prices.

Reproduction: `py = 200 + 3*px` exactly, `beta = 3`, long spread, zero costs; `px` rises by 10 so the spread is unchanged.
```
raw-price pair, spread py-3px unchanged; pnl = -1320.93 on 10000   (px0=48.78, py0=346.34)
```
Expected: 0. A hedged position has `ny_shares : nx_shares = 1 : -beta`, so the dollar weights are `py : -beta*px`.
Fix: when `p["log"]` is false, size with `b_dollar = beta*px[t]/py[t]` at entry.
Test: the construction above; assert |pnl| < 1e-8.

### QNT-04 (P1, VERIFIED): bonds with off-grid maturity get wrong cash flows
`pricing/rates.py:257-261`. Used by `bond_price`, `bond_ytm`, `bond_risk_metrics`, `key_rate_durations` and the rates
lab (maturity is a free float from 0.5).

Reproduction (face 100, coupon 6%, semiannual, ytm 6%):
```
T=1.25  times [0.5, 1.25]            cf [3, 103]          price 98.5757   (a coupon is missing)
T=1.75  times [0.5, 1, 1.5, 1.75]    cf [3, 3, 3, 103]    price 101.3626  (full coupon for a quarter)
T=0.2   times [0.2]                  cf [103]             price 101.7893
```
Cause: `n = round(maturity*freq)` (banker's rounding) and only the last time is overwritten.
Expected: coupons at `T, T-1/f, T-2/f, ...` > 0; the reported price should state whether it is dirty or clean.
For a short first stub, subtract or prorate the accrued coupon. A par bond at coupon = ytm should be near 100 clean.
Fix: build the schedule backward from maturity; report accrued interest.
Test: T in {0.2, 1.25, 1.75}; clean price within 0.05 of 100; the coupon count equals `ceil(T*f - 1e-9)`.

### QNT-05 (P1, VERIFIED): Merton series silently truncates at 40 terms
`stochastic/jumps_and_svj.py:58,77`. Library function; no app caller found.
```
lam=50 T=1: merton_call 6.897        Lewis integral of merton_cf 31.828
lam=20 T=5: merton_call 9.8e-09      Lewis integral 48.465
```
Expected: the Poisson weights run over `n` around `lambda*(1+kappa)*T`, which here is about 49 and 99.
Fix: `n_max = ceil(lt + 10*sqrt(lt) + 20)`, or raise if the remaining Poisson mass exceeds a tolerance.
Test: the two cases against `lewis_call` to 1e-8.

### QNT-06 (P1, VERIFIED): Nelson-Siegel calibration stops in a local minimum
`pricing/rates.py:245`. One bounded scalar search over a non-convex SSE. Library function; no app caller found.

Reproduction: exact NS data with `beta=(.04,-.02,.03)`, `tau=0.15`, maturities 0.25 to 30.
```
fit_nelson_siegel -> tau1=14.99999 (upper bound), beta2=-0.0037, rmse 6.5e-4
brute grid        -> tau1=0.1507, rmse 1.3e-6
```
Fix: coarse log grid over `tau_bounds`, then a bounded refinement around the best cell; flag a solution at a bound.
Test: recover `tau` for true values {0.15, 0.5, 2, 8} with rmse < 1e-6.

### QNT-07 (P1, VERIFIED): with sigma = 0 an American option is priced as European
`pricing/american_and_exotics.py:59-60, 103-104`.
```
crr_price(80,100,r=.1,sigma=0,T=1,"put",american=True) = 10.4837
baw_american(same)                                    = 10.4837
```
Expected: 20.0, because immediate exercise pays `K - S`. With zero volatility the value is
`max over t in [0,T] of exp(-rt) * payoff(S*exp((r-q)t))`.
Fix: evaluate that maximum (endpoints, plus the interior stationary point when q != 0) for American style.
Test: the case above equals 20; `value >= intrinsic` over a grid with sigma=0.

## P2

### QNT-08 (P2, VERIFIED): COS auto-cumulants are numerical noise at short maturity
`pricing/fourier_and_surfaces.py:55-71, 118`. `c4` is a fourth difference with `h=1e-3`, so rounding noise of order
1e-4 dominates and inflates the truncation range, leaving N=128 too coarse.
```
S=K=100, r=.03, sigma=.05, T=1/365
estimated (c1,c2,c4) = (7.9e-05, 6.85e-06, 6.7e-04)     true c4 = 0
cos_price default 0.2735    with exact cumulants 0.108565    Black-Scholes 0.108565
```
Related (also measured): a strike array shares one range. `K=[1,100,10000]`, sigma .2, T .1 gives
`[99.003, 2.6855, 0.0791]` against exact `[99.003, 2.6715, 0.0]`. A long-dated Heston case (kappa .5, xi 1, rho -.9,
T=10) gives 25.620 at N=128 against 26.251 from the integral and from COS with N=8192.
`merton`, `kou` and `bates` pass analytic cumulants; direct `cos_price` callers do not.
Fix: larger step scaled to `c2` (or analytic/complex-step cumulants); price strikes with their own ranges; check
convergence by doubling N and raise or warn.
Test: BS grid over sigma {.01..2} x T {1h..30y}; max absolute error < 1e-6 or an explicit warning.

### QNT-09 (P2, VERIFIED): strategy tester says buy-and-hold uses the same entry bar; it does not
`app/strategy.py:16, 480`.
```
first fill: sma_cross at bar 186, buy_hold at bar 1
```
Benchmark return, Sharpe and drawdown therefore cover bars the rule could not or did not trade. The strategy's Sharpe
also includes its flat warm-up zeros, and compared rules have different warm-ups. `replay.py` does align the benchmark.
Fix: evaluate every rule and the benchmark from the common first tradable bar (max warm-up), or correct the text.
Test: the benchmark's first fill equals warm-up+1; metrics computed on the common window.

### QNT-10 (P2, VERIFIED): implied volatility silently returns 0 or the seed floor 1e-4
`pricing/bs.py:304, 318`. Absolute tolerances of 1e-14 and 1e-12 on the price.
```
true sigma .2,  K=160 T=.1  price 5.6e-14 -> 0.0001
true sigma .2,  K=150 T=.08 price 3.6e-13 -> 0.0001
true sigma .3,  K=170 T=.05 price 1.4e-15 -> 0.0
true sigma .1,  K=200 T=.25 price 2.7e-44 -> 0.0
```
`analyses_vol.implied_vol` is a separate function and refuses such quotes; this is the library one.
Expected: the true sigma, or an explicit "not invertible" error.
Fix: relative tolerance on time value; raise when the time value is below resolution; never return the seed untested.
Test: round trip either recovers sigma to 1e-6 or raises.

### QNT-11 (P2, VERIFIED): catastrophic cancellation at small mean reversion or small volatility
`pricing/rates.py:41-44` (Vasicek `logA`), `:116` (CIR `logA`).
```
Vasicek ZCB(r0=.03, tau=5, theta=.04, sigma=.01): kappa=1e-10 -> 1.4481   expected 0.862503
CIR bond option, sigma=1e-7 -> 0.029687    sigma=0 branch -> 0.029266
```
Expected: the Vasicek kappa->0 limit is `exp(-r*tau + sigma^2 tau^3/6)`.
Fix: series expansion (or the limit formula) below a threshold in `kappa*tau` and `sigma`.
Test: continuity across the threshold to 1e-8.

### QNT-12 (P2, VERIFIED): Heston integral price wrong near xi = 0 and at T = 0
`stochastic/heston.py:43` (threshold 1e-8), `:58-68`.
```
xi=2e-8: 8.8673    xi=1e-9 (closed branch): 8.9160    (BS limit 8.9160)
T=0, S=110, K=100: 12.2126   expected 10
deep OTM, T=.02: -2.6e-9
```
Only an `IntegrationWarning` for some of these.
Fix: rewrite `b-d` as `-xi^2 (iu+u^2)/(b+d)`; return intrinsic at T=0; clamp to no-arbitrage bounds; surface quad errors.
Test: xi sweep 1e-10..1e-2 is continuous; the T=0 case.

### QNT-13 (P2, VERIFIED): PSOR does not report non-convergence
`pricing/american_and_exotics.py:249-261`; used by the American lab (`app/simlab_quant_v2.py:38`).
```
psor_american(100,100,.05,.2,1): default 6.0873;  max_iter=1: 5.8102;  nx=800,nt=50,max_iter=50: 5.8949
CRR 4000 steps: 6.0902
```
The result object has no `converged` or `iterations` field.
Fix: record the worst residual; raise or flag. Test: `max_iter=1` must raise or set `converged=False`.

### QNT-14 (P2, VERIFIED): NaN inputs yield finite or silent prices
`pricing/bs.py:16-19, 74`.
```
call(100,100,0, sigma=nan, T=1) = 0.0        call(S=nan, ...) = nan
```
NaN passes `_validate`, and `sd > 0` is False for NaN, so the intrinsic branch is returned as if valid.
`put` also raises `TypeError` for a list `S` while `call` accepts it, because `put` multiplies `S` itself, not an array.
Fix: require `np.isfinite` on all inputs. Test: each NaN argument raises.

### QNT-15 (P2, VERIFIED): library Dupire substitutes ATM vol and clips to 500% without saying
`pricing/fourier_and_surfaces.py:400-425`.
Exact Black-Scholes surface with flat vol .2 (85 strikes 40..250, 40 maturities .05..2), evaluated at t=.05 on the
strikes: maximum local vol 5.0 (at K=67.5) and 61 of 85 values equal to the fallback value (expected .2 where defined).
If the ATM inversion fails, 0.2 is hardcoded (`:405`). The app's `local_vol_grid` masks and explains such points and
is not affected.
Fix: return NaN plus a mask. Test: the flat surface gives `|lv-.2|<.01` or NaN, never a substitute.

### QNT-16 (P2, VERIFIED): SVI calibration depends on the scale of total variance
`pricing/fourier_and_surfaces.py:315` (`b_scale` floor .05), plus absolute `b` lower bound and `ftol`.
True parameters `(.02,.1,-.5,0,.1)` are recovered. The same smile with all `w` multiplied by .001 fits with a maximum
relative error of 25%. Short-dated slices have small `w`.
Fix: fit `w / mean(w)` and rescale `a`, `b`. Test: scale invariance over 1e-4..10.

## P3

| ID | Label | file:line | Reproduction (actual) | Expected | Fix / test |
|----|-------|-----------|-----------------------|----------|------------|
| QNT-17 | VERIFIED | `pricing/asian.py:14` | `geometric_asian_call(100,100,0,0,1,12)` = `nan` | 0 (deterministic payoff) | branch on `sv==0`; test ATM sigma=0 |
| QNT-18 | VERIFIED | `pricing/american_and_exotics.py:327` | `barrier_price(100,100,90,r=-.03,sigma=.2,T=1,"doc",q=-.01)` raises "lambda is imaginary" with rebate=0 | a price (lambda is only needed for the rebate term F) | compute `lam` only if `rebate != 0` |
| QNT-19 | VERIFIED | `app/strategy.py:318` | long at 100, SL 10 / TP 10, bar opens 120 with low 80: fill 90 "stop-loss" | the resting take-profit fills at the 120 open | test the open against both levels first |
| QNT-20 | HYPOTHESIS | `portfolio/optimizers.py:268` | `cvar_min(long_only=False,max_weight=.5)` caps only above; a short has no lower cap (code; in the probe no weight went negative) | `abs(w) <= max_weight` | bounds `(-max_weight, max_weight)`; test with a forced short |
| QNT-21 | VERIFIED | `pricing/sabr.py:99` | `implied_vol_lognormal(.03,.03,30, SABR(.02,.5,-.9,3.0))` = `-0.578` | error or NaN with a reason | reject non-positive vol |
| QNT-22 | HYPOTHESIS | `app/simlab_quant_v2.py:75,78` | CIR gets `max(theta,1e-4)` and `max(r0,1e-4)` with no note | state the substitution or refuse the CIR curve | add a note; test negative r0 |
| QNT-23 | HYPOTHESIS | `app/analyses.py:520-529` | the VaR back-test table omits `meta["n_nonconverged_fits"]` | show it | test the table key |

## Observations (not counted as bugs)

- `app/analyses.py:paper_trade` fills at the close that produced the signal. It is stated in the output, but it is
  more optimistic than the strategy tester's next-open fill.
- `strategy.py` p-values are a normal approximation on serially dependent returns. The output says so.
- `_heston_cumulants` `c2` differed from a finite difference of `log cf` by 0.4% to 2% (`c1` agreed). It only sets the
  COS truncation range. Not investigated further.
- `calibrate_svi` and `calibrate` (SABR) do not enforce Lee wing bounds; `calibrate_svi` does not return solver status.

## Checked and agreed with an independent reference

| Area | Cross-check | Result |
|------|-------------|--------|
| Reiner-Rubinstein barriers, 8 types x 3 strikes x 3 (r,q) | quadrature with reflection density | max difference 2.5e-14 |
| Brownian-bridge barrier MC (4 types) | closed form | within 1.5 standard errors |
| Geometric Asian closed form | 2M-path MC | 0.9 standard errors |
| CIR bond option (sigma .1) | 200k-path MC | 1.2 standard errors |
| Kou COS | Lewis integral; 2 x 4M-path MC | Lewis 1e-10; MC within 1.8 s.e. |
| Merton series (lam=1) | COS | 1e-9 |
| Carr-Madan, Lewis | Black-Scholes with q | about 1e-9 |
| Heston integral | COS (N=256), QE-M MC | 2e-9; 0.5 s.e. |
| SABR calibration | round trip | recovers parameters |
| CN European call | BS, ATM and deep ITM/OTM | 1.5e-3 ATM; deep OTM about -5e-13 |
| ADF (n, c, ct), KPSS, PP | statsmodels, arch | statistics equal |
| Johansen (det 0, -1) | statsmodels | trace statistics equal; CV tables match my recollection of the statsmodels values (not re-read from the library) |
| GARCH-normal | arch | parameters within 3e-6; GJR-t log-likelihood slightly above arch's |
| Long-only min variance (300 random) | SLSQP | no worse case |
| Ledoit-Wolf | scikit-learn | 4e-15 |
| Almgren-Chriss closed forms | direct sum and numerical optimum | agree |
| RSI | own Wilder loop | exact |
| All strategy rules | prefix invariance at 3 cut points, one random series | no look-ahead seen |
| Read only, formulas looked right | BS Greeks, CRR, Andersen QE-M constants, Hagan normal/lognormal terms, MC LR/pathwise/vibrato weights, VaR/ES forecasts (past-only), Kupiec/Christoffersen/Z2, GPD VaR/ES, PSR/DSR/MinTRL, backtest engine timing and costs, range volatility estimators, app local-vol formula, HRP, Black-Litterman | no defect found |

Only `tests/test_bs_and_greeks.py` and `tests/test_pde.py` were run (they passed). The full suite was not run.

## Not checked

- `econometrics/`: kalman, var, svar, bvar, regime_switching, local_projections, factors, iv_gmm, causal,
  diagnostics_panel, vol_multivariate; VECM estimation.
- `risk/`: copulas, tail_and_backtests, gate, gate_smt. `rmt/`: real, spectral. `execution/`: hjb, mfg; nonlinear
  impact and Obizhaeva-Wang numerics. `pde/`: fokker_planck (read in part), schrodinger. `mc/qmc` statistical
  properties. `stochastic/`: hawkes (read, not executed), rough (read, not executed against a reference),
  stylized_facts. `portfolio/study.py`. `backtest/validation` PBO and bootstrap numerics.
- `app/`: analyses_structure, most of analyses_pairs and analyses_portfolio, extras, replay engine internals, uploads,
  saves, server, static JavaScript. Indicators other than RSI were read only (ema, macd, bollinger, atr, adx,
  stochastic, donchian, vwap, obv).
- Heston/Bates calibration convergence on noisy data.
- Packages outside the requested scope.

## Resolution

Each finding below was reproduced by a failing test before the fix unless stated. Tests are in
`tests/test_overhaul_quant.py` (names `test_qntNN_*`).

| ID | Status | Test / note |
|----|--------|-------------|
| QNT-01 | fixed | `test_qnt01_app_kelly_uses_simple_returns` |
| QNT-02 | fixed; keys renamed to `prob_ever_below_start_{20,50}pct`; formula now also right for rf != 0 | `test_qnt02_drawdown_probability_is_labelled_and_right_with_rf` |
| QNT-03 | fixed; `simulate_pair(..., log=)` | `test_qnt03_raw_price_pairs_hedge_is_share_ratio` |
| QNT-04 | fixed; price stays dirty, `accrued_interest` and `clean_price` added | `test_qnt04_off_grid_bond_schedule_and_accrued` |
| QNT-05 | fixed; an explicit too-small `n_terms` raises | `test_qnt05_merton_series_not_truncated` |
| QNT-06 | fixed; warns at a tau bound | `test_qnt06_nelson_siegel_global_fit` |
| QNT-07 | fixed | `test_qnt07_american_zero_vol_is_best_exercise_time` |
| QNT-08 | fixed; default `N=None` doubles until converged, else warns; explicit `N` is unchecked as before | `test_qnt08_*` |
| QNT-09 | fixed: common window after the longest warm-up | `test_qnt09_benchmark_shares_first_tradable_bar` |
| QNT-10 | fixed; raises when not identifiable; `bs.put` now uses the direct formula | `test_qnt10_*` |
| QNT-11 | fixed | `test_qnt11_small_kappa_and_sigma_limits` |
| QNT-12 | fixed; panel quadrature when `quad` is unsure; raises if neither converges (seen for rho near +-1 with large xi and tiny v0) | `test_qnt12_heston_small_xi_and_expiry` |
| QNT-13 | fixed; `converged`, `residual`, `iterations` plus `RuntimeWarning` | `test_qnt13_psor_reports_non_convergence` |
| QNT-14 | fixed | `test_qnt14_*` |
| QNT-15 | fixed; NaN by default, explicit `fill_value`, `valid_mask`. At very short maturity the price-space spline resolves only near-the-money points | `test_qnt15_dupire_never_substitutes`; `test_pillar_quant_deep.py` now passes `fill_value` |
| QNT-16 | fixed | `test_qnt16_svi_fit_is_scale_invariant` |
| QNT-17 | fixed | `test_qnt17_geometric_asian_zero_vol` |
| QNT-18 | fixed | `test_qnt18_barrier_negative_rate_without_rebate` |
| QNT-19 | fixed | `test_qnt19_gap_through_take_profit_fills_at_open` |
| QNT-20 | confirmed and fixed (also in `cdar_portfolio_min`) | `test_qnt20_short_weights_respect_max_weight` |
| QNT-21 | fixed: raises | `test_qnt21_sabr_rejects_non_positive_vol` |
| QNT-22 | confirmed and fixed: CIR curve omitted and stated | `test_qnt22_cir_substitution_is_not_silent` |
| QNT-23 | not fixed: `app/analyses.py` belongs to another workstream. Add the non-converged fit count from `rolling_forecasts` to the back-test table in `a_var_es` | none |

Seen while fixing, not changed: `simlab_quant_v2` Heston lab reports Monte Carlo prices as the characteristic-function
curve when q != 0.
