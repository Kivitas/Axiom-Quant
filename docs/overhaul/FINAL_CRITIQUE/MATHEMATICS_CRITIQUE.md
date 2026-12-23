# Mathematics critique (independent audit of HEAD 1e203b4, base 1ea729a)

Status: VERIFIED = reproduced by running the code; HYPOTHESIS = not fully reproduced or depends on a reference recalled from memory.
Paths are relative to the repo root. No source file was changed.

## Findings

### CM-01 HIGH VERIFIED - HAR-RV app default forecasts ~0.28x the true variance
`axiom/econometrics/vol_multivariate.py:92-94`; app defaults `log_space=True`, `input_kind="price"`, `rv = r*r` (`axiom/app/analyses_quant_v2.py:199,208,223`, params 470-471).
Run: iid r ~ N(0, 0.01^2), n=5000: `next_forecast / 1e-4` = 0.292 (seed 0), 0.271 (seed 1); `log_space=False`: 0.875, 1.004. With 5% zero returns (n=500) the ratio is 0.062.
Derivation: ln r^2 = ln s^2 + ln z^2 and E ln z^2 = -(gamma + ln 2) = -1.2704, so exp(E ln r^2) = 0.281 s^2. Zeros become ln(1e-12) and pull it further down. Expected: a variance forecast near s^2.
The output key `next_forecast_variance_space` presents it as a variance; QLIKE is computed on the same median-type scale.
Fix: Duan smearing, `exp(mu) * mean(exp(resid))`, for forecast and fitted values; refuse or floor zero returns sensibly; or default to `log_space=False` for the squared-return proxy.

### CM-02 HIGH VERIFIED - Sun-Abraham returns nonsense when every unit is eventually treated
`axiom/econometrics/causal.py:257-340` (library only; not imported by the app).
Run: cohorts g=4 and g=7, no never-treated units, true effect 2.0 for e>=0 and 0 before. Output by event time: {-6: 2.21, -5: 1.27, -4: 1.44, -3: 0.75, -2: 0.33, 0: 1.8, 1: 1.86, 2: 1.48, 3: 1.68, 4: 0.95, 5: 0.97, 6: 1.04}, se about 0.01-0.03, no error.
Expected: 0 for e<0, 2 for e>=0, or a refusal. Without a control cohort the interacted dummies are collinear with the time effects; `inv` of the near-singular matrix succeeds.
Fix: require never-treated units (or use the last-treated cohort as control and drop its treated periods); check `matrix_rank`.

### CM-03 MEDIUM VERIFIED - Callaway-Sant'Anna "not_yet_treated" uses the treated cohort as its own control
`axiom/econometrics/causal.py:197` (library only).
Run: 20 units with g=6 and y=t, 20 never treated, T=10. Pre-period ATT: never_treated = 1.0 each; not_yet_treated = 0.5 each.
Expected 1.0 (the controls must be units other than cohort g). For t<g, `G_u > max(t, base)` includes G_u == g, so half the "controls" are treated units.
Fix: `ctrl_mask = ~np.isfinite(G_u) | ((G_u > ...) & (G_u != g))`.

### CM-04 MEDIUM VERIFIED - McCrary test size is far from nominal
`axiom/econometrics/causal.py:550-596` (library only).
Run: N(0,1) running variable, cutoff 0, no manipulation; rejection rate at 5%: n=200/20 bins 42.5%, n=200/40 bins 65%, n=1000 11%, n=10000 3%, n=100000 1.5%.
Causes: empty bins enter as ln(1e-12) (line 567); one global linear fit to the log density on each side, with no local bandwidth. README line 71 mentions the linear histogram regression but not the size.
Fix: McCrary (2008) local linear smoothing with bandwidth on the histogram counts (no log of empty bins); add a size test.

### CM-05 MEDIUM VERIFIED - Johansen app over-rejects for data without drift, with no caveat
`axiom/econometrics/cointegration.py:134`; `axiom/app/analyses_quant_v2.py:87-136`.
Run: independent driftless random walks, det_order=0, share with rank>0 at nominal 5%: 11% (n=2, T=500), 23.8% (n=5, T=60).
Expected about 5%. The Osterwald-Lenum case-3 values assume drifting data; `analyses_pairs.johansen`'s own docstring says so, so the two app analyses can disagree on the same data.
Fix: simulate critical values for the fitted n and T (as analyses_pairs does) or print the assumption and the small-sample size next to the result.

### CM-06 LOW VERIFIED - Engle-Granger uses asymptotic critical values from T=30
`axiom/econometrics/cointegration.py:23,42`; shown as "Engle-Granger Cross-Check" in the app.
Run: 9.0% rejection at nominal 5% under the null, T=30. The N=2 5% value is -3.3377; statsmodels' finite-sample value at T=100 is -3.3985. The ADF statistic itself matches statsmodels.
Fix: use the MacKinnon response surface in T.

### CM-07 LOW VERIFIED - KPSS "rejects stationarity" for a constant series; ADF fails with "math domain error"
`axiom/econometrics/unitroot.py:111,211-227`.
Run: kpss(constant) gives stat 2.72, p=5e-5, reject_5pct=True (rounding noise in the residuals). adf(constant) raises `math domain error`; pp(constant) raises a clear error.
Fix: reject zero-variance (relative to scale) input in all three with one message.

### CM-08 LOW VERIFIED - Model Confidence Set p-values stop being sequential
`axiom/econometrics/diagnostics_panel.py:419-424`.
Run: four equal-loss models give p_values {0: 0.712, 1: 1.0, 2: 1.0, 3: 1.0}.
Hansen-Lunde-Nason MCS p-values are the running maximum over the elimination sequence continued to one model; only the last model gets 1. The included set at alpha is unaffected.
Fix: keep eliminating and recording after the first non-rejection; fix `included` at that point.

### CM-09 LOW VERIFIED - KRD input compounding does not match the displayed duration
`axiom/app/simlab_quant_v2.py:89`.
Run: face 100, coupon 5%, 10y, ytm 4.5% semiannual: sum of KRDs 8.0309, displayed modified duration 7.8587.
`key_rate_durations` expects a continuously compounded zero curve; the semiannual ytm is passed as if it were one, so it prices a different bond.
Fix: pass `freq*log1p(ytm/freq)`; the KRD sum then equals the Macaulay duration (label it so).

### CM-10 LOW VERIFIED - "Early-exercise premium" mixes tree and closed form
`axiom/app/simlab_quant_v2.py:33-52`.
Run: call, S=K=100, r=5%, sigma=20%, T=1, q=0: premium -0.00999 at 200 steps, +0.0087 at 201. Expected exactly 0 (never optimal to exercise).
Fix: always subtract the CRR European value from the same tree (already done when q != 0).

### CM-11 LOW VERIFIED numerics, HYPOTHESIS on the reference - LW 2020 null-space eigenvalue (p>n)
`axiom/rmt/spectral.py:267-270`.
The code uses d0 = 1/((c-1) mean(1/lambda)) but cites LW 2020 Eq. 3.8. The authors' analytical formula, as recalled, uses the smoothed H~f(0) (bandwidth h). Run (code vs recalled formula): n=60,p=120: 0.973 vs 0.904; n=30,p=60: 0.934 vs 0.822; n=100,p=500: 0.998 vs 0.949.
The code's value is closer to the truth (1) on identity-covariance data, so this is a documentation or fidelity issue, not a demonstrated accuracy loss. Fix: check against the authors' code, then implement it or drop "exact".

### CM-12 LOW HYPOTHESIS (design) - GRS in the app has no excess-return handling
`axiom/app/analyses_quant_v2.py:151-190`.
GRS requires excess returns. The panel is used as given; no risk-free input exists and the result text has no warning. With the default `price` input, factor columns that are already returns (e.g. French factors) would be differenced as prices. Fix: state both requirements in the output, or add rf and per-column input kinds.

## Checked and found correct (no finding)
- ADF (n/c/ct) statistics equal statsmodels to ~1e-14; PP equals arch to 1e-12; EG statistic equals statsmodels coint.
- Heston `call_price` vs an independent little-trap Lewis integral: 9 extreme parameter sets x 3 strikes, no difference above 1e-6.
- `bs.implied_vol` and app IV round trips: only underflowed (truly zero time value) cases are refused.
- `risk_parity`: 2000 random budgeted cases (n up to 29, ridge 1e-8), worst contribution error 2.3e-8; near +/-0.999999 correlation correct.
- All nine strategy rules: prefix-invariant at four cut points (no look-ahead in signals).
- Hansen J with hc1/hac after 2SLS: rejection 4-6% at nominal 5% in one heteroskedastic design.
- By reading only: bond schedule/accrued/convexity, fractional Kelly and ever-below probability, VAR/IRF/FEVD, SVAR-IV, local projections/Newey-West, GRS/Fama-MacBeth/Shanken, panel SEs, IV/GMM, DCC vectorised filter, Almgren-Chriss, Avellaneda-Stoikov/MFG, MP/TW/BBP, pairs simulator accounting, ruin/Kelly simulators, option-payoff simulator, frontier, Black-Litterman, reverse stress, tail-dependence/Gumbel, ES contributions, ACF/ARCH-LM/robust portmanteau, drawdowns, microstructure.

## Not checked
- Numerically: COS/SVI/Dupire, Vasicek/CIR/Nelson-Siegel, American PDE/BAW, Asian, SABR, jumps, GARCH-VaR/regime vectorisation against the old loops, VECM estimates.
- Not opened or only partly: lob, mc, quantum, games, statphys, signatures, tda, geometry, gauge, bayes, forecasting, macro, decide, formal; several app modules (some vol-chain analyses, indicators, extras).
- README and docs/RESULTS.md numbers were not regenerated; only searched for claims related to the findings. UI text was checked only where read for the items above.

## Resolution

Tests: `tests/test_overhaul_critique_math.py` (on a HEAD export all fail except the McCrary size cases at n=1000/10000).

| ID | Verdict | Change |
|---|---|---|
| CM-01 | confirmed | Log-HAR uses Duan smearing for forecast and QLIKE (target = ln of h-average RV); non-positive RV raises with `log_space=True`; app default is now `log_space=False`, with a warning if the linear forecast is not positive. |
| CM-02 | confirmed | `sun_abraham` raises without never-treated units and on a rank-deficient design. |
| CM-03 | confirmed | Own cohort excluded from not-yet-treated controls. |
| CM-04 | confirmed | McCrary (2008) local linear estimator with rule-of-thumb bandwidth. Null rejection (1000 draws, N(0,1), nominal 5%): 4.5-5.3% at n=200, 4.7% n=1000, 5.9% n=10000, 6% n=100000 (200 draws). No undersmoothing; other densities not measured. |
| CM-05 | confirmed | App (det_order=0) adds a drift-invariant Monte Carlo trace test simulated at the sample size and lag order, uses it for the automatic VECM rank, and states the assumptions. Measured rejection (300 draws, 1 lag): 6.7% (n=5, T=60), 4.0% (n=2, T=500). Osterwald-Lenum table and library `johansen_test` unchanged; det_order=-1 and max-eigenvalue have the caveat only. |
| CM-06 | confirmed | MacKinnon (2010) response surface at T-1. |
| CM-07 | confirmed | ADF, KPSS, PP refuse constant input with one message. |
| CM-08 | confirmed | Elimination continues to one model; included set fixed at first non-rejection. |
| CM-09 | confirmed | ytm converted to continuous compounding; text says KRDs sum to Macaulay duration. |
| CM-10 | confirmed | Premium uses the same CRR tree for both legs. |
| CM-11 | open, comment only | The authors' code could not be retrieved (HTTP 503/404), so numerics are unchanged; the comment now says the p>n null eigenvalue is the unsmoothed h->0 limit and not claimed exact. |
| CM-12 | design choice, caveat added | Output states the excess-return and `input_kind` requirements. No rf input added. |
