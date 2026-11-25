"""Report section for gaugeqft.  Every number is read from recorded JSON runs (p7gq_*)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_gaugeqft as pg


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    hs, fx, se, lp, dy = (load_run(n) for n in ("p7gq_holonomy_sim", "p7gq_fx_real", "p7gq_qft_series", "p7gq_qft_loop", "p7gq_qft_dynamic"))
    pg.holonomy_sim(hs, fig_dir / "gaugeqft_holonomy_sim.png")
    pg.fx_residuals(fx, fig_dir / "gaugeqft_fx_residuals.png")
    pg.fx_timing(fx, fig_dir / "gaugeqft_fx_timing.png")
    pg.qft_series(se, fig_dir / "gaugeqft_qft_series.png")
    pg.qft_loop(lp, fig_dir / "gaugeqft_qft_loop.png")
    pg.qft_dynamic(dy, fig_dir / "gaugeqft_qft_dynamic.png")
    L: list[str] = []
    w = L.append
    h, f, s, o, d = hs["metrics"], fx["metrics"], se["metrics"], lp["metrics"], dy["metrics"]
    w("## Gauge-theory holonomy and a Feynman-diagram expansion (analogies)\n")
    w("> Two physics *analogies*, each validated against known answers first. Nothing here is evidence about trading profits; "
      "the FX record compares two independently published quote sets and reports a residual, it does not claim an arbitrage.\n")
    w("| record | synthetic | run id | code version |\n|---|---|---|---|")
    for r in (hs, fx, se, lp, dy):
        w(f"| {r['name']} | {r['provenance']['synthetic']} | `{r['run_id']}` | `{r['code_version'][:12]}` |")

    w("\n### 1. Holonomy of the log exchange-rate connection (simulated, known truth)\n")
    w("Edge variable `A[a,b] = log S_ab` (units of b per a, antisymmetric). Triangle holonomy `H(a,b,c) = A_ab + A_bc + A_ca = log(S_ab S_bc S_ca)`. "
      "No-arbitrage rates are pure gauge (`A_ab = phi_a - phi_b`) so `H = 0` by telescoping and is invariant under change of numeraire.\n")
    w(f"- Pure-gauge rates ({h['n_currencies']} currencies, {h['n_times']} times, {h['n_triangles']} triangles): max |H| = {h['pure_gauge_max_abs_H']:.2e} "
      f"(float64 rounding; |phi| up to {h['max_abs_phi']:.2f}).")
    for i in h["injected"]:
        w(f"- Injected curvature kappa = {i['kappa']:g} on triangle {tuple(i['triangle'])}: recovered mean {i['recovered_on_target_mean']:.15f}; "
          f"max error over all triangles vs exact prediction {i['max_abs_error_all_triangles_vs_prediction']:.1e}; "
          f"{i['n_triangles_nonflat']} triangles share the perturbed edge and carry +-kappa, all others are flat.")
    w(f"- Hodge split on the complete graph: `sum_tri H^2 / (n sum_edges C^2)` = {h['hodge_energy_ratio']:.12f} (identity, expected 1).")
    w("- iid log-quote noise sigma per edge gives std(H) = sqrt(3) sigma:\n")
    w("| sigma | measured std(H) | sqrt(3) sigma | s.e. |\n|---|---|---|---|")
    for r in h["noise"]:
        w(f"| {r['sigma_edge']:.0e} | {r['std_H']:.4e} | {r['predicted_sqrt3_sigma']:.4e} | {r['se_of_std']:.1e} |")
    w("\n![holonomy simulated](figures/gaugeqft_holonomy_sim.png)\n")

    w("### 2. Real FX data: is there any independent triangle at all?\n")
    w("**FRED's daily exchange rates (Federal Reserve H.10) are all quoted against the US dollar, one value per currency per day (noon, New York "
      "-- stated from memory, UNVERIFIED here).** Any EUR/JPY, GBP/CHF, ... cross built from FRED is *derived* from two USD legs, so its triangle holonomy is "
      "zero by construction. We computed it anyway: ")
    for x, v in f["fred_only_holonomy"].items():
        w(f"EUR-USD-{x} ({v['n_days']} days): max |H| = {v['max_abs_H']:.1e}; ")
    w("i.e. exactly zero, which says nothing about markets.\n")
    w(f"The only independent cross quotes reachable through `axiom.data` are the ECB euro reference rates (pinned via `store.fetch` as "
      f"`ecb_exr_daily_usd_jpy_gbp_chf_cad.csv` from the ECB Data Portal; the file's own title reads \"{f['ecb_title'].split(',')[0]}, ... {f['ecb_title'].split(',')[-1].strip()}\"). "
      f"NOTE: the older `eurofxref-hist.csv` URL returned a file in this environment that stops in 2010 and contains placeholder rows, so it was NOT used or pinned.\n")
    w("Triangle EUR -> USD (FRED DEXUSEU) -> X (FRED USD leg) -> EUR (ECB EUR/X): the residual is `log(FRED-derived EUR/X) - log(ECB EUR/X)`. "
      "Calendar-date inner join, missing observations dropped, never filled. Descriptive only: nothing is fitted or forecast (no leakage).\n")
    w("| X | days | window | mean (bp) +- s.e. | rms (bp) | p50 / p99 / max |abs| (bp) | rounding-only rms (bp) | rms / rounding | rms / daily vol | corr(resid, next ECB ret) | corr(resid, prev ECB ret) | yearly rms vs vol corr |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x, v in f["ecb_vs_fred"].items():
        q = v["abs_quantiles_bp"]
        w(f"| {x} | {v['n_days']} | {v['first']} .. {v['last']} | {v['mean_bp']:.2f} +- {v['se_mean_bp']:.2f} | {v['rms_bp']:.1f} | "
          f"{q['p50']:.1f} / {q['p99']:.1f} / {q['max']:.0f} | {v['rounding_only_rms_bp']:.2f} | {v['rms_over_rounding']:.0f} | {v['rms_over_daily_vol']:.2f} | "
          f"{v['corr_resid_next_ecb_return']:.2f} | {v['corr_resid_prev_ecb_return']:.2f} | {v['corr_yearly_rms_resid_vs_vol']:.2f} |")
    e = next(iter(f["ecb_vs_fred"].values()))
    w(f"\nThe same EUR/USD pair published by both sources (FRED DEXUSEU vs ECB) differs by rms {e['eurusd_fred_vs_ecb_rms_bp']:.1f} bp on its own, "
      "so most of every residual is the EUR/USD leg, not the cross.\n")
    w("![fx residuals](figures/gaugeqft_fx_residuals.png)\n")
    w("**Explanation, with what was measured.** (i) *Rounding* is not it: it predicts under 0.5 bp (published decimals read from the raw files: "
      f"ECB {f['ecb_decimals']}, FRED {f['fred_decimals']}), the residual is "
      f"{min(v['rms_over_rounding'] for v in f['ecb_vs_fred'].values()):.0f} to {max(v['rms_over_rounding'] for v in f['ecb_vs_fred'].values()):.0f} times larger. (ii) *Non-synchronous fixing*: the ECB file's own title says 2.15 pm CET; "
      "H.10 is noon New York (UNVERIFIED, from memory), i.e. a gap of a few hours. If that is the cause, the residual is the EUR/X return over that gap, so it should "
      "correlate with the NEXT ECB close-to-close return (which contains the interval) and not with the previous one, scale with volatility, and be serially "
      f"uncorrelated. Measured: corr with next return {min(v['corr_resid_next_ecb_return'] for v in f['ecb_vs_fred'].values()):.2f} to "
      f"{max(v['corr_resid_next_ecb_return'] for v in f['ecb_vs_fred'].values()):.2f}, with previous return "
      f"{min(v['corr_resid_prev_ecb_return'] for v in f['ecb_vs_fred'].values()):.2f} to {max(v['corr_resid_prev_ecb_return'] for v in f['ecb_vs_fred'].values()):.2f}, "
      f"lag-1 autocorrelation {min(v['lag1_autocorr'] for v in f['ecb_vs_fred'].values()):.2f} to {max(v['lag1_autocorr'] for v in f['ecb_vs_fred'].values()):.2f}, "
      "yearly rms tracks yearly volatility at correlation "
      f"{min(v['corr_yearly_rms_resid_vs_vol'] for v in f['ecb_vs_fred'].values()):.2f} to {max(v['corr_yearly_rms_resid_vs_vol'] for v in f['ecb_vs_fred'].values()):.2f}. All four signatures are what timing predicts (they do not prove it: other causes with the same signature, such as differing fixing methodology, cannot be excluded). A naive guess that variance is uniform over 24 h predicts "
      f"rms/daily-vol and corr(next) both about {f['timing_model_expected_corr_next']:.2f}; the measured rms/vol is {min(v['rms_over_daily_vol'] for v in f['ecb_vs_fred'].values()):.2f} "
      f"to {max(v['rms_over_daily_vol'] for v in f['ecb_vs_fred'].values()):.2f}, larger, as expected if FX variance concentrates in London/New York hours (not measured here). "
      f"Means: largest |mean|/s.e. is {max(abs(v['mean_bp']) / v['se_mean_bp'] for v in f['ecb_vs_fred'].values()):.1f} (naive s.e., ignores serial structure); not investigated further.\n")
    w("![fx timing](figures/gaugeqft_fx_timing.png)\n")
    w(f"**What this is not.** The residual (rms {min(v['rms_bp'] for v in f['ecb_vs_fred'].values()):.0f} to {max(v['rms_bp'] for v in f['ecb_vs_fred'].values()):.0f} bp; |residual| > 5 bp on {100 * min(v['frac_abs_gt_5bp'] for v in f['ecb_vs_fred'].values()):.0f} to {100 * max(v['frac_abs_gt_5bp'] for v in f['ecb_vs_fred'].values()):.0f}% of days) is far larger than any plausible spread, but the two numbers are not "
      "simultaneous, executable prices: they are single daily fixings at different clock times. Nothing here is a tradable opportunity; with bid/ask "
      "spreads, latency and a few hours of price movement, no arbitrage is implied or claimed. The null result for the gauge picture on this data: "
      "once timing is accounted for, nothing is left to interpret as curvature, and the data cannot distinguish a flat connection from a small one below the timing noise.\n")

    w("### 3. Feynman-diagram expansion of a toy nonlinear impact model (simulated, exact truth)\n")
    w("Model (analogy: nonlinear transient impact with order-flow noise): `dx = (h - m x - lam x^3) dt + sqrt(2D) dW`, stationary `p ~ exp(-V/D)`, "
      "`V = m x^2/2 + lam x^4/4 - h x`. `lam = 0` is the linear (OU / exponential-propagator) model with `G0 = D/m`. D plays hbar, lam the coupling, h a source. "
      "Truth: trapezoid quadrature of the stationary law, the spectrum of the Fokker-Planck operator, and Euler-Maruyama Monte Carlo.\n")
    w("**(a) Coupling expansion, h = 0, `g = lam G0/m`.** Exact rational coefficients from Gaussian (Wick) moments: "
      f"`<x^2>/G0 = {' '.join(('+' if float(c) > 0 else '-') + ' ' + str(abs(int(__import__('fractions').Fraction(c)))) + (' g^' + str(i) if i > 1 else (' g' if i == 1 else '')) for i, c in enumerate(s['coef_x2'][:6]))} ...` "
      "Order 0 = tree (bare propagator); order 1 = one-loop tadpole (coefficient -3); order 2 enumerated by brute-force Wick contraction "
      f"({s['wick_order2']['n_connected_pairings']} connected pairings, coefficient {s['wick_order2']['coefficient']:.0f}): "
      + ", ".join(f"{k} contributes {v:.0f}" for k, v in s["wick_order2"]["class_contrib"].items()) + ".\n")
    w("| g | exact <x^2>/G0 | optimal truncation order | best truncation error | error at K = " + str(s["K"]) + " | Pade [6/6] err | Pade [10/10] err |\n|---|---|---|---|---|---|---|")
    for r in s["rows"]:
        w(f"| {r['g']:g} | {r['exact']:.6f} | {r['optimal_order']} | {r['min_err']:.2e} | {r['abs_err'][-1]:.1e} | {r['pade_abs_err']['6/6']:.1e} | {r['pade_abs_err']['10/10']:.1e} |")
    w(f"\n**Where it fails.** The series is asymptotic with zero radius of convergence (Dyson-type): |c_(k+1)/c_k| grows by {s['abs_ratio_slope_per_order']:.2f} per order (measured), "
      "i.e. factorial coefficient growth. The best achievable accuracy is set by the smallest term, and the optimal order falls from "
      f"{s['rows'][0]['optimal_order']} at g = {s['rows'][0]['g']:g} to {s['rows'][-1]['optimal_order']} at g = {s['rows'][-1]['g']:g}; beyond it adding diagrams makes the error worse (K = {s['K']} error up to {max(r['abs_err'][-1] for r in s['rows']):.0e}). Pade resummation (exact rational arithmetic) recovers accuracy well "
      "beyond that (see table), which is evidence of Borel summability for this quartic model, not a general guarantee.\n")
    w("![series](figures/gaugeqft_qft_series.png)\n")
    w("**(b) Loop (small-noise) expansion with a source** (m = 1, lam = 1, h = 0.5). Tree = the real stable root of `m x + lam x^3 = h` (all tree diagrams summed); "
      f"one loop = `-D V'''/(2 V''^2)` = {o['one_loop_coeff']:.4f} D. Measured error slopes in D: tree {o['slope_tree_err']:.2f} (expected 1), tree + one loop "
      f"{o['slope_one_loop_err']:.2f} (expected 2). Monte Carlo check of the exact mean at D = {o['mc_check']['D']}: MC {o['mc_check']['mc_mean']:.4f} +- {o['mc_check']['mc_se']:.4f} (s.e.) vs "
      f"quadrature {o['mc_check']['exact_mean']:.4f} (Euler bias O(dt) included in the difference).\n")
    w("| m | V'' at tree | D lam / V''^1.5 | exact | tree | tree + one loop |\n|---|---|---|---|---|---|")
    for r in o["breakdown"]["rows"]:
        w(f"| {r['m']:g} | {r['Vpp_at_tree']:.3f} | {r['loop_parameter_D_over_Vpp_3_2']:.2f} | {r['exact']:.4f} | {r['tree']:.4f} | {r['one_loop']:.4f} |")
    w("\nAs the restoring rate m falls (V'' small, loop parameter O(1)) the one-loop term over-corrects and is worse than tree (m <= 0.5 here); for small m the saddle approximation "
      "itself is invalid (negative m would be a double well with symmetry breaking, not attempted).\n")
    w("![loop](figures/gaugeqft_qft_loop.png)\n")
    w("**(c) Dynamics.** First order: `C(t) = G0 e^{-m t}[1 - 3 g (1 + m t)]` (the tadpole is a mass shift). Max-over-t error vs the spectral truth: "
      + ", ".join(f"lam={r['lam']:g}: {r['max_err_first']:.1e} (tree {r['max_err_zeroth']:.1e})" for r in d["scan"])
      + f". Log-log slope of the first-order error over the four smallest lam: {d['slope_first_order_error']:.2f} (expected 2); at lam = 0.2 first order is no better than tree. "
      f"Monte Carlo ({d['show']['mc_paths']} paths, dt = {d['show']['mc_dt']}, lam = {d['show']['lam']:g}): max |MC - exact| / s.e. = {max(abs(a - b) / c for a, b, c in zip(d['show']['mc'], d['show']['mc_exact'], d['show']['mc_se'])):.1f} over {len(d['show']['mc'])} lags.\n")
    w("![dynamic](figures/gaugeqft_qft_dynamic.png)\n")
    w("### Limits\n")
    w("- Holonomy: the simulated validation is exact by construction (telescoping sums); it validates the code, not the economic picture. The real-data residual is "
      "timing/rounding between two daily fixings, not curvature. No bid/ask or intraday data were available through `axiom.data`, so transaction-cost thresholds are not computed.\n"
      "- Only 4 triangles (all through EUR and USD) and daily fixings; H.10 timing is UNVERIFIED (from memory). The ECB hist.csv URL was found corrupted in this environment and not used.\n"
      "- The Feynman toy is one degree of freedom with an exactly solvable stationary law; the loop expansion would be needed only where no exact solution exists. The market reading "
      "(x as a transient impact deviation, lam as concavity/convexity of the restoring force) is an analogy; no real order-flow data were fitted. The expansion adds nothing over "
      "quadrature here beyond closed-form insight and a demonstration of where perturbation theory fails.\n")
    return L
