"""Report section for the Hawkes / stylized-facts module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_hawkes as ph


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    val, est, sty = (load_run(n) for n in ("hawkes_validation", "hawkes_estimation", "stylized_facts"))
    ph.hawkes_path(val, fig_dir / "hawkes_path.png")
    ph.compensator_qq(val, fig_dir / "hawkes_compensator_qq.png")
    ph.estimator_vs_branching(est, fig_dir / "hawkes_estimator_vs_branching.png")
    ph.estimator_vs_T(est, fig_dir / "hawkes_estimator_vs_T.png")
    ph.stylized_heatmap(sty, fig_dir / "stylized_facts_heatmap.png")

    L: list[str] = []
    w = L.append
    v, vc = val["metrics"], val["config"]
    e, ec = est["metrics"], est["config"]
    s, sc = sty["metrics"], sty["config"]
    p = vc["params"]
    n0 = vc["branching_ratio"]

    w("## Hawkes processes and a stylized-facts checklist\n")
    w(
        "> All data in this section are SIMULATED (synthetic). Hawkes results validate an estimator against known "
        "truth; the stylized-facts table compares MODELS against a checklist. Nothing here is evidence about real "
        "markets, and any economic reading (self-excitation as 'order-flow clustering', etc.) is a model analogy. "
        f"Records: `{val['name']}` `{val['run_id']}`, `{est['name']}` `{est['run_id']}`, `{sty['name']}` `{sty['run_id']}`.\n"
    )

    # ------------------------------------------------------------ Part 1
    w("### Exponential-kernel Hawkes: simulation, exact likelihood, MLE\n")
    w(
        f"Intensity λ(t) = μ + Σ α e^(-β(t-tᵢ)), reference parameters μ={p['mu']}, α={p['alpha']}, β={p['beta']} "
        f"(branching ratio n=α/β={n0:.2f}). Two exact simulators (Ogata thinning; immigrant/offspring cluster "
        "representation), O(N) recursive log-likelihood, bounded Nelder-Mead MLE with Hessian standard errors.\n"
    )
    w("![Hawkes path](figures/hawkes_path.png)\n")
    sim = v["simulators"]
    st = v["stationary"]
    w("**Simulators against closed forms and each other**\n")
    w(
        "| check | thinning | cluster |\n|---|---|---|\n"
        f"| mean count on [0,{vc['sim_window_T']:g}] ({vc['sim_reps']} reps) vs exact {sim['exact_expected_count']:.4g} "
        f"| {sim['per_simulator']['thinning']['count_mean']:.4g} ± {sim['per_simulator']['thinning']['count_se']:.2g} "
        f"(z={sim['per_simulator']['thinning']['z_vs_exact']:+.2f}) "
        f"| {sim['per_simulator']['cluster']['count_mean']:.4g} ± {sim['per_simulator']['cluster']['count_se']:.2g} "
        f"(z={sim['per_simulator']['cluster']['z_vs_exact']:+.2f}) |\n"
        f"| count variance (overdispersion vs Poisson) | {sim['per_simulator']['thinning']['count_var']:.4g} "
        f"| {sim['per_simulator']['cluster']['count_var']:.4g} |\n"
        f"| stationary mean intensity (burn-in {vc['burn_in']:g}) vs μ/(1-n)={st['target']:.4g} "
        f"| {st['per_simulator']['thinning']['mean']:.4g} ± {st['per_simulator']['thinning']['se']:.2g} "
        f"| {st['per_simulator']['cluster']['mean']:.4g} ± {st['per_simulator']['cluster']['se']:.2g} |\n"
    )
    w(
        f"Two-sample KS between simulators: counts per window p={sim['count_ks2_pvalue']:.3g} (discrete data, so the "
        f"asymptotic p-value is conservative); inter-arrival times (n={sim['gap_ks2_n'][0]} vs {sim['gap_ks2_n'][1]}) "
        f"p={sim['gap_ks2_pvalue']:.3g}. No disagreement detected; this is absence of evidence of a difference at these sample sizes.\n"
    )

    cons = e["consistency"]
    Ts = sorted(int(k) for k in cons)
    w("**Estimator consistency in T** (relative RMSE; truth n="
      f"{e['truth']['n']:.2f}; {ec['consistency_reps']} replications per T)\n")
    w("| T | events (approx) | bias n | RMSE n | RMSE μ | RMSE α | RMSE β | mean Hessian SE(n) | non-converged |\n|---|---|---|---|---|---|---|---|---|")
    for T in Ts:
        c = cons[str(T)]
        w(
            f"| {T} | {T * e['truth']['mu'] / (1 - e['truth']['n']):.0f} | {c['n']['bias']:+.3f} | {c['n']['rmse']:.3f} | "
            f"{c['mu']['rmse']:.3f} | {c['alpha']['rmse']:.3f} | {c['beta']['rmse']:.3f} | {c['mean_se_n']:.3f} | {c['not_converged']} |"
        )
    r = np.array([cons[str(T)]["n"]["rmse"] for T in Ts])
    slope = float(np.polyfit(np.log(Ts), np.log(r), 1)[0]) if len(Ts) > 1 else float("nan")
    w(f"\nLog-log slope of RMSE(n) against T: {slope:.2f} (asymptotic theory predicts -0.5).\n")
    w("![MLE consistency](figures/hawkes_estimator_vs_T.png)\n")

    cv = e["coverage"]
    w(f"**Coverage of nominal 95% Wald intervals** (T={ec['coverage_T']:g}, {cv['n']['n_reps']} independent datasets; Wilson 95% interval on the coverage itself)\n")
    w("| parameter | coverage | Wilson interval |\n|---|---|---|")
    for k in ("mu", "alpha", "beta", "n"):
        c = cv[k]
        w(f"| {k} | {c['coverage']:.3f} | [{c['wilson_lo']:.3f}, {c['wilson_hi']:.3f}] |")
    w(
        f"\nEmpirical SD of n̂ over mean reported SE: {cv['SD_over_meanSE_n']:.2f} (1 = SE is calibrated). "
        "Intervals whose Wilson range excludes 0.95 under-cover at this T: the Wald interval is only asymptotically valid.\n"
    )
    bt = e["bootstrap"]
    w(
        f"Parametric-bootstrap check (T={bt['T']:g}, {bt['datasets']} datasets, B={bt['B']} refits each, {bt['failed']} failed refits): "
        f"bootstrap SD of n̂ / Hessian SE averages {bt['mean_ratio_boot_over_hessian_n']:.2f}. "
        "With B this small each ratio is itself noisy (relative error of an SD from B draws about 1/sqrt(2B)); this is an SE consistency check, not a coverage study.\n"
    )

    nc, ncs = e["near_critical"], e["near_critical_short"]
    ns = sorted(nc, key=float)
    w(
        f"**Near-critical regime n→1** (β=1, μ=1-n so the stationary intensity is 1; relaxation time 1/(β(1-n)) grows from "
        f"{1 / (1 - float(ns[0])):.1f} to {1 / (1 - float(ns[-1])):.0f})\n"
    )
    w("| n | T | bias n̂ | SD n̂ | mean SE | coverage n (Wilson) | bias β̂ | SD β̂ | invalid SE |\n|---|---|---|---|---|---|---|---|---|")
    for d, T_ in ((nc, ec["near_critical_T"]), (ncs, ec["near_critical_short_T"])):
        for k in sorted(d, key=float):
            c = d[k]
            cn = c["coverage_n"]
            w(
                f"| {float(k):.2f} | {T_:g} | {c['n']['bias']:+.3f} | {c['n']['sd']:.3f} | {c['mean_se_n']:.3f} | "
                f"{cn['coverage']:.2f} [{max(0.0, cn['wilson_lo']):.2f}, {min(1.0, cn['wilson_hi']):.2f}] | {c['beta']['bias']:+.3f} | {c['beta']['sd']:.3f} | {c['invalid_se']} |"
            )
    w("\n![MLE near criticality](figures/hawkes_estimator_vs_branching.png)\n")
    for d, T_ in ((nc, ec["near_critical_T"]), (ncs, ec["near_critical_short_T"])):
        lo_k, hi_k = sorted(d, key=float)[len(d) // 2], sorted(d, key=float)[-1]
        w(
            f"At T={T_:g}: from n={float(lo_k):.2f} to n={float(hi_k):.2f} the bias of n̂ goes {d[lo_k]['n']['bias']:+.3f} → {d[hi_k]['n']['bias']:+.3f}, "
            f"the empirical SD {d[lo_k]['n']['sd']:.3f} → {d[hi_k]['n']['sd']:.3f}, while the mean reported SE goes {d[lo_k]['mean_se_n']:.3f} → {d[hi_k]['mean_se_n']:.3f} "
            f"(SD/SE = {d[hi_k]['n']['sd'] / d[hi_k]['mean_se_n']:.2f} at n={float(hi_k):.2f}: the Hessian SE understates the spread near criticality). "
            "n̂ is biased DOWNWARD (the process looks less self-excited than it is). Note also the weakly excited end (n=0.2): β̂ is poorly determined "
            "(large SD, occasional invalid SE) because few events have offspring.  \n"
        )
    w("")

    g = v["gof"]
    w(
        f"**Goodness of fit by random time change** (compensated inter-arrival times τᵢ should be i.i.d. Exp(1); "
        f"T={vc['gof_T']:g}, one dataset per case, parameters re-estimated; the KS p-value is conservative when parameters are fitted)\n"
    )
    w("| generating process | events | fitted n̂ | KS p | Ljung-Box(τ) p |\n|---|---|---|---|---|")
    nice = {
        "true_exp_hawkes": "exponential Hawkes (correct model)",
        "lomax_kernel": "Hawkes with Lomax delays (tail index 1.2, scale 0.02), n=0.7",
        "periodic_poisson_P25": "inhomogeneous Poisson, rate 1+0.95 sin(2πt/25)",
    }
    for k, c in g.items():
        w(f"| {nice.get(k, k)} | {c['n_events']} | {c['fit']['n']:.2f} | {c['ks_pvalue']:.3g} | {c['lb_pvalue']:.3g} |")
    w("\n![compensator QQ](figures/hawkes_compensator_qq.png)\n")
    gp = e["gof_power"]
    w(f"**Rejection rates at the 5% level** (T={ec['gof_T']:g}, {ec['gof_reps']} datasets per scenario)\n")
    w("| scenario | KS reject rate [Wilson] | Ljung-Box(τ) reject rate [Wilson] | median KS p |\n|---|---|---|---|")
    for k, c in gp.items():
        a = [max(0.0, x) for x in c["ks_reject_wilson"]]
        b = [max(0.0, x) for x in c["lb_reject_wilson"]]
        w(
            f"| {k} | {c['ks_reject_rate']:.2f} [{a[0]:.2f}, {a[1]:.2f}] | {c['lb_reject_rate']:.2f} [{b[0]:.2f}, {b[1]:.2f}] | {c['median_ks_p']:.3g} |"
        )
    w("")

    # ------------------------------------------------------------ Part 2
    models = list(s["models"])
    facts = s["facts"]
    fn = {
        "heavy_tails": "heavy tails",
        "no_autocorr": "no linear autocorr.",
        "vol_clustering": "volatility clustering",
        "leverage": "leverage",
        "agg_gaussianity": "aggregational Gaussianity",
    }
    w("### Stylized-facts scorecard (model comparison)\n")
    w(
        f"Fact list after Cont (2001), *Empirical properties of asset returns: stylized facts and statistical issues* "
        "(**UNVERIFIED**: cited from memory, not checkable here; no real data were used and none of the facts is claimed "
        "verified on markets). The pass criteria are fixed in the module docstring of `axiom/stochastic/stylized_facts.py` "
        f"before running any model. {sc['seeds_per_model']} independent simulated series of {sc['n_periods']} periods per model; "
        "each cell is the pass rate with a 95% Wilson interval.\n"
    )
    w(
        "Parameters (standard choices, not tuned): "
        f"GBM μ={sc['gbm']['mu']}, σ={sc['gbm']['sigma']}; "
        f"Heston κ={sc['heston']['kappa']}, θ={sc['heston']['theta']}, ξ={sc['heston']['xi']}, ρ={sc['heston']['rho']}, v₀={sc['heston']['v0']} "
        f"(full-truncation Euler, {sc['heston']['substeps']} substeps per period, Δt=1/252); "
        f"rough Bergomi H={sc['rbergomi']['H']}, η={sc['rbergomi']['eta']}, ρ={sc['rbergomi']['rho']}, ξ₀={sc['rbergomi']['xi0']} "
        f"(`axiom.stochastic.rough`, one grid step per period); "
        f"Hawkes counts μ={sc['hawkes']['mu']}, α={sc['hawkes']['alpha']}, β={sc['hawkes']['beta']} (n={sc['hawkes']['alpha'] / sc['hawkes']['beta']:.2f}), "
        f"i.i.d. N(0, {sc['hawkes']['jump_sd']}²) jump per event, bin return = sum of jumps.\n"
    )
    w("![stylized facts](figures/stylized_facts_heatmap.png)\n")
    w("| model | " + " | ".join(fn[f] for f in facts) + " | mean facts passed (of 5) |\n|---|" + "---|" * (len(facts) + 1))
    for m in models:
        c = s["models"][m]
        cells = [f"{c['facts'][f]['rate']:.0%} [{c['facts'][f]['wilson_lo']:.0%}, {c['facts'][f]['wilson_hi']:.0%}]" for f in facts]
        w(f"| {m} | " + " | ".join(cells) + f" | {c['mean_facts_passed']:.2f} |")
    w("\nMeasured statistics (mean over seeds):\n")
    w(
        "| model | excess kurtosis | Hill α̂ (k=5%) | classical LB pass | ACF\\|r\\| lag 1 / lag 20 | power-law γ̂ (lags 1-50) "
        "| mean corr(r_t, r²_{t+k}), k=1..5 | kurtosis h=1 / 5 / 20 |\n|---|---|---|---|---|---|---|---|"
    )
    for m in models:
        t = s["models"][m]["stats"]
        w(
            f"| {m} | {t['excess_kurtosis_mean']:.2f} | {t['hill_alpha_mean']:.2f} | {t['classical_lb_pass_rate']:.0%} | "
            f"{t['acf_abs_lag1_mean']:.3f} / {t['acf_abs_lag20_mean']:.3f} | {_f(t['powerlaw_gamma_mean'])} | "
            f"{t['leverage_mean_corr']:+.3f} | {t['kurt_h1']:.2f} / {t['kurt_h5']:.2f} / {t['kurt_h20']:.2f} |"
        )
    w("")
    rates = {m: {f: s["models"][m]["facts"][f]["rate"] for f in facts} for m in models}
    w("**Reading the table (all statements are about these simulated models and these criteria):**\n")
    gk = [m for m in models if m.startswith("GBM")][0]
    w(
        f"- The Gaussian random walk is the negative control. Its pass rates for heavy tails, volatility clustering, leverage and aggregational Gaussianity are "
        f"{rates[gk]['heavy_tails']:.0%}, {rates[gk]['vol_clustering']:.0%}, {rates[gk]['leverage']:.0%}, {rates[gk]['agg_gaussianity']:.0%} "
        f"(false-positive rates), while 'no linear autocorrelation' passes {rates[gk]['no_autocorr']:.0%} (true null; ~95% expected). The tests therefore have power against a model that lacks these features.\n"
        "- 'Fail' on aggregational Gaussianity means 'does not exhibit the phenomenon': the criterion requires a non-Gaussian h=1 kurtosis to start with, so models without heavy tails cannot pass.\n"
        "- The classical Ljung-Box column shows why the robust version gates the first fact: for models with volatility clustering the classical test rejects far more often than 5% although returns are martingale differences by construction.\n"
        "- Per-series pass rates below 100% for a model that has the feature are mostly finite-sample noise (series length "
        f"{sc['n_periods']}, kurtosis and tail estimators are noisy), not a property of the model; the Wilson intervals show how much.\n"
        "- Hawkes-driven counts have clustering and heavy tails by construction but no leverage (symmetric jumps independent of intensity); "
        "its measured volatility-clustering pass rate is reported as is, it is low because |r| autocorrelation of a sum of few symmetric jumps is weak at this "
        "parameterisation (a design choice; not tuned).\n"
        "- Heston and rough Bergomi with ρ<0 produce negative corr(r_t, r²_{t+k}) by construction through ρ; rough Bergomi's variance has far larger dispersion "
        "(kurtosis and Hill α̂ are more extreme than Heston) at the chosen η, which is a consequence of the chosen parameters, not a model ranking.\n"
    )

    # ------------------------------------------------------------ limits
    w("### Where this does not work / limits\n")
    w(
        "- **Everything is simulated.** Hawkes fits are checked on data generated by the fitted family; real event data add non-stationarity, "
        "discretisation/ties, intraday seasonality and multiple event types, none of which are modelled. "
        "The stylized-facts table compares simulators to a checklist and says nothing about which model fits markets.\n"
        "- **Estimation.** Wald coverage is asymptotic (see the coverage table, which shows under-coverage at the chosen T); near n→1 relaxation times grow and the window "
        "contains fewer effective relaxation times, so n and β become poorly determined (compare the T-short rows in the near-critical table). "
        "The numerical Hessian can fail to be positive definite; such fits are flagged (invalid SE counts) rather than hidden. "
        "The Nelder-Mead MLE is restricted to n<1 (logit bound), so a truly critical or explosive process cannot be fitted.\n"
        "- **Goodness of fit has limited power and is conservative.** Parameters are estimated on the same data, so nominal KS p-values are too large (the null reject rates above are below 5%). "
        "Slow deterministic modulation of a Poisson rate can be mimicked by a self-exciting fit and passes the KS test (and, at long periods, the Ljung-Box test too); "
        "a heavy-tailed kernel is only rejected with enough data or a sufficiently heavy tail. A non-rejection is not evidence of correctness.\n"
        "- **Kernel family.** Only the exponential kernel (Markov, O(N)) is implemented; power-law kernels need O(N²) likelihoods and are not covered. Univariate only, no marks.\n"
        "- **Stylized facts.** Criteria are binary thresholds with stated statistical rationale but still choices (e.g. 5% Hill threshold, Hill cut-off 4.5, 80% of lags); "
        "Hill on non-power-law tails is biased (Gaussian gives about 6 at this rule, per the GBM row). The power-law decay exponent is reported but not gated because "
        "exponentially decaying ACFs (Heston) also yield a fitted γ̂. Series are short (about 4 years daily) to keep the rough Bergomi Cholesky tractable. "
        "The first draft gated 'no autocorrelation' on the classical Ljung-Box; it was replaced by the heteroskedasticity-robust version after seeing its size distortion on clustered series (disclosed; both are tabulated). "
        "Heston and rough Bergomi use Euler/left-point discretisations (O(Δt) bias) and physical drift μ=0, with no calibration to anything.\n"
    )
    return L


if __name__ == "__main__":
    out = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
    print("\n".join(build(out)))
