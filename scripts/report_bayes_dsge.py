"""Report section for HMC/NUTS and the New-Keynesian DSGE. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_bayes_dsge as pb


def _g(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def _validation_rows(val):
    m = val["metrics"]
    order = ["normal_d10", "normal_d100", "corr_gauss_d20", "banana", "funnel_d10", "logistic_d6", "conjugate_hier"]
    rows = []
    for key in order:
        v = m[key]
        chk = v.get("check", {})
        for sk, lab in (("nuts", "NUTS (diag)"), ("nuts_dense", "NUTS (dense)"), ("nuts_centered", "NUTS centered"), ("hmc", "static HMC (dense)"), ("rwm", "adaptive RWM")):
            if sk not in v:
                continue
            a = v[sk]
            c = {"nuts": chk, "nuts_dense": v.get("check_dense", {}), "rwm": v.get("check_rwm", {})}.get(sk, {})
            name = key if not (key == "funnel_d10" and sk == "nuts") else "funnel_d10 (non-centered)"
            if key == "funnel_d10" and sk == "nuts_centered":
                name = "funnel_d10 (centered)"
            rows.append(
                f"| {name} | {lab} | {a['ess_bulk_min']:.0f} | {a['ess_tail_min']:.0f} | {a['rhat_max']:.3f} | {a['n_div']} "
                f"| {a['ess_per_second']:.3g} | {a['ess_per_eval']:.3g} | {_g(c.get('max_abs_z_mean'), 2)} | {_g(c.get('max_rel_err_var'), 2)} |"
            )
    return rows


def _sampler_verdicts(val):
    m = val["metrics"]
    wins, losses = [], []
    for key in ("normal_d10", "normal_d100", "corr_gauss_d20", "banana", "logistic_d6", "conjugate_hier"):
        v = m[key]
        for sk in ("nuts", "nuts_dense"):
            if sk not in v:
                continue
            n, r = v[sk], v["rwm"]
            tag = f"{key}/{sk}"
            s_ratio = n["ess_per_second"] / r["ess_per_second"]
            e_ratio = n["ess_per_eval"] / r["ess_per_eval"]
            (wins if s_ratio > 1 else losses).append(f"{tag}: ESS/s ratio NUTS/RWM = {s_ratio:.2g} (per eval {e_ratio:.2g})")
    return wins, losses


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    lf, val, sbc, sol, rec_sim, sbc_d = (
        load_run(n) for n in ("bayes_leapfrog", "bayes_validation", "bayes_sbc_conjugate", "dsge_solution", "dsge_sim_recovery", "dsge_sbc")
    )
    reals = []
    for n in ("dsge_real_gm", "dsge_real_zlbmask"):
        try:
            reals.append(load_run(n))
        except FileNotFoundError:
            pass
    pb.leapfrog_scaling(lf, fig_dir / "bayes_leapfrog.png")
    pb.nuts_vs_rwm_trace(val, fig_dir / "bayes_nuts_vs_rwm_trace.png")
    pb.ess_comparison(val, fig_dir / "bayes_ess_comparison.png")
    pb.banana_funnel(val, fig_dir / "bayes_banana_funnel.png")
    pb.energy_plot(val, fig_dir / "bayes_energy_plot.png")
    pb.sbc_hist(sbc, fig_dir / "bayes_sbc_conjugate.png")
    pb.determinacy_region(sol, fig_dir / "dsge_determinacy.png")
    pb.recovery_plot(rec_sim, fig_dir / "dsge_sim_recovery.png")
    pb.prior_vs_posterior(rec_sim, fig_dir / "dsge_sim_prior_posterior.png")
    pb.sbc_pooled(sbc_d, fig_dir / "dsge_sbc.png")
    for r in reals:
        tag = r["name"].replace("dsge_real_", "")
        pb.real_data_plot(r, fig_dir / f"dsge_real_{tag}_data.png")
        pb.prior_vs_posterior(r, fig_dir / f"dsge_real_{tag}_prior_posterior.png")
        pb.irf_bands(r, fig_dir / f"dsge_real_{tag}_irf.png")
        pb.ppc_plot(r, fig_dir / f"dsge_real_{tag}_ppc.png")

    L: list[str] = []
    w = L.append
    vm, vc = val["metrics"], val["config"]
    w("## HMC / NUTS from scratch and a small New-Keynesian DSGE\n")
    w(
        "> Sections 1-3 use SIMULATED data only (synthetic). Section 4 estimates the DSGE on REAL US quarterly data "
        "(FRED, pinned by SHA-256); it is a separate record with `synthetic=False`. Economic readings of the DSGE are "
        "model analogies from a three-equation toy; nothing here is a forecast or a claim that the model describes the "
        "economy well. Records: "
        + ", ".join(f"`{r['name']}` `{r['run_id']}`" for r in [lf, val, sbc, sol, rec_sim, sbc_d, *reals])
        + ".\n"
    )

    # ------------------------------------------------------------------ 1 sampler
    w("### 1. Sampler: leapfrog, HMC, NUTS, diagnostics\n")
    w(
        "Own implementation (numpy + jax autodiff): leapfrog integrator, Metropolis-corrected static HMC, NUTS with "
        "**multinomial** trajectory sampling (biased progressive sampling at the top level, generalised no-U-turn criterion "
        "with the extended sub-tree checks; slice sampling is not implemented), dual-averaging step-size adaptation "
        "(Hoffman-Gelman), Stan-style windowed diagonal or dense mass-matrix adaptation, and an adaptive random-walk Metropolis "
        "(RWM) baseline. Diagnostics are also own code: rank-normalised split R-hat, bulk/tail ESS (Geyer initial monotone "
        "sequence), divergence counts, E-BFMI, energy plot.\n"
    )
    lm = lf["metrics"]
    w(
        f"**Integrator checks.** At fixed trajectory length the maximum energy error scales as eps^p with fitted p = "
        f"{lm['loglog_slope']:.2f} (theory 2); forward-then-backward integration with flipped momentum returns to the start "
        f"to {lm['reversibility_max_error']:.1e} (banana target); volume preservation is checked in the test-suite via the "
        "Jacobian determinant of the flow map.\n"
    )
    w("![leapfrog](figures/bayes_leapfrog.png)\n")
    w(
        f"**Validation targets** ({vc['n_chains']} chains; NUTS {vc['nuts_draws']} draws after {vc['nuts_warmup']} warmup). ESS is the "
        "minimum over coordinates of the bulk ESS; ESS/s is per sampling-phase second of single-core Python time; \"eval\" is "
        "one gradient for NUTS/HMC and one log-density evaluation for RWM (a gradient costs more than a log-density, so ESS/eval "
        "flatters NUTS; ESS/s is the fairer end-to-end number, with the caveat that both samplers are Python loops around jitted jax "
        "calls, so per-step Python overhead is part of the cost). `z` = max |z-score| of the posterior mean against the exact mean "
        "(standard error from the ESS); `var err` = max relative error of the variance against exact.\n"
    )
    w("| target | sampler | ESS bulk | ESS tail | R-hat | div | ESS/s | ESS/eval | max z | var err |\n|---|---|---|---|---|---|---|---|---|---|")
    L.extend(_validation_rows(val))
    w("")
    wins, losses = _sampler_verdicts(val)
    w("**Where NUTS wins and where it loses (ESS/s, from the table above).**\n")
    w("- NUTS faster than RWM: " + ("; ".join(wins) if wins else "none") + ".")
    w("- NUTS slower than RWM: " + ("; ".join(losses) if losses else "none") + ".\n")
    cg = vm["corr_gauss_d20"]
    w(
        f"On the 20-d correlated Gaussian the mass-matrix choice dominates: diagonal NUTS needs {cg['nuts']['mean_leapfrog']:.0f} leapfrog steps "
        f"per draw, dense NUTS {cg['nuts_dense']['mean_leapfrog']:.0f}. Static HMC with a trajectory length of 1 (not tuned further) reaches only "
        f"ESS {cg['hmc']['ess_bulk_min']:.0f}: a poorly chosen fixed length is a real failure mode that NUTS avoids. RWM here adapts a full "
        "proposal covariance, which is a strong baseline in low dimension and loses mainly as dimension grows.\n"
    )
    w("![traces](figures/bayes_nuts_vs_rwm_trace.png)\n")
    w("![ESS comparison](figures/bayes_ess_comparison.png)\n")
    ban, fun = vm["banana"], vm["funnel_d10"]
    w(
        f"**Banana and funnel (known pathologies).** Banana: NUTS min bulk ESS {ban['nuts']['ess_bulk_min']:.0f} with {ban['nuts']['n_div']} "
        f"divergences, RWM {ban['rwm']['ess_bulk_min']:.0f}; max relative variance error NUTS {ban['check']['max_rel_err_var']:.2f}, RWM "
        f"{ban['check_rwm']['max_rel_err_var']:.2f} (exact variances 100 and 19). Neal's funnel (d=10): centered parametrisation gives "
        f"{fun['nuts_centered']['n_div']} divergences ({fun['nuts_centered']['pct_div']:.1f}% of draws), E-BFMI "
        f"{fun['nuts_centered']['ebfmi_min']:.2f}, and var(v) = {fun['nuts_centered']['v_var']:.2f} against the exact 9: the sampler "
        f"reports the problem through the low E-BFMI (the number of divergences varies a lot between runs) and is biased in the neck. The non-centered version has {fun['nuts']['n_div']} "
        f"divergences, E-BFMI {fun['nuts']['ebfmi_min']:.2f}, var(v) = {fun['nuts']['v_var']:.2f}. "
        f"Fraction of draws with v < -6 (exact 0.0228): centered {fun['nuts_centered']['frac_v_below_-6']:.4f}, non-centered {fun['nuts']['frac_v_below_-6']:.4f}.\n"
    )
    w("![banana and funnel](figures/bayes_banana_funnel.png)\n")
    w("![energy](figures/bayes_energy_plot.png)\n")
    lg = vm["logistic_d6"]["compare"]
    w(
        f"**Logistic regression (n={vm['logistic_d6']['n']}, d={vm['logistic_d6']['d']}).** NUTS against an independent long RWM run: "
        f"max |mean difference| = {lg['max_abs_mean_diff_nuts_vs_rwm_in_sd']:.2f} posterior sd; against the Laplace approximation "
        f"{lg['max_abs_mean_diff_nuts_vs_laplace_in_sd']:.2f} sd (the Laplace approximation is only approximate, so a small non-zero "
        f"difference is expected); max relative sd difference NUTS/RWM {lg['max_rel_sd_diff_nuts_vs_rwm']:.2f}.\n"
    )
    sm = sbc["metrics"]["per_param"]
    w(
        f"**Simulation-based calibration** (conjugate hierarchical normal, {sbc['config']['n_datasets']} datasets, L={sbc['config']['L']}, "
        f"{sbc['config']['n_bins']} bins): chi-square p-values " + ", ".join(f"{k}: {v['p_value']:.2f}" for k, v in sm.items())
        + "; central 90% coverage " + ", ".join(f"{k}: {v['cover90']:.2f}" for k, v in sm.items())
        + f". Total divergences {sbc['metrics']['total_divergences']}. Uniform ranks are consistent with a correct sampler; with this many "
        "datasets only gross miscalibration is detectable.\n"
    )
    w("![SBC conjugate](figures/bayes_sbc_conjugate.png)\n")

    # ------------------------------------------------------------------ 2 DSGE solution
    sm_, sc = sol["metrics"], sol["config"]
    w("### 2. The DSGE and its solution\n")
    w(
        "Log-linearised three-equation model in quarterly percent units: forward-looking IS curve with demand shock `d`, "
        "New-Keynesian Phillips curve with cost-push shock `s`, and a smoothed Taylor rule with policy shock `m` "
        "(all three AR(1)); beta fixed at 0.99. Solved two ways: Sims' gensys (QZ, with Blanchard-Kahn counting reported as the "
        "existence/uniqueness flags) and a closed-form method of undetermined coefficients in which the endogenous persistence is "
        "the unique stable root of a cubic (written in jax so the likelihood is differentiable, see the module docstring).\n"
    )
    g0, g8 = sm_["determinacy_grids"]["rho_i=0.0"], sm_["determinacy_grids"]["rho_i=0.8"]
    w(
        f"- Over {sc['n_prior_draws']} prior draws every QZ solution is determinate: {sm_['qz_all_determinate']}; largest residual of the "
        f"three model equations along simulated paths: {sm_['max_model_residual']:.1e}.\n"
        f"- Closed-form vs QZ impulse responses, max difference over the same draws: {sm_['max_closed_form_vs_qz_irf_diff']:.1e}; the closed-form "
        f"determinacy test (one stable root of the cubic) and the QZ classification disagree at {g0['closed_form_vs_qz_disagreements']} / "
        f"{g8['closed_form_vs_qz_disagreements']} off-boundary grid points (rho_i = 0 / 0.8).\n"
        f"- No-persistence special case (rho's = 0): the closed form x = (sigma d - phi_pi s - m)/(sigma + phi_x + kappa phi_pi) reproduces the "
        f"solver's impact responses to {sm_['static_case_max_error']:.1e}.\n"
        f"- Taylor-principle boundary kappa(phi_pi - 1) + (1-beta) phi_x = 0: grid classification by QZ disagrees with the analytic condition at "
        f"{g0['mismatches_vs_analytic']} (rho_i=0) and {g8['mismatches_vs_analytic']} (rho_i=0.8) grid points "
        f"({g0['exact_boundary_points_skipped']}/{g8['exact_boundary_points_skipped']} points lie exactly on the boundary, where a root sits on the unit circle, and are excluded). "
        "Interest-rate smoothing does not move the boundary in this specification.\n"
    )
    w("![determinacy](figures/dsge_determinacy.png)\n")
    ir = np.array(sm_["irf"])
    f8 = sm_["fevd"]["8"]
    w(
        "Impact responses at the simulation calibration to one-sd shocks (output gap %, inflation and rate in annualised pp): "
        f"monetary shock: x {ir[0, 0, 2]:+.2f}, pi {ir[0, 1, 2]:+.2f}, i {ir[0, 2, 2]:+.2f} (rate up, output and inflation down); "
        f"demand shock: x {ir[0, 0, 0]:+.2f}, pi {ir[0, 1, 0]:+.2f}, i {ir[0, 2, 0]:+.2f}; "
        f"cost-push shock: x {ir[0, 0, 1]:+.2f}, pi {ir[0, 1, 1]:+.2f}, i {ir[0, 2, 1]:+.2f}. "
        f"Forecast-error variance shares at horizon 8 (rows x, pi, i; columns demand, cost-push, monetary): "
        + "; ".join(f"{v}: " + ", ".join(f"{a:.2f}" for a in row) for v, row in zip(("x", "pi", "i"), f8, strict=True))
        + ".\n"
    )

    # ------------------------------------------------------------------ 3 simulated estimation
    rm, rc = rec_sim["metrics"], rec_sim["config"]
    w("### 3. Bayesian estimation on SIMULATED data\n")
    w(
        f"Data: T={rc['T']} quarters simulated from the model at known parameters; posterior sampled with the NUTS above using jax "
        "autodiff gradients through the closed-form solution and the Kalman filter (exact gradients, no finite differences in the sampler). "
        f"{rc['n_chains']} chains, {rc['warmup']} warmup + {rc['draws']} draws each, dense metric started from the Laplace approximation at the "
        "posterior mode. The prior imposes the Taylor principle (phi_pi = 1 + Gamma), so indeterminacy is excluded by construction; any "
        "parameter draw is therefore determinate and the guard in the posterior is never active in practice.\n"
    )
    sd = rm["sampler"]
    w(
        f"Sampler health: {sd['n_div']} divergences, min E-BFMI {sd['ebfmi_min']:.2f}, mean {sd['mean_leapfrog']:.1f} leapfrog steps/draw, "
        f"{sd['max_depth_hits']} max-depth hits, {sd['grad_evals']} gradient evaluations in {sd['seconds']:.0f}s.\n"
    )
    w("| parameter | prior (mean, sd) | truth | post. mean | 90% interval | truth in 90% | R-hat | ESS bulk | contraction | flag |\n|---|---|---|---|---|---|---|---|---|---|")
    for k in rc["names"]:
        r = rm["params"][k]
        w(
            f"| {k} | {r['prior_kind']} ({r['prior_mean']:g}, {r['prior_sd']:g}) | {r['truth']:.3g} | {r['post_mean']:.3g} | [{r['q05']:.3g}, {r['q95']:.3g}] "
            f"| {'yes' if r['truth_in_90'] else '**no**'} | {r['rhat']:.3f} | {r['ess_bulk']:.0f} | {r['contraction']:.2f} | {'prior-driven' if r['weakly_identified'] else ''} |"
        )
    w("")
    w(
        f"Truth inside the 90% interval for {rm['truth_in_90_count']} of {rm['n_params']} parameters (a single dataset: about 12.6 would be expected "
        "if calibrated, so this is a weak check on its own; the SBC below is the real calibration test). Contraction = 1 - posterior variance / prior variance; "
        "values near 0 mean the data barely move the parameter away from its prior.\n"
    )
    w("![recovery](figures/dsge_sim_recovery.png)\n")
    w("![prior vs posterior (simulated)](figures/dsge_sim_prior_posterior.png)\n")
    idn = rm["identification"]
    w(
        f"**Local identification.** Eigenvalues of the observed information of the log-likelihood (unconstrained coordinates, at the posterior mode): "
        f"smallest {idn['eigenvalues'][0]:.3g}, largest {idn['eigenvalues'][-1]:.3g}, condition number {('undefined (information matrix not positive definite)' if idn['n_nonpositive'] else format(idn['condition_number'], '.3g'))}; "
        f"{idn['n_nonpositive']} non-positive (the log-likelihood alone is flat or locally non-concave along that direction at the mode; the prior is what makes the posterior proper there). The flattest direction loads on "
        + ", ".join(f"{k} ({v:+.2f})" for k, v in idn["smallest"][0]["top_loadings"].items())
        + "; the next flattest on "
        + ", ".join(f"{k} ({v:+.2f})" for k, v in idn["smallest"][1]["top_loadings"].items())
        + ". With only three observables, parameters that enter the solution only through combinations (e.g. the IS slope 1/sigma together with "
        "phi's, or the shock sds with sigma) are weakly separated.\n"
    )
    ps = rm["prior_sensitivity"]
    big = sorted(ps.items(), key=lambda kv: -abs(kv[1]["shift_in_post_sd"]))[:4]
    w(
        "**Prior sensitivity** (alternative prior: every mean moved by +1 prior sd and sd x 1.5; 2 chains): largest shifts of the posterior mean in "
        "units of the baseline posterior sd: " + ", ".join(f"{k} {v['shift_in_post_sd']:+.2f}" for k, v in big)
        + f"; parameters shifting by more than 0.5 posterior sd: {', '.join(k for k, v in ps.items() if abs(v['shift_in_post_sd']) > 0.5) or 'none'}.\n"
    )
    dm = sbc_d["metrics"]
    w(
        f"**Small SBC of the DSGE posterior** ({dm['n_ok']} of {sbc_d['config']['n_datasets']} prior-drawn datasets completed, T={sbc_d['config']['T']}, "
        f"one chain of {sbc_d['config']['warmup']}+{sbc_d['config']['draws']} each, thinned to L={sbc_d['config']['L']}): pooled central 50% / 90% coverage "
        f"{_g(dm['cover50_all'], 3)} / {_g(dm['cover90_all'], 3)} over {dm['n_intervals']} parameter-dataset intervals (nominal 0.5 / 0.9; the intervals are "
        "not independent across parameters within a dataset); pooled rank chi-square p = "
        f"{_g(dm['pooled'].get('p_value'), 2)}; total divergences {dm['total_divergences']}; failed datasets {dm['n_failed']}. "
        "With so few datasets and autocorrelated single-chain draws this can only detect gross miscalibration.\n"
    )
    w("![DSGE SBC](figures/dsge_sbc.png)\n")

    # ------------------------------------------------------------------ 4 real data
    w("### 4. REAL data: US quarterly, DSGE estimated with NUTS\n")
    if not reals:
        w("Real-data records were not produced (data unavailable); nothing is reported here.\n")
    for r in reals:
        c, m = r["config"], r["metrics"]
        tag = r["name"].replace("dsge_real_", "")
        w(f"#### Window `{r['name']}`: {c['window'][0]} to {c['window'][1]} ({c['n_obs']} quarters)\n")
        w(
            f"Series (FRED, latest vintage, pinned): GDP growth = {c['series']['dy']}; inflation = {c['series']['pi']}; policy rate = {c['series']['i']}. "
            f"ZLB treatment: {c['zlb_rule']} ({c['n_missing_rate']} masked quarters). {c['note']}. {c['data_caveat']}. "
            f"{c['n_chains']} chains, {c['warmup']} warmup + {c['draws']} draws; {m['sampler']['n_div']} divergences, min E-BFMI {m['sampler']['ebfmi_min']:.2f}.\n"
        )
        w(f"![data](figures/dsge_real_{tag}_data.png)\n")
        w("| parameter | prior mean (sd) | post. mean | 90% interval | R-hat | ESS bulk | contraction | shift (prior sd) | flag |\n|---|---|---|---|---|---|---|---|---|")
        for k in c["names"]:
            p = m["params"][k]
            w(
                f"| {k} | {p['prior_mean']:g} ({p['prior_sd']:g}) | {p['post_mean']:.3g} | [{p['q05']:.3g}, {p['q95']:.3g}] | {p['rhat']:.3f} "
                f"| {p['ess_bulk']:.0f} | {p['contraction']:.2f} | {p['mean_shift_in_prior_sd']:+.1f} | {'prior-driven or in conflict with the data' if p['weakly_identified'] else ''} |"
            )
        w("")
        w(
            f"**What is and is not identified.** Three observables and {len(m['params'])} parameters (11 structural + 3 means; beta fixed): "
            f"{m['n_weak']} parameters have contraction below 0.3 and should be read as prior-driven: {', '.join(m['weak_params']) or 'none'}. "
            "Contraction below 0.3 is a rule of thumb, not a test. The means (gamma, pi_a, r_a) are pinned by sample averages. Because "
            "GDP growth is modelled as a trend plus the change of a stationary gap, the model forces the sample mean of growth to be "
            "nearly deterministic and rules out low-frequency shifts in trend growth: the tightness of the posterior of gamma is a model "
            "assumption, not information.\n"
        )
        conflict = [f"{k} ({p['mean_shift_in_prior_sd']:+.1f})" for k, p in m["params"].items() if abs(p["mean_shift_in_prior_sd"]) > 2.0]
        w(
            "Posterior mean more than 2 prior sd away from the prior mean (prior-data conflict, shift in prior sd in brackets; the prior was set "
            "before looking at the data and is not tuned): " + (", ".join(conflict) or "none") + ". Negative contraction means the posterior is "
            "wider than the prior.\n"
        )
        w(f"![prior vs posterior](figures/dsge_real_{tag}_prior_posterior.png)\n")
        w(f"![IRF](figures/dsge_real_{tag}_irf.png)\n")
        w(
            "Impulse responses to one-sd shocks with 90% and 68% posterior bands; they inherit the model's structure and the prior-driven parameters, "
            "and the bands do not include model uncertainty.\n"
        )
        ppc = m["ppc"]
        bad = [f"{k} (obs {v['observed']:.2f}, model {v['rep_q05']:.2f} to {v['rep_q95']:.2f})" for k, v in ppc.items() if v["p_two_sided"] < 0.1]
        w(
            f"**Posterior predictive check** ({len(ppc)} statistics, replicated data of the same length and missing pattern): "
            f"{len(bad)} of {len(ppc)} observed statistics fall outside the model's central 90% two-sided predictive range"
            + (": " + "; ".join(bad) if bad else "")
            + ". (With 12 statistics, about one or two exceedances would be expected by chance for a well-specified model; the statistics are strongly dependent.)\n"
        )
        w(f"![PPC](figures/dsge_real_{tag}_ppc.png)\n")
        inn = m["innovations"]
        w(
            "**Whitened one-step prediction errors at the posterior mean** (should be roughly iid unit variance): "
            + "; ".join(f"{k}: sd {v['sd']:.2f}, lag-1 autocorrelation {_g(v['ac1'], 2)} (se about {v['ac1_se']:.2f}), max |e| {v['max_abs']:.1f}" for k, v in inn.items())
            + ". Large autocorrelation or sd far from 1 indicates dynamic misfit that the three AR(1) shocks do not capture.\n"
        )

    # ------------------------------------------------------------------ limits
    w("### Where it does not work / limits\n")
    w(
        "- **Sampler.** NUTS is not uniformly better than a well-adapted random-walk Metropolis: see the table for the targets where RWM wins in ESS/s "
        "(low dimension, near-Gaussian shape, cheap density). The banana shows divergences and weaker ESS; the centered funnel is biased despite "
        "NUTS and is only *flagged* by divergences and E-BFMI. Python loop overhead dominates the wall clock, so ESS/s says little about a compiled implementation. "
        "The multinomial NUTS has been tested against exact answers on the targets above, not against Stan's output.\n"
        "- **Model.** Linearised three-equation model: no zero lower bound, no state dependence, no capital, labour market or indexation, a single "
        "inflation shock labelled cost-push, and a noise-free measurement of three series with three shocks, so every observable is exactly "
        "explained by shocks (no measurement error to absorb misfit). beta is fixed. The output gap is not observed: GDP growth is modelled as "
        "gamma + Delta x, so the estimated gap is the deviation of log GDP from a linear trend and trend breaks are forced into the shocks.\n"
        "- **Identification.** Three observables for 11 structural parameters plus means: several parameters are prior-driven (see contraction flags); "
        "the prior imposes the Taylor principle, so the data cannot say anything about indeterminacy (a known, consequential modelling choice for the pre-1979 "
        "debate, which this exercise does not touch).\n"
        "- **Zero lower bound.** In the longer window the policy-rate observation is skipped in ZLB quarters (shadow-rate interpretation: the model's "
        "rule is assumed to keep operating but is not confronted with data); this is a stated assumption, not a solution to the ZLB problem. The pandemic "
        "quarters and later are outside both windows.\n"
        "- **Data.** Latest-vintage (revised) GDP and CPI, not real-time data; CPI (not the PCE or core deflator) as the inflation measure; quarterly "
        "averages of monthly series; FRED series may be revised again (the pinned hash will then raise an integrity error).\n"
        "- **Statistics.** The DSGE SBC uses few datasets and one autocorrelated chain per dataset: it detects gross miscalibration only. "
        "Prior sensitivity was assessed for one alternative prior on one simulated dataset.\n"
    )
    return L
