"""Report section for the statespace module (Kalman / GARCH / Markov switching / unit roots).
Every number is read from recorded JSON runs (benchmarks/results/statespace_*.json)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_statespace as ps

NAMES = (
    "statespace_kalman_validation", "statespace_kalman_recovery", "statespace_garch_validation", "statespace_garch_recovery",
    "statespace_ms_validation", "statespace_ms_recovery", "statespace_unitroot",
    "statespace_real_garch", "statespace_real_msgdp", "statespace_real_uc", "statespace_real_unitroot",
)  # fmt: skip


def _g(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    if abs(x) == float("inf"):
        return "inf"
    return f"{x:.{nd}g}"


def _pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    kv, kr, gv, gr, mv, mr, ur, rg, rm, ru, rr = (load_run(n) for n in NAMES)
    ps.kalman_states(kv, fig_dir / "statespace_kalman_states.png")
    ps.kalman_recovery(kr, fig_dir / "statespace_kalman_recovery.png")
    ps.garch_recovery(gr, fig_dir / "statespace_garch_recovery.png")
    ps.garch_nic(rg, fig_dir / "statespace_garch_nic.png")
    ps.garch_vol(rg, fig_dir / "statespace_garch_vol.png")
    ps.garch_oos(rg, fig_dir / "statespace_garch_oos.png")
    ps.ms_probabilities(rm, fig_dir / "statespace_ms_nber.png")
    ps.ms_accuracy_vs_separation(mr, fig_dir / "statespace_ms_accuracy.png")
    ps.uc_gap(ru, fig_dir / "statespace_uc_gap.png")
    ps.unitroot_size_power(ur, fig_dir / "statespace_unitroot_size_power.png")

    L: list[str] = []
    w = L.append
    k, g, m, u = kv["metrics"], gv["metrics"], mv["metrics"], ur["metrics"]

    # cross-check list (label, value) used for both the table and the bar chart
    cc = [
        ("Kalman local level (NaNs): loglik", k["local_level_nan"]["loglik_absdiff"]),
        ("Kalman local level: smoothed state", k["local_level_nan"]["smoothed_state_maxabs"]),
        ("Kalman local level: smoothed variance", k["local_level_nan"]["smoothed_var_maxabs"]),
        ("Kalman local level: forecast mean", k["local_level_nan"]["forecast_mean_maxabs"]),
        ("Kalman AR(1)+noise: loglik", k["ar1_plus_noise"]["loglik_absdiff"]),
        ("Kalman ARMA(1,1): loglik", k["arma11"]["loglik_absdiff"]),
        ("Kalman local linear trend (2 diffuse): loglik", k["local_linear_trend"]["loglik_absdiff"]),
        ("Kalman local linear trend: smoothed slope", k["local_linear_trend"]["smoothed_slope_maxabs"]),
        ("Hamilton filter 2 regimes: loglik", m["two_regime_fixed_params"]["loglik_absdiff"]),
        ("Kim smoother 2 regimes: probabilities", m["two_regime_fixed_params"]["smoothed_prob_maxabs"]),
        ("Hamilton filter 3 regimes: loglik", m["three_regime"]["loglik_absdiff"]),
        ("ADF statistic", u["crosscheck"]["adf_stat"]),
        ("KPSS statistic", u["crosscheck"]["kpss_stat"]),
        ("Phillips-Perron statistic (arch)", u["crosscheck"]["pp_stat"]),
    ]  # fmt: skip
    for key, v in g["crosscheck"].items():
        cc.append((f"{key}: loglik vs arch", abs(v["loglik_diff_own_minus_arch"])))
    ps.crosscheck_bars([(a, b, kv) for a, b in cc], fig_dir / "statespace_crosscheck.png")

    w("## State space, GARCH, regime switching and unit roots (Phase 3: econometrics)\n")
    w(
        "> Sections 1-4 use SIMULATED data with known truth (records `statespace_kalman_*`, `statespace_garch_*`, `statespace_ms_*`, "
        "`statespace_unitroot`; synthetic=True). Section 5 uses REAL public data through `axiom.data` only (records `statespace_real_*`, "
        "synthetic=False, pinned SHA-256 hashes in the record provenance). All estimators are implemented from scratch in numpy/scipy; "
        "statsmodels and arch appear only as independent cross-checks. Economic readings are descriptive, not claims of causal or "
        "predictive value.\n"
    )
    w(
        "Records: " + ", ".join(f"`{r['name']}` `{r['run_id']}`" for r in (kv, kr, gv, gr, mv, mr, ur, rg, rm, ru, rr)) + ".\n"
    )

    # ---------------------------------------------------------------- 1 Kalman
    w("### 1. Linear Gaussian state space: Kalman filter, smoothers, MLE\n")
    w(
        "Time-varying system matrices, missing observations (the update is skipped, nothing is filled), large-variance diffuse "
        f"initialisation (kappa = {_g(k['local_level_nan']['kappa'])}; the first n_diffuse observed points are dropped from the likelihood), "
        "Durbin-Koopman inversion-free and classical RTS smoothers, h-step forecasts with intervals, and the Durbin-Koopman "
        "mean-correction simulation smoother.\n"
    )
    w("![Kalman states](figures/statespace_kalman_states.png)\n")
    w("**Own implementation vs statsmodels at identical parameters** (largest absolute difference)\n")
    w("| quantity | max abs difference |\n|---|---|")
    for lab, v in cc:
        w(f"| {lab} | {v:.2e} |")
    w("")
    w("![cross-check](figures/statespace_crosscheck.png)\n")
    a = k["local_level_nan"]
    w(
        f"The diffuse prior is a *large-variance approximation* to statsmodels' exact diffuse filter: agreement is O(1/kappa); the measured "
        f"loglik difference is {a['loglik_absdiff']:.1e}. The RTS smoother on the diffuse prior differs from the Durbin-Koopman one by "
        f"{a['rts_diffuse_maxabs']:.1e} (it needs a pseudo-inverse of a covariance with a 1e6 entry), while on a proper prior the two agree to "
        f"{a['dk_vs_rts_maxabs_nondiffuse']:.1e}. ARMA(1,1) MLE: own loglik minus statsmodels = {k['arma11']['mle_loglik_diff_own_minus_sm']:.2e}.\n"
    )
    wh, fcv, ss = k["innovation_whiteness"], k["forecast_coverage"], k["simulation_smoother"]
    w(
        f"**Diagnostics.** Under the true AR(1)+noise model the Ljung-Box(10) test on standardised innovations rejects in {_pct(wh['size_true_model'])} "
        f"of {wh['reps']} replications (nominal 5%, Wilson 95% [{_pct(wh['size_true_wilson95'][0])}, {_pct(wh['size_true_wilson95'][1])}]); "
        f"fitting a random-walk-plus-noise model to the same data is rejected in {_pct(wh['rejection_misspecified_local_level'])}. "
        "True-parameter 95% forecast intervals cover "
        + ", ".join(f"h={h}: {_pct(c)}" for h, c in fcv["coverage"].items())
        + f" ({fcv['reps']} replications). Simulation smoother ({ss['n_draws']} draws): rms z-score of the draw mean against the smoothed mean "
        f"{ss['mean_z_rms']:.2f} (ideal 1), mean ratio of draw variance to smoothed variance {ss['var_ratio_mean']:.3f}.\n"
    )
    w("**Parameter recovery by exact MLE** (bias, RMSE and Wald-interval coverage over replications; delta-method SEs)\n")
    w("| model | T | param | truth | bias (± MC se) | RMSE | 95% coverage | fit failures / Hessian not PD |\n|---|---|---|---|---|---|---|---|")
    for mname, mm in kr["metrics"].items():
        for T, row in sorted(mm["by_T"].items(), key=lambda kv_: int(kv_[0])):
            for pn, pv in row["params"].items():
                w(
                    f"| {mname} | {T} | {pn} | {_g(mm['truth'][pn])} | {pv['bias']:+.3f} ± {pv['bias_se']:.3f} | {pv['rmse']:.3f} | "
                    f"{_pct(pv['coverage95'])} | {row['fit_failures']} / {row['hessian_not_pd']} |"
                )
    w("")
    w("![Kalman recovery](figures/statespace_kalman_recovery.png)\n")

    # ---------------------------------------------------------------- 2 GARCH
    w("### 2. GARCH, GJR-GARCH and EGARCH (Gaussian and Student-t), quasi-ML with sandwich standard errors\n")
    w("**Simulated data: own fit vs the `arch` package** (same data, robust SEs)\n")
    w("| model | n | loglik own | loglik arch | diff | max param diff / arch SE | max rel. diff robust SE | persistence |\n|---|---|---|---|---|---|---|---|")
    for key, v in g["crosscheck"].items():
        w(
            f"| {key} | {v['n']} | {v['loglik_own']:.3f} | {v['loglik_arch']:.3f} | {v['loglik_diff_own_minus_arch']:+.4f} | "
            f"{v['param_max_diff_in_se']:.3f} | {v['robust_se_maxrel_diff']:.3f} | {v['persistence_own']:.4f} |"
        )
    w("")
    w(
        "Small log-likelihood differences come from the pre-sample (backcast) convention: arch computes its backcast from residuals at its own "
        "starting values, we use the residuals at the evaluated parameters; the parameters agree to a small fraction of a standard error.\n"
    )
    w("**Model-implied unconditional variance vs long simulation, and closed-form multi-step forecasts vs Monte Carlo**\n")
    w("| model | formula E[sigma2] | simulated mean (batch-means se) | z | max rel. diff closed-form vs MC forecast (h=1..20) |\n|---|---|---|---|---|")
    for key, v in g["formulas"].items():
        fcr = g["forecast_closed_vs_mc"].get(key, {}).get("max_rel_diff")
        w(f"| {key} | {v['uncond_var_formula']:.4g} | {v['sim_mean_sigma2']:.4g} ({v['sim_mean_se_batch']:.2g}) | {v['z']:+.2f} | {_g(fcr)} |")
    w("")
    e = g["egarch_t_infinite_variance"]
    w(
        f"EGARCH with Student-t innovations has no finite unconditional variance (E exp(s|z|) diverges for heavy tails): the module returns "
        f"`inf` ({e['uncond_var']}); one-step forecasts remain finite and are what the out-of-sample comparison uses.\n"
    )
    w("**Parameter recovery and coverage of sandwich-SE Wald intervals**\n")
    w("| model | T | param | bias (± MC se) | RMSE | coverage | boundary / SE unavailable |\n|---|---|---|---|---|---|---|")
    for mname, mm in gr["metrics"]["by_model"].items():
        for T, row in sorted(mm["by_T"].items(), key=lambda kv_: int(kv_[0])):
            for pn, pv in row["params"].items():
                if pn == "mu":
                    continue
                w(
                    f"| {mname} | {T} | {pn} (truth {_g(mm['truth'][pn])}) | {pv['bias']:+.4f} ± {pv['bias_se']:.4f} | {pv['rmse']:.4f} | "
                    f"{_pct(pv['coverage95_robust'])} | {row['boundary_solutions']} / {row['reps'] - row['se_available']} |"
                )
    w("")
    w("![GARCH recovery](figures/statespace_garch_recovery.png)\n")
    nl = gr["metrics"]["iid_gaussian_null"]
    w(
        f"**GARCH fitted to iid Gaussian data** (T={nl['T']}, {nl['reps']} replications): alpha-hat has median {nl['alpha_hat_median']:.3f}, "
        f"95th percentile {nl['alpha_hat_q95']:.3f}, max {nl['alpha_hat_max']:.3f}; {_pct(nl['share_alpha_below_0p02'])} of fits give alpha < 0.02. "
        f"Wald |t|>1.96 one-sided rejection of alpha=0: {_pct(nl['share_robust_t_gt_1p96'])}; the LR statistic against constant variance exceeds the "
        f"chi-square(2) 5% value 5.99 in {_pct(nl['lr_gt_5p99_share'])} of fits (alpha = 0 is a boundary and beta is unidentified under the null, "
        "so standard asymptotics do not apply; the median beta-hat is "
        f"{nl['beta_hat_median']:.2f}, i.e. arbitrary).\n"
    )

    # ---- real data GARCH
    rgm, rgc = rg["metrics"], rg["config"]
    w("#### 2b. REAL DATA: US equity-market excess return (Kenneth French daily Mkt-RF)\n")
    samples_txt = ", ".join("%s (%s to %s, n=%d)" % (k_, v["start"], v["end"], v["n"]) for k_, v in rgc["samples"].items())
    w(
        f"Data: Fama-French daily `Mkt-RF` (percent), samples {samples_txt}; "
        f"latest pinned file, retrieved {', '.join(rgc['retrieved_utc'].values())}. In-sample fits use the whole sample (descriptive). "
        f"Out-of-sample: expanding-window re-estimation every {list(rgm['oos'].values())[0]['refit_every_days']} trading days from {rgc['oos_start']}; "
        "the proxy for the latent variance is the squared daily excess return (noisy, so absolute losses are dominated by proxy noise; "
        "differences between models are what is informative). QLIKE is used because it is robust to proxy noise in the sense of Patton (2011) "
        "(literature result, UNVERIFIED here).\n"
    )
    for sname, s_ in rgm["in_sample"].items():
        w(f"**In-sample, training sample {sname} (n={s_['n']})**\n")
        w("| model | loglik | AIC | BIC | alpha (SE) | gamma (SE) | beta (SE) | nu (SE) | persistence | uncond. vol (ann. %) | LB(20) p of z^2 |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for mk, mv_ in s_["models"].items():
            p_, se_ = mv_["params"], mv_["se_robust"]

            def cell(nm, p_=p_, se_=se_):
                return f"{p_[nm]:.4f} ({_g(se_[nm], 2)})" if nm in p_ else "-"

            w(
                f"| {mk} | {mv_['loglik']:.1f} | {mv_['aic']:.1f} | {mv_['bic']:.1f} | {cell('alpha')} | {cell('gamma')} | {cell('beta')} | {cell('nu')} | "
                f"{mv_['persistence']:.4f} | {_g(mv_['uncond_vol_annualised_pct'], 3)} | {mv_['ljung_box_sq_std_resid_p_lag20']:.3f} |"
            )
        w("")
        best_aic = min(s_["models"], key=lambda q: s_["models"][q]["aic"])
        best_bic = min(s_["models"], key=lambda q: s_["models"][q]["bic"])
        lev = {q: s_["models"][q]["t_stats_robust"]["gamma"] for q in ("gjr-t", "egarch-t") if q in s_["models"]}
        w(
            f"Lowest AIC: {best_aic}; lowest BIC: {best_bic}. Leverage parameter t-statistics (robust SE): "
            + ", ".join(f"{q}: {_g(v, 3)}" for q, v in lev.items())
            + " (gamma > 0 in GJR and gamma < 0 in EGARCH mean negative shocks raise next-day variance more than positive ones).\n"
        )
    w("**Cross-check against `arch` on the real post-1990 sample**\n")
    w("| fit | loglik own | loglik arch | diff | max param diff / arch SE | max rel. diff robust SE |\n|---|---|---|---|---|---|")
    for key, v in rgm["arch_crosscheck"].items():
        w(f"| {key} | {v['loglik_own']:.3f} | {v['loglik_arch']:.3f} | {v['diff']:+.4f} | {v['param_max_diff_in_arch_se']:.3f} | {v['max_rel_diff_robust_se']:.3f} |")
    w("")
    w("![vol](figures/statespace_garch_vol.png)\n")
    w("![NIC](figures/statespace_garch_nic.png)\n")
    for sname, o in rgm["oos"].items():
        w(f"**Out-of-sample one-day variance forecasts, training sample {sname}, {o['start']} to {o['end']} (n={o['n_oos']}, {o['n_refits']} re-estimations)**\n")
        w("| forecast | mean QLIKE | mean MSE (x1e3) | mean forecast / mean proxy | DM vs GARCH-t: QLIKE (p) | DM vs GARCH-t: MSE (p) | DM vs EWMA: QLIKE (p) |\n|---|---|---|---|---|---|---|")
        for mk, mm in o["models"].items():
            def dm(ref, mk=mk, o=o):
                r = o["dm_vs"][ref].get(mk)
                return "-" if r is None else f"{r['qlike']['dm']:+.2f} ({r['qlike']['p']:.3f})"

            r2 = o["dm_vs"]["garch-t"].get(mk)
            mse_c = "-" if r2 is None else f"{r2['mse']['dm']:+.2f} ({r2['mse']['p']:.3f})"
            w(f"| {mk} | {mm['qlike']:.4f} | {1e3 * mm['mse']:.3f} | {mm['mean_forecast_over_mean_proxy']:.3f} | {dm('garch-t')} | {mse_c} | {dm('ewma-0.94')} |")
        w("")
        w("A negative DM statistic means the row model has the lower loss than the reference (Bartlett long-run variance, normal p-values; "
          "squared returns are a noisy proxy, so power is limited and the tests are not corrected for the number of comparisons).\n")
        if o.get("crisis"):
            w("| crisis window | n | " + " | ".join(o["models"]) + " |\n|---|---|" + "---|" * len(o["models"]))
            for cn, cv in o["crisis"].items():
                w(f"| {cn} (QLIKE) | {cv['n']} | " + " | ".join(f"{cv[mk]['qlike']:.3f}" for mk in o["models"]) + " |")
            w("")
    w("![OOS](figures/statespace_garch_oos.png)\n")

    # ---------------------------------------------------------------- 3 Markov switching
    w("### 3. Hamilton Markov-switching models\n")
    w(
        "Two- and three-regime Gaussian models for the mean and/or variance; scaled Hamilton filter, Kim smoother, Viterbi, EM (multiple "
        "starts screened by short runs) and direct MLE on an unconstrained parametrisation; regimes are ordered by mean (or by variance when only "
        "the variance switches) to remove label switching.\n"
    )
    t2, mle, lab, t3 = m["two_regime_fixed_params"], m["two_regime_mle"], m["label_switching"], m["three_regime"]
    w(
        f"**Validation.** Two-regime log-likelihood at the true parameters differs from statsmodels' MarkovRegression by {t2['loglik_absdiff']:.1e} "
        f"(filtered probabilities {t2['filtered_prob_maxabs']:.1e}, smoothed {t2['smoothed_prob_maxabs']:.1e}); three regimes {t3['loglik_absdiff']:.1e}; "
        f"variance-only {m['variance_only']['absdiff']:.1e}. MLE log-likelihood: own {mle['loglik_own_mle']:.4f}, statsmodels (10 random starts) "
        f"{mle['loglik_statsmodels_fit']:.4f} (own minus statsmodels = {mle['own_minus_statsmodels']:+.1e}). Label switching: relabelling the true parameters changes the "
        f"likelihood by {lab['absdiff']:.1e} (invariant), the fit is ordered (mu ascending: {lab['fit_mu_ordered_ascending']}). "
        f"Accuracy against the simulated state path at the true parameters: Viterbi {_pct(t2['viterbi_accuracy'])}, smoothed {_pct(t2['smoothed_accuracy'])}, "
        f"filtered {_pct(t2['filtered_accuracy'])}. Expected durations (estimate vs truth): {', '.join(f'{a_:.1f} vs {b_:.1f}' for a_, b_ in zip(mle['expected_duration_own'], mle['expected_duration_true'], strict=True))} periods. "
        f"Three-regime data: AIC of K=2 vs K=3 fit = {t3['aic_k2_vs_k3_on_3regime_data'][0]:.1f} vs {t3['aic_k2_vs_k3_on_3regime_data'][1]:.1f}; "
        f"accuracy with estimated parameters (best relabelling) {_pct(t3['accuracy_estimated_params_best_perm'])} vs {_pct(t3['viterbi_accuracy_true_params'])} Viterbi at true parameters.\n"
    )
    w("**Failure mode: weakly separated regimes** (T = %d, %d replications per cell, simulated state path as ground truth)\n" % (mr["config"]["T"], mr["metrics"]["config_table"]["reps"]))
    w("| separation d=Δμ/σ | accuracy, estimated (± sd) | accuracy, oracle parameters | always-majority baseline | Δμ bias (RMSE) | variance-floor hits | log-lik gap to true params |\n|---|---|---|---|---|---|---|")
    for r_ in mr["metrics"]["mean_switching"]:
        w(
            f"| {r_['separation']} | {_pct(r_['acc_estimated'])} (± {_pct(r_['acc_estimated_sd'])}) | {_pct(r_['acc_oracle_params'])} | {_pct(r_['acc_majority_baseline'])} | "
            f"{r_['mu_gap_bias']:+.2f} ({r_['mu_gap_rmse']:.2f}) | {r_['var_floor_hits']} | {r_['ll_estimated_minus_true_params_mean']:+.2f} |"
        )
    w("")
    w("| variance ratio | accuracy, estimated | accuracy, oracle | majority baseline |\n|---|---|---|---|")
    for r_ in mr["metrics"]["variance_switching"]:
        w(f"| {r_['variance_ratio']} | {_pct(r_['acc_estimated'])} | {_pct(r_['acc_oracle_params'])} | {_pct(r_['acc_majority_baseline'])} |")
    w("")
    t3r = mr["metrics"]["three_regime"]
    w(f"Three well-separated mean regimes (T={t3r['T']}, {t3r['reps']} replications): mean accuracy {_pct(t3r['acc_mean'])} (min {_pct(t3r['acc_min'])}), ordering correct in {t3r['ordered_ok']}/{t3r['reps']} fits.\n")
    w("![MS accuracy](figures/statespace_ms_accuracy.png)\n")

    # ---- real data MS
    mgm = rm["metrics"]
    w("#### 3b. REAL DATA: recession probabilities vs the NBER indicator (FRED GDPC1, INDPRO, USREC)\n")
    w(
        f"Quarterly real GDP growth (400 x log difference, {mgm['gdp']['start']} to {mgm['gdp']['end']}, n={mgm['gdp']['n']}) and monthly industrial "
        f"production growth ({mgm['indpro']['start']} to {mgm['indpro']['end']}, n={mgm['indpro']['n']}); latest vintage (not real time), retrieved "
        f"{', '.join(rm['config']['retrieved_utc'].values())}. The NBER quarter flag is 1 when at least 2 of the 3 months are flagged in USREC. "
        "**NBER business-cycle dates are announced with a lag of many months after the fact and are themselves a judgement, not ground truth; "
        "this comparison is out-of-model and descriptive.** Parameters are estimated on the full sample, so even the filtered probabilities are not a "
        "real-time record. Regime 0 is the lowest-mean regime. AUC is the ROC area of P(regime 0) against the NBER flag.\n"
    )
    w("| series (window) | model | log-lik | BIC | μ regimes | durations (periods) | AUC smoothed | AUC filtered | AUC smoothed, highest-index regime (post hoc) | NBER episodes detected (filtered>0.5) | median lag (periods) | false-alarm periods |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sk_ in ("gdp", "indpro", "gdp_full", "indpro_full"):
        for mk, mm in mgm[sk_]["models"].items():
            tf = mm["timing_filtered"]
            w(
                f"| {sk_} ({mgm[sk_]['start'][:4]}-{mgm[sk_]['end'][:4]}) | {mk} | {mm['loglik']:.1f} | {mm['bic']:.1f} | {', '.join(f'{x:.2f}' for x in mm['mu'])} | {', '.join(f'{x:.1f}' for x in mm['durations'])} | "
                f"{mm['auc_smoothed']:.3f} | {mm['auc_filtered']:.3f} | {mm['auc_smoothed_highest_index_regime']:.3f} | {tf['episodes_detected']}/{tf['n_episodes']} | {_g(tf['median_lag'])} | {tf['false_alarm_periods_outside_pm1']} |"
            )
    w("")
    w(
        f"Average NBER episode length in the sample: {mgm['gdp']['nber_mean_episode_length_periods']:.1f} quarters (GDP calendar), "
        f"{mgm['indpro']['nber_mean_episode_length_periods']:.1f} months (monthly calendar); compare with the fitted expected durations of the low-mean regime above. "
        "Variance-switching models partly learn the Great Moderation (a volatility-era split), not recessions, which is why the mean-switching specification is shown first.\n"
    )
    w("![MS NBER](figures/statespace_ms_nber.png)\n")

    # ---- real data UC
    umm = ru["metrics"]
    w("### 4b. REAL DATA: trend-cycle decomposition of log real GDP (unobserved components) vs CBO potential\n")
    w(
        f"Model: log GDP x 100 = local linear trend (level and slope shocks, diffuse) + stationary AR(2) cycle; exact Gaussian MLE with multiple starts "
        f"(FRED GDPC1, {umm['start']} to {umm['end']}, n={umm['n']}); CBO-style gap = 100 ln(GDPC1/GDPPOT) over the {umm['cbo_gap_available']} quarters where GDPPOT is available "
        "(GDPPOT beyond the last GDP quarter is a projection and is not used). Latest vintages of both series; CBO's estimate is itself revised and not the truth.\n"
    )
    w("| model | log-lik | BIC | cycle period (q) | AR root modulus | corr smoothed gap vs CBO | corr filtered vs CBO | corr (Δgap) | RMSE vs CBO | sd own / sd CBO | mean gap in NBER recessions (own / CBO) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, mm in umm["models"].items():
        w(
            f"| {nm} | {mm['loglik']:.1f} | {mm['bic']:.1f} | {_g(mm['cycle_period_quarters'])} | {mm['cycle_ar_root_modulus']:.3f} | {mm['corr_smoothed_gap_vs_cbo']:.3f} | "
            f"{mm['corr_filtered_gap_vs_cbo']:.3f} | {mm['corr_gap_diff_vs_cbo_diff']:.3f} | {mm['rmse_gap_vs_cbo']:.2f} | {mm['sd_gap_own']:.2f} / {mm['sd_gap_cbo']:.2f} | {mm['mean_smoothed_gap_in_nber']:.2f} / {mm['mean_cbo_gap_in_nber']:.2f} |"
        )
    hp = umm["hp_filter_lambda1600"]
    w(f"\nHP filter (lambda=1600) baseline: correlation with the CBO gap {hp['corr_gap_vs_cbo']:.3f}, RMSE {hp['rmse_gap_vs_cbo']:.2f}. ")
    first = next(iter(umm["models"].values()))
    w("Parameters (first model): " + ", ".join(f"{k_}={_g(v_)} (se {_g(first['se'][k_], 2)})" for k_, v_ in first["params"].items()) + ".\n")
    w("![UC gap](figures/statespace_uc_gap.png)\n")

    # ---------------------------------------------------------------- 5 unit roots
    w("### 5. Unit-root and stationarity tests (ADF with lag selection, KPSS, Phillips-Perron)\n")
    cck = u["crosscheck"]
    w(
        f"Own ADF (AIC lag selection on a common sample), KPSS and PP agree with statsmodels / arch to {cck['adf_stat']:.1e}, {cck['kpss_stat']:.1e}, {cck['pp_stat']:.1e} "
        f"in the statistic over {ur['metrics']['crosscheck_n_series']} series-specifications ({cck['lag_mismatch']} lag-selection mismatches). "
        "Critical values and p-values come from an own Monte-Carlo null law (random walk with N(0,1) steps for ADF/PP, iid noise with the same lag rule for KPSS) rather than "
        f"published tables: the ADF 5% value differs from statsmodels' MacKinnon value by at most {cck['adf_crit5']:.3f} (Monte-Carlo error with {ur['config']['null_simulation_draws']} draws) and "
        f"p-values by at most {cck['pval_adf']:.3f}. KPSS Monte-Carlo critical values at T=2000: level {u['kpss_crit_mc_T2000']['c']['5%']:.3f}, trend {u['kpss_crit_mc_T2000']['ct']['5%']:.3f} "
        f"(asymptotic literature values {u['kpss_crit_literature_UNVERIFIED']['c']['5%']} and {u['kpss_crit_literature_UNVERIFIED']['ct']['5%']}, UNVERIFIED here).\n"
    )
    w("**Size and power by simulation (5% level)**\n")
    w("| T | DGP | H0 true for | ADF reject (Wilson) | PP reject | KPSS reject | mean ADF lag |\n|---|---|---|---|---|---|---|")
    for r_ in u["size_power"]:
        h0 = "ADF/PP" if r_["adf_null_true"] else "KPSS"
        w(
            f"| {r_['T']} | {r_['dgp']} ({r_['regression']}) | {h0} | {_pct(r_['adf_reject_rate'])} [{_pct(r_['adf_wilson'][0], 0)}, {_pct(r_['adf_wilson'][1], 0)}] | "
            f"{_pct(r_['pp_reject_rate'])} | {_pct(r_['kpss_reject_rate'])} [{_pct(r_['kpss_wilson'][0], 0)}, {_pct(r_['kpss_wilson'][1], 0)}] | {r_['adf_mean_lag']:.1f} |"
        )
    w("")
    w("![size power](figures/statespace_unitroot_size_power.png)\n")
    rum = rr["metrics"]["rows"]
    w("#### 5b. REAL DATA: ADF / KPSS / PP on macro-financial series\n")
    w(
        f"Latest pinned vintages (retrieved {', '.join(sorted(set(rr['config']['retrieved_utc'].values())))}); daily series with holidays/missing days dropped (not filled). "
        "ADF H0 = unit root, KPSS H0 = stationary; deterministic terms as shown (c = constant, ct = constant + trend); 5% level.\n"
    )
    w("| series | det | sample (n) | ADF stat (lag), p | PP stat, p | KPSS stat, p | reading |\n|---|---|---|---|---|---|---|")
    for r_ in rum:
        w(
            f"| {r_['series']} | {r_['regression']} | {r_['start']} to {r_['end']} ({r_['n']}) | {r_['adf_stat']:.2f} ({r_['adf_lag']}), {r_['adf_p']:.3f} | "
            f"{r_['pp_stat']:.2f}, {r_['pp_p']:.3f} | {r_['kpss_stat']:.3f}, {r_['kpss_p']:.3f} | {r_['verdict']} |"
        )
    w("")
    nd = sum(1 for r_ in rum if r_["verdict"].startswith("DISAGREE"))
    w(f"{nd} of {len(rum)} series produce conflicting or inconclusive evidence between ADF and KPSS; this is expected for highly persistent but mean-reverting series (low ADF power), series with structural breaks (rates, spreads) and conditionally heteroskedastic series (VIX, spreads).\n")

    # ---------------------------------------------------------------- limits
    w("### Where it does not work / limits\n")
    w(
        "* **QMLE vs exact ML.** GARCH estimates are quasi-ML: with the Gaussian likelihood the estimator stays consistent under non-normal innovations "
        "but is inefficient, and the sandwich SE (not the inverse Hessian) is the right one; with the t-likelihood a wrong innovation law biases the "
        "variance-scale parameters. Near the boundary (alpha = 0, as for iid data) and for nu <= 4 (infinite fourth moment) Wald intervals and the sandwich are unreliable. "
        "The pre-sample variance (backcast) is a convention that matters for short samples. EGARCH-t has infinite unconditional variance and infinite multi-step variance forecasts.\n"
        "* **Local optima and multiple starts.** The GARCH, Markov-switching and UC likelihoods are multimodal or nearly flat in places; we use several starts "
        "(EM screening for regimes, grid for GARCH, three for UC) which reduces but cannot exclude a missed global optimum. "
        "A regime variance can collapse onto a few points (guarded by a variance floor, hits are reported).\n"
        "* **Label switching.** The likelihood is invariant to relabelling regimes; we fix it by ordering (by mean, or by variance for variance-only models), which can fail when regimes' means "
        "are close or cross between samples; accuracy is also reported under best relabelling.\n"
        "* **Weak separation.** Below roughly one standard deviation between regime means classification accuracy falls toward the majority-regime baseline (table above), and the estimated "
        "parameters can have a higher likelihood than the truth (over-fitting).\n"
        "* **Diffuse initialisation** is the large-variance approximation, accurate to O(1/kappa) and requiring the diffuse states to be observed early; the exact diffuse filter is not implemented.\n"
        "* **NBER dating lag.** NBER peak/trough dates are announced 6-24 months after the event (UNVERIFIED here; stated from general knowledge), so the NBER flag is not a real-time target, and "
        "our latest-vintage GDP/IP data and full-sample parameters mean the 'filtered' probability is not a real-time forecast either. The AUC and timing comparisons are descriptive.\n"
        "* **Output gap.** The UC cycle/trend split is weakly identified; the correlation with the CBO gap measures agreement between two model-based estimates, not accuracy, and one-sided "
        "(filtered) gaps differ from smoothed ones at the sample end.\n"
        "* **Unit-root tests** have low power against persistent stationary alternatives, are size-distorted by breaks and conditional heteroskedasticity, and the Monte-Carlo critical "
        "values assume iid Gaussian errors. Johansen cointegration was not implemented.\n"
        "* **Forecast comparison** uses squared returns as the variance proxy, a single out-of-sample window with overlapping crises, pairwise DM tests without multiplicity correction.\n"
    )
    return L
