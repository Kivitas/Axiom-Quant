"""Report section for the VAR family (VAR, BVAR, SVAR, LP, scenario generator). Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_var_family as pv


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def _p(x, nd=0):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def _row(*c):
    return "| " + " | ".join(str(x) for x in c) + " |"


def _maybe(name):
    try:
        return load_run(name)
    except FileNotFoundError:
        return None


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    var, bv, sv, lpv, es = (load_run(f"var_family_{n}") for n in ("var_sim", "bvar_sim", "svar_sim", "lp_var_sim", "esg_sim"))
    mon = {k: _maybe(f"var_family_us_monetary_{k}") for k in ("full", "post1990", "prezlb")}
    fc, vint, uesg, swe = (_maybe(f"var_family_{n}") for n in ("us_forecast", "us_vintage", "us_esg", "sweden"))

    pv.var_validation(var, fig_dir / "var_family_bootstrap_coverage.png")
    pv.bvar_tightness(bv, fig_dir / "var_family_bvar_tightness.png")
    pv.svar_recovery(sv, fig_dir / "var_family_svar_recovery.png")
    pv.sign_diagnostics(sv, fig_dir / "var_family_sign_diagnostics.png")
    pv.lp_vs_var(lpv, fig_dir / "var_family_lp_vs_var.png")
    pv.lp_coverage(lpv, fig_dir / "var_family_lp_coverage.png")
    pv.esg_calibration(es, fig_dir / "var_family_esg_calibration.png")
    have_mon = all(v is not None for v in mon.values())
    if have_mon:
        for k, r in mon.items():
            pv.monetary_irf_panel(r, (k, "5var_commodity"), fig_dir / f"var_family_us_irf_{k}.png")
        pv.price_puzzle_fig(mon, "4var", fig_dir / "var_family_price_puzzle.png")
        pv.fevd_bars(mon["post1990"], "4var", fig_dir / "var_family_fevd_post1990.png")
    if fc:
        pv.forecast_oos(fc, fig_dir / "var_family_us_forecast.png")
    if vint:
        pv.vintage_fig(vint, fig_dir / "var_family_us_vintage.png")
    if uesg:
        pv.fan_chart(uesg, "covid_origin_2019-12", fig_dir / "var_family_fan_2019.png", conditional=True)
        pv.fan_chart(uesg, "recent_origin_2025-09", fig_dir / "var_family_fan_2025.png", conditional=True)
    if swe and "cholesky_ols" in swe["metrics"]:
        pv.sweden_irf(swe, fig_dir / "var_family_sweden_irf.png")

    L: list[str] = []
    w = L.append
    v, b, s, lp, e = var["metrics"], bv["metrics"], sv["metrics"], lpv["metrics"], es["metrics"]
    w("## VAR family: VAR, Bayesian VAR, structural identification, local projections, scenario generator\n")
    w(
        "> Parts 1-5 use SIMULATED data with known truth (synthetic records). Part 6 uses REAL pinned FRED data (separate records, "
        "`synthetic=False`, hashes in `data/MANIFEST.json`). Identification is assumption-driven: every structural statement below is "
        "conditional on the stated identifying assumptions, and simulated systems are model analogies, not evidence about any economy. "
        f"Synthetic records: `{var['run_id']}`, `{bv['run_id']}`, `{sv['run_id']}`, `{lpv['run_id']}`, `{es['run_id']}`.\n"
    )

    # ------------------------------------------------------------------ 1
    c = v["statsmodels_crosscheck"]
    w("### 1. VAR(p) by OLS: validation\n")
    w(
        "Own numpy implementation (OLS, lag selection by AIC/BIC/HQ, companion stability, forecast intervals, orthogonalised IRFs with "
        "recursive-design residual bootstrap, FEVD, Wald Granger tests). statsmodels is used ONLY as an independent cross-check on one "
        f"simulated VAR(2) (T=400): max abs differences are coefficients {c['coef_maxabs']:.1e}, residual covariance {c['sigma_maxabs']:.1e}, "
        f"IRF {c['irf_maxabs']:.1e}, orthogonalised IRF {c['orth_irf_maxabs']:.1e}, FEVD {c['fevd_maxabs']:.1e}, forecasts {c['forecast_maxabs']:.1e}, "
        f"AIC/BIC {c['aic_diff']:.1e}/{c['bic_diff']:.1e}, Granger Wald statistic {c['granger_wald_diff']:.1e} (machine precision).\n"
    )
    w("| T | mean z^2 of standardised coefficient errors | share with abs(z) > 1.96 (nominal 5%) |")
    w("|---|---|---|")
    for r in v["recovery"]:
        w(_row(r["T"], _f(r["mean_z2"]), _p(r["frac_abs_z_gt_1.96"], 1)))
    w("")
    w("Bootstrap IRF band coverage of the TRUE response (recursive-design residual bootstrap, percentile bands, non-zero entries only):\n")
    w("| DGP | T | reps x boot | largest root | pooled 68% band | pooled 90% band |")
    w("|---|---|---|---|---|---|")
    for k, cc in v["bootstrap_coverage"].items():
        w(_row(k, cc["T"], f"{cc['n_rep']} x {cc['n_boot']}", _f(cc["largest_root"]), _p(cc["pooled68"]), _p(cc["pooled90"])))
    w("")
    w("![bootstrap coverage](figures/var_family_bootstrap_coverage.png)\n")
    g = v["granger"]
    lag = v["lag_selection_counts_true_p2"]
    w(
        f"Granger-Wald (chi2) test, T={g['T']}, {g['n']} replications: size at nominal 5% is {_p(g['size_at_5pct'], 1)} (MC s.e. {_p(g['size_se'], 1)}), "
        f"power against a coefficient of 0.3 is {_p(g['power_at_5pct'], 1)}, KS p-value for uniform null p-values {g['pvalue_ks_uniform']:.2f}. "
        f"Lag selection on a true VAR(2) (T=400, 100 draws): BIC picks 2 in {lag['bic']['2']}%, HQ in {lag['hq']['2']}%, AIC in {lag['aic']['2']}% of draws.\n"
    )
    w(
        "Reading: percentile bootstrap bands UNDER-cover (pooled 90% bands cover well below 90%), more so with persistent roots and short samples, "
        "which is the known small-sample bias of OLS VAR dynamics plus percentile intervals; the tests do not claim nominal coverage.\n"
    )

    # ------------------------------------------------------------------ 2
    pp = b["prior_to_posterior"]
    w("### 2. Bayesian VAR with a Minnesota Normal-inverse-Wishart prior\n")
    w(
        "Conjugate prior: random-walk prior mean, Minnesota lag decay (alpha=2), overall tightness lambda, Sigma ~ IW(diag(psi), n+2); exact posterior, "
        "exact log marginal likelihood and exact Student-t one-step predictive. "
        f"Exactness checks: the closed-form marginal likelihood equals the sum of sequential one-step predictive log densities to {pp['chain_rule_residual']:.1e} "
        "(chain-rule identity; a quadrature check of the n=1 case is in the tests). "
        f"Prior to posterior: with lambda={pp['lambda_grid'][0]:.0e} the posterior-mean lags are within {pp['maxabs_dist_to_random_walk'][0]:.1e} of the random walk; "
        f"with lambda={pp['lambda_grid'][-1]:.0e} (and a diffuse constant) they are within {pp['maxabs_dist_to_ols'][-1]:.1e} of OLS.\n"
    )
    w("Out-of-sample forecast loss on SIMULATED stable VAR(1) systems, VAR(3) estimated (OLS overfits as regressors per equation approach T/2); lambda chosen by marginal likelihood on the training sample; expanding-window one-step forecasts:\n")
    w("| variables | regressors/eq | T train | MSFE BVAR / OLS (mean +/- s.e.) | BVAR win share | BVAR / random walk | mean log score: BVAR vs OLS plug-in |")
    w("|---|---|---|---|---|---|---|")
    for r in b["large_system_oos"]:
        w(_row(r["n_vars"], r["regressors_per_equation"], r["T_train"], f"{r['msfe_ratio_bvar_over_ols_mean']:.3f} +/- {r['msfe_ratio_se']:.3f}", _p(r["bvar_win_share"]),
               _f(r["msfe_ratio_bvar_over_rw_mean"]), f"{r['mean_logscore_bvar']:.1f} vs {r['mean_logscore_ols_plugin']:.1f}"))
    w("")
    w("![BVAR tightness](figures/var_family_bvar_tightness.png)\n")

    # ------------------------------------------------------------------ 3
    ch, bq, sg = s["cholesky"], s["blanchard_quah"], s["sign"]
    w("### 3. Structural identification on simulated systems with known truth\n")
    nm = ch["var_names"]
    w(
        f"Cholesky: 3-variable [activity, inflation, rate] system whose true impact matrix is lower triangular. T={ch['T']}, {ch['n_rep']} replications, response to the policy shock. "
        "RMSE over horizons (right ordering vs reversed ordering [rate, inflation, activity]):\n"
    )
    w("| response of | RMSE, right order | RMSE, wrong order | mean bias, right | mean bias, wrong |")
    w("|---|---|---|---|---|")
    for j, n_ in enumerate(nm):
        w(_row(n_, _f(ch["rmse_right_by_var"][j]), _f(ch["rmse_wrong_by_var"][j]), _f(ch["bias_right_by_var"][j]), _f(ch["bias_wrong_by_var"][j])))
    w("")
    lr = np.array(bq["mean_long_run"])
    tl = np.array(bq["true_long_run"])
    w(
        f"Blanchard-Quah (bivariate [output growth, unemployment], T={bq['T']}, {bq['n_rep']} replications): mean estimated long-run matrix "
        f"[[{lr[0, 0]:.2f}, {lr[0, 1]:.1e}], [{lr[1, 0]:.2f}, {lr[1, 1]:.2f}]] vs true [[{tl[0, 0]:.2f}, {tl[0, 1]:.2f}], [{tl[1, 0]:.2f}, {tl[1, 1]:.2f}]]; "
        f"RMSE of all structural IRFs {bq['rmse_irf']:.3f}.\n"
    )
    w("![SVAR recovery](figures/var_family_svar_recovery.png)\n")
    w(
        "Sign restrictions (RWZ QR-rotation, restrictions on impact and horizon 1: demand (+,+,+), supply (+,-) on activity and inflation, monetary (-,-,+) on "
        "activity, inflation, rate). The truth is by construction an admissible rotation, so it lies in the identified set at the true parameters. "
        "Recorded diagnostics:\n"
    )
    w("| T | acceptance (OLS point est.) | acceptance (posterior draws) | set width, policy shock -> [act, infl, rate] at h=4 | posterior 68% width (same) | distance of truth outside sampled set |")
    w("|---|---|---|---|---|---|")
    for r in sg["by_T"]:
        w(_row(r["T"], _p(r["accept_rate_at_point_estimate"], 1), _p(r["accept_rate_posterior"], 1),
               ", ".join(f"{x:.2f}" for x in r["set_width_monetary_by_var_h4"]), ", ".join(f"{x:.2f}" for x in r["posterior68_width_monetary_by_var_h4"]),
               _f(r["truth_max_distance_outside_set_monetary"])))
    w("")
    mc = sg["mc_T250"]
    w(
        f"Across {mc['n_datasets']} simulated datasets at T=250 the 68% pooled posterior band covers the true monetary-shock response for "
        f"[activity, inflation, rate] in {', '.join(_p(x) for x in mc['coverage68_monetary_by_var'])} of horizons on average; the truth lies within 0.05 of the "
        f"sampled point-estimate set in {_p(mc['frac_datasets_truth_within_0.05_of_set'])} of datasets (median distance {mc['median_truth_distance_outside_point_set']:.3g}, 90th percentile {mc['p90_truth_distance_outside_point_set']:.3g}).\n"
    )
    w("![sign diagnostics](figures/var_family_sign_diagnostics.png)\n")
    w(
        "Honest reading: the identified SET does not shrink as T grows (its width is a property of the restrictions, not of the data), so sign-restricted "
        "'bands' combine sampling uncertainty with an unmodelled mixture over observationally equivalent structures. The pooled posterior band places mass according to the "
        "uniform (Haar) prior over rotations, which is NOT an uninformative prior over structural parameters (Baumeister and Hamilton 2015): "
        "where the truth sits inside the set, and hence 'coverage', depends on that prior and can be far from nominal in either direction, as the table and MC coverage above show.\n"
    )

    # ------------------------------------------------------------------ 4
    w("### 4. Local projections vs VAR impulse responses\n")
    w(
        f"Simulated 3-variable system, T={lpv['config']['T']}, {lpv['config']['n_rep']} replications; both estimators use the same lags p and the same Cholesky identification "
        "(LP: contemporaneous controls for variables ordered before the policy rate, Newey-West bandwidth h+1). Response of inflation to the policy shock, truth known:\n"
    )
    w("| DGP / lags | horizon | VAR bias | VAR s.d. | VAR RMSE | LP bias | LP s.d. | LP RMSE | LP 68% HAC coverage |")
    w("|---|---|---|---|---|---|---|---|---|")
    H = lp["H"]
    for k, cs in lp["cases"].items():
        for h in (1, 4, 8, H):
            h = min(h, H)
            w(_row(k, h, _f(cs["var"]["bias"][h][1]), _f(cs["var"]["sd"][h][1]), _f(cs["var"]["rmse"][h][1]), _f(cs["lp"]["bias"][h][1]),
                   _f(cs["lp"]["sd"][h][1]), _f(cs["lp"]["rmse"][h][1]), _p(cs["lp_hac68_coverage"][h][1])))
    w("")
    w("![LP vs VAR](figures/var_family_lp_vs_var.png)\n")
    w("![LP coverage](figures/var_family_lp_coverage.png)\n")
    cv = lp["cases"]["persistent_VAR3_p1"]
    w(
        f"Reading: when the VAR is correctly specified (correct_VAR1_p1) the VAR response has smaller or about equal RMSE at every horizon beyond the impact (equal at h=1 when p=4), with the gap widening with the horizon "
        f"(RMSE at the longest horizon {_f(lp['cases']['correct_VAR1_p1']['var']['rmse'][H][1])} VAR vs {_f(lp['cases']['correct_VAR1_p1']['lp']['rmse'][H][1])} LP). "
        f"With a too-short VAR (persistent_VAR3_p1) the VAR is biased at medium horizons (bias {_f(cv['var']['bias'][4][1])} at h=4 vs LP {_f(cv['lp']['bias'][4][1])}) "
        "but the LP's variance still dominates its RMSE at long horizons. HAC bands under-cover slightly at all horizons in this sample size.\n"
    )

    # ------------------------------------------------------------------ 5
    w("### 5. Economic scenario generator: calibration on simulated data\n")
    w(
        f"BVAR fan charts (parameter AND shock uncertainty, 12-month horizon, T=200, {e['n_rep']} replications): pooled coverage of the realised path by the 68% fan is "
        f"{_p(float(np.mean(e['coverage68_by_horizon_var'])), 1)} and by the 90% fan {_p(float(np.mean(e['coverage90_by_horizon_var'])), 1)} (MC s.e. of one cell about {_p(e['se_cov68'], 1)}). "
        f"Event 'rate above its 80% quantile at the end of the horizon': Brier score {e['brier']:.4f} vs climatology {e['brier_climatology']:.4f}; observed base rate {_p(e['event_base_rate'], 1)}. "
        "Reliability bins are in the right panel (bins with no forecasts are omitted).\n"
    )
    w("![ESG calibration](figures/var_family_esg_calibration.png)\n")

    # ------------------------------------------------------------------ 6 real
    w("### 6. Real-data applications (pinned FRED data, `synthetic=False`)\n")
    w(
        "Data: monthly FRED series (FEDFUNDS, CPIAUCSL, INDPRO, PPIACO, DGS10 monthly mean of daily values, UNRATE, PCEPI, PAYEMS; Sweden: OECD-MEI mirrors). "
        "Final-vintage data unless stated. The FRED CPIAUCSL file has NO observation for October 2025, so every window that includes CPI ends at the last complete month before that hole "
        "(2025-09); missing months are never filled. Estimation windows are contiguous blocks of complete months.\n"
    )
    if have_mon:
        w("#### 6a. US monetary-policy transmission, price-puzzle test\n")
        w(
            "Shock: 1 s.d. innovation to the Fed funds rate. Four identification/estimation strategies side by side: Cholesky on an OLS VAR(12) with bootstrap bands; Cholesky on a "
            "Minnesota BVAR(12) (lambda by marginal likelihood) with posterior bands; sign restrictions on the same BVAR posterior (FFR >= 0 and CPI <= 0 [and commodity PPI <= 0 in the 5-variable system] "
            "for h=0..5, activity and the 10Y yield unrestricted); local projections (Cholesky scheme, 12 lags, HAC). "
            "Because the sign scheme imposes a non-positive CPI response for six months, it RULES OUT the price puzzle at those horizons by assumption; "
            "only the sample-based methods can test it.\n"
        )
        w("| sample | system | n | method | CPI response h=12 | h=24 | h=48 | max h1-24 | 68% band above 0 at some h<=24 | 90% band above 0 |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for k, r in mon.items():
            for var_, m in r["metrics"].items():
                for meth, key, lab in (("cholesky_ols", "price_puzzle", "Cholesky OLS"), ("cholesky_bvar", "price_puzzle", "Cholesky BVAR"), ("sign", "price_puzzle", "sign (median)"), ("lp", "price_puzzle", "LP")):
                    pz = m[meth].get(key)
                    if pz is None:
                        continue
                    b90 = m[meth].get("price_puzzle90", {}).get("band_above_zero_any_h1_24") if meth in ("cholesky_ols", "lp") else None
                    w(_row(f"{k} {m['start'][:4]}-{m['end'][:4]}", var_, m["n_obs"], lab, _f(pz["resp_h12"]), _f(pz["resp_h24"]), _f(pz["resp_h48"]), _f(pz["max_resp_h1_24"]),
                           "yes" if pz["band_above_zero_any_h1_24"] else "no", "n/a" if b90 is None else ("yes" if b90 else "no")))
        w("")
        w("![price puzzle](figures/var_family_price_puzzle.png)\n")
        w("![IRF full](figures/var_family_us_irf_full.png)\n")
        w("![IRF post1990](figures/var_family_us_irf_post1990.png)\n")
        w("![IRF prezlb](figures/var_family_us_irf_prezlb.png)\n")
        w("![FEVD](figures/var_family_fevd_post1990.png)\n")
        mfull, mpost, mpre = (mon[k]["metrics"]["4var"] for k in ("full", "post1990", "prezlb"))
        w(
            f"Reading (4-variable system): in the full sample ({mfull['start'][:4]}-{mfull['end'][:4]}) the Cholesky CPI response at h=12 is {_f(mfull['cholesky_ols']['price_puzzle']['resp_h12'])} "
            f"({'a price puzzle: the 68% bootstrap band lies above zero' if mfull['cholesky_ols']['price_puzzle']['band_above_zero_any_h1_24'] else 'no band above zero'}); "
            f"post-1990 {_f(mpost['cholesky_ols']['price_puzzle']['resp_h12'])} "
            f"({'band above zero' if mpost['cholesky_ols']['price_puzzle']['band_above_zero_any_h1_24'] else 'no band above zero'}); "
            f"1990 to 2008-08 (before the zero lower bound) {_f(mpre['cholesky_ols']['price_puzzle']['resp_h12'])} "
            f"({'band above zero' if mpre['cholesky_ols']['price_puzzle']['band_above_zero_any_h1_24'] else 'no 68% band above zero'}), while LP on the same pre-ZLB window gives "
            f"{_f(mpre['lp']['price_puzzle']['resp_h12'])} at h=12 ({'band above zero' if mpre['lp']['price_puzzle']['band_above_zero_any_h1_24'] else 'no band above zero'}). "
            "So the price puzzle is present in the long sample for all sample-based methods, is weak or absent in the VAR-based Cholesky pre-ZLB response but still shows up in LP: the conclusion depends on the sample and the estimator. "
            f"The post-ZLB samples include {mpost['ffr_at_zlb_months']} months with the funds rate below 0.25%, during which the funds-rate 'shock' is not a meaningful policy action (censored at the bound); "
            "the shock s.d. falls from "
            f"{mfull['ffr_shock_sd_pp']:.2f} pp (full) to {mpost['ffr_shock_sd_pp']:.2f} pp (post-1990) and {mpre['ffr_shock_sd_pp']:.2f} pp (pre-ZLB). "
            f"The levels VARs for the shorter windows have a companion root of {_f(mpost['largest_root'], 4)} (post-1990) and {_f(mpre['largest_root'], 4)} (pre-ZLB): a unit root is not rejected "
            "and bootstrap bands for the OLS VAR are then only approximate. Marginal-likelihood choice of the BVAR tightness: "
            f"lambda={_f(mfull['cholesky_bvar']['lambda'])} / {_f(mpost['cholesky_bvar']['lambda'])} / {_f(mpre['cholesky_bvar']['lambda'])} (interior of the grid: "
            f"{not (mfull['cholesky_bvar']['lambda_at_boundary'] or mpost['cholesky_bvar']['lambda_at_boundary'] or mpre['cholesky_bvar']['lambda_at_boundary'])}). "
            f"Sign-restriction acceptance rates (posterior-pooled): {_p(mfull['sign']['accept_rate'], 1)} / {_p(mpost['sign']['accept_rate'], 1)} / {_p(mpre['sign']['accept_rate'], 1)}. "
            "Lag-order criteria disagree (AIC "
            f"{mpost['ic_lags']['aic']}, HQ {mpost['ic_lags']['hq']}, BIC {mpost['ic_lags']['bic']} in the post-1990 sample); 12 lags are used throughout for comparability.\n"
        )
    if fc:
        w("#### 6b. Pseudo-out-of-sample forecasting: BVAR vs OLS VAR vs random walk (final-vintage data)\n")
        cfg = fc["config"]
        w(
            f"Expanding window, origins {fc['metrics']['n5']['first_origin']} to {fc['metrics']['n5']['last_origin']}, p={cfg['p']}, lambda re-chosen by marginal likelihood every 12 origins. "
            "LEAKAGE: this is pseudo-out-of-sample on revised data (not real-time), so the evaluated data contain later revisions; the model fit uses only data up to each origin. "
            "Totals are MSFE ratios summed over variables (so high-variance variables dominate); per-variable RMSFE ratios are in the figure. "
            "The 'ex-COVID' columns drop targets dated 2020-03 to 2021-12.\n"
        )
        w("| system | h | MSFE BVAR/OLS | ex-COVID | MSFE BVAR/RW | variables where BVAR RMSFE < OLS | DM t-stats BVAR vs OLS (negative favours BVAR), min / max |")
        w("|---|---|---|---|---|---|---|")
        for k, d in fc["metrics"].items():
            for h, row in sorted(d["by_horizon"].items(), key=lambda kv: int(kv[0])):
                ratio = np.array(row["rmsfe"]["bvar"]) / np.array(row["rmsfe"]["ols"])
                dm = np.array(row["dm_bvar_vs_ols"])
                w(_row(f"{k} ({len(d['names'])} vars, {d['regressors_per_equation']} regr/eq)", h, _f(row["total_msfe_ratio_bvar_over_ols"]), _f(row["total_msfe_ratio_bvar_over_ols_ex_covid"]),
                       _f(row["total_msfe_ratio_bvar_over_rw"]), f"{int(np.sum(ratio < 1))}/{len(ratio)}", f"{dm.min():.1f} / {dm.max():.1f}"))
        w("")
        w("| system | 1-step mean log score BVAR | OLS (plug-in Gaussian) | BVAR ex-COVID | OLS ex-COVID |")
        w("|---|---|---|---|---|")
        for k, d in fc["metrics"].items():
            ls = d["logscore_1step"]
            w(_row(k, _f(ls["bvar"]), _f(ls["ols_plugin_gaussian"]), _f(ls["bvar_ex_covid"]), _f(ls["ols_ex_covid"])))
        w("")
        w("![forecast comparison](figures/var_family_us_forecast.png)\n")
        w(
            "Reading: the Minnesota BVAR beats the unrestricted OLS VAR in total squared error at every horizon (and in one-step log score), with the largest gains in the 8-variable system "
            "where OLS has 97 regressors per equation. It does NOT beat a random walk for every variable: see the BVAR/RW ratios above (rates at short horizons are the clearest "
            "failure of the BVAR, and at h=12 the BVAR total MSFE is above the random walk's). Most Diebold-Mariano statistics at h=12 are small in absolute value, so the "
            "long-horizon ranking is statistically weak; the overlapping errors and COVID outliers make the DM approximation rough.\n"
        )
    if vint:
        w("#### 6c. Real-time vintage exercise (ALFRED)\n")
        w(
            "For each vintage date the BVAR(12) is estimated on CPI, INDPRO and UNRATE as PUBLISHED at that date (ALFRED); FFR and the 10Y yield are not revised and are the latest series truncated at the "
            "same last month. 12-month forecasts are compared with the latest vintage. Because INDPRO and CPI vintages are re-based (index = 100 in different base years), everything is "
            "reported as the change since the last published month. 'Revised window' re-runs the forecast on latest-vintage data for the same months.\n"
        )
        w("| vintage | last obs | RMSE of change: IP / CPI / unemployment (as published) | same, revised window | mean abs revision of last 12 monthly changes: IP / CPI (100 dlog), UR (pp) |")
        w("|---|---|---|---|---|")
        for x in vint["metrics"]["vintages"]:
            if "error" in x:
                w(_row(x["vintage"], "n/a", x["error"], "", ""))
                continue
            names = x["names"]
            ii = [names.index(n) for n in ("lip", "lcpi", "unrate")]
            r1 = np.array(x["rmse_change_as_published_by_var"])[ii]
            r2 = np.array(x["rmse_change_revised_window_by_var"])[ii]
            rv = x["revision_last12"]
            w(_row(x["vintage"], x["last_obs"], " / ".join(f"{u:.2f}" for u in r1), " / ".join(f"{u:.2f}" for u in r2),
                   f"{rv['lip']['mean_abs_revision_last12_monthly_change']:.3f} / {rv['lcpi']['mean_abs_revision_last12_monthly_change']:.3f} / {rv['unrate']['mean_abs_revision_last12_monthly_change']:.3f}"))
        w("")
        w("![vintage](figures/var_family_us_vintage.png)\n")
        w(
            "Reading: recent industrial-production growth is revised materially (compare the revision column with the typical monthly change), but with three vintages and one forecast path each, "
            "the error differences between published and revised data are anecdotal: the 2008 and 2019 vintages are dominated by the recessions that followed, which no linear BVAR forecast anticipates. "
            "No statistical claim about real-time vs revised forecasting is made.\n"
        )
    if uesg:
        w("#### 6d. Scenario generator on US data: fan charts, event probabilities, conditional paths\n")
        w(
            f"BVAR(12) on [100 log CPI, unemployment, Fed funds rate, 10Y-FFR spread] estimated through the origin only; {list(uesg['metrics'].values())[0]['n_paths']} joint paths per origin with parameter uncertainty. "
            "Blue: unconditional fan; orange: conditional on a policy-rate path (+100 bp over six months, then held) delivered by policy shocks only (Waggoner-Zha, Cholesky ordering [CPI, UR, FFR, spread] "
            "so the policy shock moves the spread but not CPI or unemployment on impact). Red: realised data. The origin 2019-12 is shown deliberately: the COVID shock is outside what the model can express.\n"
        )
        w("![fan 2019](figures/var_family_fan_2019.png)\n")
        w("![fan 2025](figures/var_family_fan_2025.png)\n")
        w("| origin | event | model probability (MC s.e.) | realised |")
        w("|---|---|---|---|")
        for m in uesg["metrics"].values():
            re_ = m["realized_events"]
            real_txt = {
                "unrate_exceeds_last_plus_1pp_any": (f"max rise {re_['unrate_max_minus_last']:.1f} pp" if re_["unrate_max_minus_last"] is not None else "n/a"),
                "unrate_exceeds_last_plus_2pp_any": (f"max rise {re_['unrate_max_minus_last']:.1f} pp" if re_["unrate_max_minus_last"] is not None else "n/a"),
                "ffr_below_last_minus_1pp_end": (f"change {re_['ffr_end_minus_last']:.2f} pp" if re_["ffr_end_minus_last"] is not None else "n/a"),
                "ffr_below_0.25_any": (f"min FFR {re_['ffr_min']:.2f}" if re_["ffr_min"] is not None else "n/a"),
                "spread_negative_any": "see chart",
                "yoy_inflation_above_4pct_end": (f"yoy {re_['yoy_inflation_end']:.2f}%" if re_["yoy_inflation_end"] is not None else "n/a"),
            }
            for k, x in m["events"].items():
                w(_row(f"{m['origin'][:7]} (H={m['H']})", k.replace("_", " "), f"{x['prob']:.3f} ({x['mc_se']:.3f})", real_txt.get(k, "")))
        w("")
        w(
            "Single realisations cannot validate a probability; calibration of the generator itself is tested on simulated data in part 5. "
            "The conditional paths hold the policy-rate constraint exactly "
            f"(max absolute constraint error {max(m['cond_policy_shocks']['max_abs_constraint_error'] for m in uesg['metrics'].values()):.1e}). "
            "The model is linear-Gaussian with constant parameters, has no lower bound on the policy rate (it assigns positive probability to negative rates) and, being conditioned on a path "
            "by shocks, ignores the Lucas critique.\n"
        )
    if swe:
        w("#### 6e. Sweden: small-open-economy VAR\n")
        m = swe["metrics"]
        if "cholesky_ols" not in m:
            w(f"Not estimated: {m.get('status')}. Nothing was substituted.\n")
        else:
            av = m["series_available"]
            w(
                "Search result: FRED hosts OECD main-economic-indicator mirrors for Sweden. Found and used: 3-month interbank rate IR3TIB01SEM156N "
                f"({av['IR3TIB01SEM156N'][0]} to {av['IR3TIB01SEM156N'][1]}), SEK per USD CCUSMA02SEM618N ({av['CCUSMA02SEM618N'][0]} to {av['CCUSMA02SEM618N'][1]}), "
                f"CPI index SWECPIALLMINMEI ({av['SWECPIALLMINMEI'][0]} to {av['SWECPIALLMINMEI'][1]}), seasonally adjusted unemployment LRHUTTTTSEM156S ({av['LRHUTTTTSEM156S'][0]} to {av['LRHUTTTTSEM156S'][1]}). "
                "The tried policy-rate IRSTCB01SEM156N and CPALTT01SEM661N ids do not exist on FRED; the monthly industrial-production mirror stops in 2023-12 and the CPI in 2025-03, so activity is proxied by "
                "unemployment and the window is 1993-01 (inflation targeting, floating krona) to 2025-03. "
                f"Ordering: Fed funds (foreign, ordered first; NOT block-exogenous), Swedish unemployment, log CPI, Swedish 3M rate, log SEK/USD. n={m['n_obs']}, p={m['p']} "
                f"(IC: AIC {m['ic_lags']['aic']}, HQ {m['ic_lags']['hq']}, BIC {m['ic_lags']['bic']}); the sample contains {m['neg_rate_months']} months with a negative 3M rate; "
                f"1 s.d. rate shock = {m['rate_shock_sd_pp']:.2f} pp; the VAR is {'stable' if m['stable'] else 'NOT stable (a companion root at or above one)'}.\n"
            )
            ep = m["cholesky_ols"]["exchange_rate_puzzle"]
            pz = m["cholesky_ols"]["price_puzzle"]
            sk = m["sign"]
            w("![Sweden IRF](figures/var_family_sweden_irf.png)\n")
            w(
                f"Exchange-rate puzzle check (SEK per USD: a rise = krona depreciation): the Cholesky response to a tightening is {ep['resp_h1_12_24_36'][0]:.2f} / {ep['resp_h1_12_24_36'][1]:.2f} / "
                f"{ep['resp_h1_12_24_36'][2]:.2f} / {ep['resp_h1_12_24_36'][3]:.2f} (100 log pts at h=1/12/24/36), i.e. an APPRECIATION of the krona; the 68% (and 90%) bootstrap band "
                f"{'does' if ep['sek_per_usd_rises_h1_24_band68_above_zero'] else 'does not'} lie above zero at any h<=24 (no exchange-rate puzzle in the Cholesky VAR). "
                f"Under the sign restrictions (rate up, CPI down for six months, exchange rate unrestricted; acceptance {_p(sk.get('accept_rate'), 1)}) the 68% band spans zero. "
                f"Price puzzle: the Cholesky CPI response at h=12 is {_f(pz['resp_h12'])} and its 68% band is {'above' if pz['band_above_zero_any_h1_24'] else 'not above'} zero at some h<=24. "
                "Caveats: SEK/USD is dominated by the dollar, a trade-weighted krona rate is not available in this pinned set; one common shock identification (recursive) cannot separate Riksbank "
                "policy from the Fed's; unemployment is a poor activity proxy; the window spans very different regimes (including negative rates and the 2008-09 crisis).\n"
            )

    # ------------------------------------------------------------------ limits
    w("### Limits and where this does not work\n")
    w(
        "(1) Identification is assumption-driven: Cholesky results depend on the ordering (the reversed-ordering experiment shows large bias), Blanchard-Quah needs a well-conditioned long-run "
        "matrix and is fragile near unit roots, and sign restrictions identify a SET. Sign-restriction bands mix likelihood information with the Haar prior over rotations (Baumeister-Hamilton critique) and "
        "do not collapse with more data. (2) LP vs VAR is a bias-variance trade-off: LP is robust to VAR misspecification but has much larger variance at long horizons, and HAC bands under-cover in these sample sizes; "
        "the smooth LP trades variance for smoothness bias. (3) Bootstrap IRF bands under-cover with persistent roots and short samples; levels VARs on monthly macro data have roots at or above one, where inference is non-standard. "
        "(4) The linear-Gaussian BVAR has constant parameters and homoskedastic errors: it cannot represent the 1970s, 2008 or 2020 volatility regimes (COVID is the largest forecast failure here) "
        "and, with a Gaussian error law, has no zero lower bound: policy-rate scenarios near zero are not credible and the funds-rate shock is not an identified policy action while the rate is at the bound. "
        "(5) Data revisions: results use final-vintage data except in 6c; CPI has a missing month (2025-10) in the pinned file, so windows end in 2025-09; INDPRO and CPI vintages are re-based. "
        "(6) Scenario probabilities are model-based, are conditional on the BVAR, and are not forecasts of any real market. "
        "(7) UNVERIFIED: the cause of the missing October 2025 CPI observation, and the institutional dates quoted for Sweden (floating krona from November 1992, inflation target from 1993) were not checked against a source in this run.\n"
    )
    return L
