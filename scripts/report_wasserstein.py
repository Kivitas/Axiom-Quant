"""Report section for the Wasserstein-geometry module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_wasserstein as pw


def _g(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}g}"


def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def _ci(v):
    return f"{v['auc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"


def _roc_auc(sc):
    fp = np.unique(np.concatenate([sc["null_max_pre"], sc["alt_max_post"], [np.inf]]))[::-1]
    fpr = np.array([(np.array(sc["null_max_pre"]) >= t).mean() for t in fp])
    tpr = np.array([(np.array(sc["alt_max_post"]) >= t).mean() for t in fp])
    return float(np.trapezoid(tpr, fpr))


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    R = {n: load_run(n) for n in ["wass_val_1d", "wass_val_sinkhorn", "wass_val_sliced", "wass_val_barycenter", "wass_synth_detect",
                                  "wass_real_market", "wass_real_panel"]}
    try:
        R["wass_real_timesfm"] = load_run("wass_real_timesfm")
    except FileNotFoundError:
        pass
    v1, vs, vl, vb, sd, rm, rp = (R[n] for n in ["wass_val_1d", "wass_val_sinkhorn", "wass_val_sliced", "wass_val_barycenter",
                                                 "wass_synth_detect", "wass_real_market", "wass_real_panel"])
    tf = R.get("wass_real_timesfm")
    pw.val_1d_convergence(v1, fig_dir / "wass_1d_convergence.png")
    pw.transport_plans(vs, fig_dir / "wass_transport_plans.png")
    pw.sinkhorn_convergence_bias(vs, fig_dir / "wass_sinkhorn_convergence_bias.png")
    pw.sliced_convergence(vl, fig_dir / "wass_sliced_convergence.png")
    pw.barycenters(vb, fig_dir / "wass_barycenters.png")
    pw.detector_roc_delay(sd, fig_dir / "wass_detector_roc_delay.png")
    pw.real_series(rm, fig_dir / "wass_real_series.png")
    pw.event_study_auc(rm, fig_dir / "wass_event_study_auc.png")
    pw.panel_series(rp, fig_dir / "wass_panel_series.png", rm)
    if tf:
        pw.timesfm_monitor(tf, fig_dir / "wass_timesfm_monitor.png")

    L: list[str] = []
    w = L.append
    w("## Wasserstein geometry: optimal transport, regime-change detection and real-data regime studies (Phase 4)\n")
    w("> Research code, NOT investment advice. Sections 1-3 use SIMULATED data with known truth (records `wass_val_1d`, `wass_val_sinkhorn`, "
      "`wass_val_sliced`, `wass_val_barycenter`, `wass_synth_detect`, all `synthetic=True`). Sections 4-6 use REAL public data through `axiom.data` "
      "only (`wass_real_market`, `wass_real_panel`, `wass_real_timesfm`; hashes pinned in `data/MANIFEST.json`). Everything is implemented from "
      "scratch in numpy/scipy; POT is used only as an independent cross-check.\n")

    # ------------------------------------------------------------------ 1. 1-D
    m = v1["metrics"]
    c = m["convergence"]
    w("### 1. Exact 1-D Wasserstein distances (quantile functions)\n")
    w(f"For empirical measures with equal or unequal weights `W_p^p = int |F^-1 - G^-1|^p du` is an exact finite sum over the merged quantile "
      f"breakpoints. Checks: max abs difference to `scipy.stats.wasserstein_distance` (W1, random unequal weights) = {_g(m['max_abs_diff_scipy_w1'])}; "
      f"to POT `wasserstein_1d` (W2^2) = {_g(m['max_abs_diff_pot_w2sq'])}; location-scale closed form for t(5) with n=400000: "
      f"W2^2 = {_f(m['loc_scale']['w2sq_emp'], 4)} vs exact {_f(m['loc_scale']['w2sq_true'], 4)}. "
      f"Convergence against the Gaussian closed forms: RMSE slope in n = {_f(c['slope_rmse_w1_shift'], 2)} (W1, location shift) and "
      f"{_f(c['slope_rmse_w2sq_scale'], 2)} (W2^2 of N(0,1) vs N(1,4), truth 2); the finite-sample bias of W1 between two samples from the SAME law "
      f"decays with slope {_f(c['slope_null_w1_mean'], 2)} (mean {_f(c['null_w1_mean'][0], 3)} at n={c['n'][0]}, {_f(c['null_w1_mean'][-1], 4)} at n={c['n'][-1]}): "
      "this positive null level is what any detector must be calibrated against.\n")
    w("![1-D convergence](figures/wass_1d_convergence.png)\n")

    # ------------------------------------------------------------------ 2. Sinkhorn
    m = vs["metrics"]
    w("### 2. Entropic OT: log-domain Sinkhorn and the Sinkhorn divergence\n")
    w(f"Two 2-D samples of {vs['config']['n']} points each, squared-Euclidean cost, exact optimum from `scipy.optimize.linprog` (HiGHS) = "
      f"{_f(m['exact_cost_lp'], 6)} (POT `emd2`: {_f(m['exact_cost_pot_emd2'], 6)}). Sinkhorn iterations run on the dual potentials with log-sum-exp "
      "(stable at small eps) and optional eps-scaling. Marginal error is the L1 distance of the row sums to `a`; the 'dual-primal gap' compares "
      "`<a,f>+<b,g>` with `<P,C> + eps KL(P|a(x)b)`.\n")
    w("| eps | iterations | converged | <P,C> | gap to exact | OT_eps (entropic) | Sinkhorn divergence | marg. err | dual-primal gap | max abs plan diff vs POT |")
    w("|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|")
    for r in m["rows"]:
        w(f"| {r['eps']:g} | {r['iters']} | {r['converged']} | {_f(r['cost'], 4)} | {_g(r['cost'] - m['exact_cost_lp'], 3)} | {_f(r['reg_cost'], 4)} | "
          f"{_f(r['divergence'], 4)} | {_g(max(r['row_err'], r['col_err']), 2)} | {_g(r['dual_primal_gap'], 2)} | {_g(r['plan_maxdiff_vs_pot'], 2)} |")
    nv = "; ".join(f"eps={r['eps']:g}: " + ("finite, marginal error " + _g(r['marg_err'], 2) if r["finite"] else "NaN/inf") for r in m["naive"])
    lg = "; ".join(f"eps={r['eps']:g}: finite={r['finite']}, cost error vs exact {_g(r['cost_err_vs_exact'], 2)}, marginal error {_g(r['final_marg_err'], 2)}"
                   f" ({'converged' if r['converged'] else 'NOT converged in 3000 it.'})" for r in m["log_small_eps"])
    w("")
    w(f"The transport cost `<P,C>` converges to the exact OT cost as eps -> 0 (log-log slope of the gap {_f(m['loglog_slope_cost_gap_vs_eps'], 2)}); the "
      f"entropic value OT_eps is biased (identical measures: OT_eps(x,x) = {_f(m['identity_ot_eps'], 4)} > 0) while the Sinkhorn divergence of identical "
      f"samples is {_g(m['identity_divergence'], 2)}. Naive kernel Sinkhorn: {nv}. Log-domain at tiny eps: {lg}. Convergence slows roughly like 1/eps "
      "(see the iteration column): the smallest eps values are expensive and the 3000-iteration runs at eps<=0.02 do not reach 1e-9.\n")
    nc = [r["eps"] for r in m["rows"] if not r["converged"]]
    w(f"Runs that hit the iteration cap (20000) without reaching marginal error 1e-9: eps = {nc if nc else 'none'}; their `<P,C>` and divergence values are therefore "
      "only approximately the entropic optimum (marginal errors in the table).\n")
    w("![transport plans](figures/wass_transport_plans.png)\n")
    w("![sinkhorn convergence and bias](figures/wass_sinkhorn_convergence_bias.png)\n")

    # ------------------------------------------------------------------ 3. sliced + barycenters
    w("### 3. Sliced Wasserstein and barycenters\n")
    w("For isotropic Gaussians the sliced distance has the closed form `SW2^2 = |dm|^2/d + (s1-s2)^2`, whereas the full `W2^2 = |dm|^2 + d (s1-s2)^2`: "
      "SW is a different, dimension-discounted metric, not an estimator of W.\n")
    w("| d | closed-form SW2 | full W2 | SW2 at 4000 projections (same samples) | sd slope vs L | sd at L=" + str(vl["metrics"]["cases"][0]["nproj"][0]) +
      " | sd at L=" + str(vl["metrics"]["cases"][0]["nproj"][-1]) + " |")
    w("|---:|---:|---:|---:|---:|---:|---:|")
    for cs in vl["metrics"]["cases"]:
        w(f"| {cs['d']} | {_f(cs['truth_sw2'], 4)} | {_f(cs['truth_full_w2'], 4)} | {_f(cs['sample_ref_4000proj'], 4)} | {_f(cs['slope_sd_vs_L'], 2)} | "
          f"{_g(cs['sd'][0], 2)} | {_g(cs['sd'][-1], 2)} |")
    nb = vl["metrics"]["null_bias"]
    w("")
    w("Finite-sample bias at d=20 when both samples come from N(0,I) (true SW = 0): " + ", ".join(f"n={r['n']}: {_f(r['null_sw2_mean'], 3)}" for r in nb) +
      " (the bias decays slowly with n in 20-D: windows of a few hundred points are noisy).\n")
    w("![sliced convergence](figures/wass_sliced_convergence.png)\n")
    mb = vb["metrics"]
    w(f"Barycenters. Exact 1-D (average of quantile functions) of three Gaussians (weights 0.2/0.5/0.3): target mean {_f(mb['truth_1d']['mean'], 3)}, "
      f"sd {_f(mb['truth_1d']['sd'], 3)} = weighted average of the sds; at n={mb['exact_1d'][-1]['n']} the sample barycenter has mean "
      f"{_f(mb['exact_1d'][-1]['mean'], 3)}, sd {_f(mb['exact_1d'][-1]['sd'], 3)}. Entropic fixed-support barycenter (iterative Bregman projections, log domain) "
      "of N(-2,1) and N(4,1): the barycenter is too wide because of the entropic blur: " +
      ", ".join(f"eps={r['eps']:g}: sd {_f(r['sd'], 3)} ({r['iters']} it., total-variation distance to the exact N(1,1) {_f(r['tv_to_true'], 3)})" for r in mb["bregman"]) + ".\n")
    w("![barycenters](figures/wass_barycenters.png)\n")

    # ------------------------------------------------------------------ 4. synthetic detection
    cfg = sd["config"]
    m = sd["metrics"]
    w("### 4. Synthetic regime-change detection (known change point)\n")
    w(f"Series of length {cfg['T']}, change at t={cfg['tau']}; each statistic compares the last {cfg['n_recent']} observations with the preceding "
      f"{cfg['n_ref']} (no look-ahead). Each detector's threshold is the {1 - cfg['alpha_per_run']:.2f} quantile, over independent null runs, of its maximum over the "
      f"pre-change monitoring window (so every detector has the same nominal {cfg['alpha_per_run']:.0%} per-run false-alarm probability; the realised rate "
      f"on a second, independent null set is shown). Power = share of runs whose FIRST alarm is at or after the change; delay = first alarm minus change "
      f"(median over detected runs; the censored mean counts undetected runs as the {cfg['T'] - cfg['tau']}-step horizon). Runs: {cfg['N_runs']} (1-D), "
      f"{cfg['N_runs_corr2']} (2-D), {cfg['N_runs_corr8']} (8-D). Scenarios: " + "; ".join(f"{k}: {v}" for k, v in cfg["scenarios"].items()) + ". "
      f"Multivariate 'W1' = sliced W1 with {cfg['n_projections']} fixed directions; the multivariate marginal tests take the maximum over coordinates.\n")
    w("| scenario | detector | power | false alarm (cal. runs) | false alarm (independent null) | median delay | censored mean delay | ROC AUC |")
    w("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in ("1d", "corr2", "corr8"):
        for s, res in m[g]["scenarios"].items():
            for k, x in res.items():
                w(f"| {s}{'' if g == '1d' else ' (d=' + str(m[g]['d']) + ')'} | {k} | {_f(x['power'], 2)} | {_f(x['false_alarm'], 2)} | "
                  f"{_f(m[g]['null_false_alarm_check'][k], 2)} | {_g(x['median_delay_detected'], 3)} | {_g(x['mean_delay_censored'], 3)} | {_f(_roc_auc(x), 2)} |")
    w("")
    pt = m["1d"]["perm_test"]
    p2 = m["corr2"]["perm_test"]
    w("Per-test permutation null (alpha=0.01 per test, tests every 20 steps, 99 permutations, uncalibrated for repeated testing, "
      f"{m['1d']['N_perm']} runs): realised per-test false-alarm rate on iid data {_f(pt['null']['per_test_rate_pre'], 3)}; share of null runs with at least one "
      f"alarm in the pre-change window {_f(pt['null']['per_run_alarm_pre'], 2)} (the multiple-testing inflation versus the per-test 0.01); share of runs alarming "
      f"after the change: mean shift {_f(pt['mean_shift']['per_run_alarm_post'], 2)}, variance shift {_f(pt['var_shift']['per_run_alarm_post'], 2)}, "
      f"tail-only shift {_f(pt['tail_shift']['per_run_alarm_post'], 2)}; 2-D correlation shift (joint-row permutation of the sliced W): "
      f"{_f(p2['corr_shift']['per_run_alarm_post'], 2)} (null per-run {_f(p2['null']['per_run_alarm_pre'], 2)}).\n")
    w("![detector ROC and delay](figures/wass_detector_roc_delay.png)\n")
    t1 = m["1d"]["scenarios"]
    best = lambda s: max(t1[s], key=lambda k: t1[s][k]["power"])  # noqa: E731
    w("Where W1 helps and where it does not (read from the table): " +
      "; ".join(f"{s}: best detector {best(s)} (power {_f(t1[s][best(s)]['power'], 2)}), W1 {_f(t1[s]['W1']['power'], 2)}, W1+CUSUM {_f(t1[s]['W1_CUSUM']['power'], 2)}"
                for s in t1) + ". W1 responds to any change of the marginal law (location, scale, correlation through projections) without needing to know which, "
      "but for a pure location or pure scale change the matched parametric test is at least as powerful; for a tail-only change with matched variance "
      "W1 is nearly blind because the L1 transport cost weights tails by their (small) probability mass. The 2-D/8-D correlation shift is invisible to all marginal "
      "tests by construction; sliced W1 sees it but the correlation-matrix test (the right parametric competitor) is clearly stronger.\n")

    # ------------------------------------------------------------------ 5. real market
    s = rm["metrics"]["sample"]
    rmm = rm["metrics"]
    w("### 5. Real data: does the rolling Wasserstein distance move before large US-market drawdowns?\n")
    w(f"Data: Kenneth French daily Mkt-RF (percent, {s['first_date']} to {s['last_date']}, {s['n_days']} days) for W1 and volatility; total market return "
      f"(Mkt-RF+RF) for drawdowns; VIX from FRED `VIXCLS` ({s['vix_first']} onward; {s['vix_nan_on_market_days_since_vix_start']} of {s['n_market_days_since_vix_start']} market days since then have no VIX value and stay NaN, nothing is filled). "
      f"Episodes are DERIVED from the data (no dates typed by hand) with a fixed bear-market rule: a decline of 20% from a peak opens an episode, a rally of "
      f"20% from the trough closes it: {rmm['n_episodes']} episodes (peak/trough/depth in the record; several cluster in 1929-1934 and 2000-2002 because the rule "
      "re-opens after 20% rallies, so the 'few independent crises' caveat applies in full). The scored statistic is W1 between the last 21 days and the previous 252 days "
      "(a 63-day window variant is reported as robustness); the baselines are 21- and 63-day realised volatility, the log ratio of 21- to 252-day volatility, "
      "and VIX. All scores are converted to expanding percentile ranks (rank among strictly past values, 5-year warm-up) so nothing uses future information. "
      "Target: an episode PEAK within the next 60 trading days (and a -10%-crossing within 60 days as a second target). Because a volatility score is mechanically high "
      "while the market is already falling, the main sample excludes days already in a causal drawdown of more than 10%.\n")
    w("**AUC (95% moving-block-bootstrap CI, block 120 days)**\n")
    w("| target | sample | days | positives | W1 | W1 (63d) | rv21 | rv63 | vol ratio | VIX | VIX ratio |")
    w("|---|---|---:|---:|---|---|---|---|---|---|---|")
    for key, tb in rmm["auc"].items():
        if "not_in_drawdown" not in key:
            continue
        t, smp, _ = key.split("|")
        a = tb["auc"]
        cells = [_ci(a[k]) if k in a else "-" for k in ("W1", "W1_63", "rv21", "rv63", "vol_ratio", "vix", "vix_ratio")]
        w(f"| {t} | {smp} | {tb['n_days']} | {tb['n_pos']} | " + " | ".join(cells) + " |")
    w("")
    dl = []
    for key in ("peak|1931+|not_in_drawdown", "peak|1991+|not_in_drawdown"):
        for dk, dv in rmm["auc"][key]["diff"].items():
            dl.append(f"{key.split('|')[1]} {dk}: {dv['diff']:+.3f} [{dv['lo']:+.3f}, {dv['hi']:+.3f}]")
    w("Paired AUC differences for the peak target (not-in-drawdown sample): " + "; ".join(dl) + ". An interval containing zero means no detectable advantage.\n")
    ol = rmm["oos_logit"]
    w(f"Out-of-sample expanding logistic regression (from 1950, refit yearly on rows whose labels were fully known): AUC volatility-only "
      f"{_ci(ol['auc']['vol_only'])}, volatility + W1 {_ci(ol['auc']['vol_plus_W1'])}, W1 only {_ci(ol['auc']['W1_only'])}; AUC gain from adding W1 "
      f"{ol['diff']['vol_plus_W1 - vol_only']['diff']:+.4f} [{ol['diff']['vol_plus_W1 - vol_only']['lo']:+.4f}, {ol['diff']['vol_plus_W1 - vol_only']['hi']:+.4f}].\n")
    w("**Alarms** (expanding 95th-percentile threshold, 60-day refractory period): an episode counts as detected early if an alarm event falls between 60 days "
      "before its peak and the day the drawdown first reaches -10%; delay = alarm minus peak in trading days (negative = before the peak). A false alarm is an event "
      "outside every [peak-60, trough] interval.\n")
    w("| sample | score | episodes scored | detected before -10% | detected by trough | median delay (early, days) | alarm events | false-alarm events | false alarms / year | days flagged |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for smp, d in rmm["alarms"].items():
        for k, a in d.items():
            de = [r["delay_early"] for r in a["episodes"] if r["delay_early"] is not None]
            w(f"| {smp} | {k} | {a['n_episodes_scored']} | {a['n_detected_early']} | {a['n_detected_by_trough']} | {_g(float(np.median(de)) if de else None, 3)} | "
              f"{a['n_events']} | {a['n_false_alarm_events']} | {_f(a['false_alarms_per_year'], 2)} | {_f(a['frac_days_flagged'], 3)} |")
    bn = rmm["block_null_check"]
    w("")
    w(f"Null validity check on the REAL series: per-test permutation p-values of W1 (21 vs 252 days) at alpha = 0.05 reject {_f(bn['block_1']['reject_rate'], 3)} of "
      f"{bn['block_1']['n_tests']} tests with iid permutations and {_f(bn['block_21']['reject_rate'], 3)} with 21-day block permutations (valid null: 0.05). "
      "Returns are not exchangeable between windows (volatility clustering), so a permutation threshold calibrated on iid data over-alarms on real data; "
      "this is why the real-data detector uses an expanding-percentile threshold whose alarm rate is fixed by construction instead.\n")
    w("![W series vs drawdowns and VIX](figures/wass_real_series.png)\n")
    w("![event study and AUC](figures/wass_event_study_auc.png)\n")

    # ------------------------------------------------------------------ 6. panel
    pm = rp["metrics"]
    w("### 6. Real data: sliced Wasserstein on the 48-industry panel\n")
    w(f"French 48 industry portfolios (daily, value-weighted, percent). In every window only industries with NO missing day in the {rp['config']['n_recent'] + rp['config']['n_ref']}-day "
      f"window are used ({pm['panel_dim']['min']} to {pm['panel_dim']['max']} industries; at least 10 required; first scored date {pm['panel_dim']['first_scored']}), "
      f"sliced W1 with {rp['config']['n_projections']} fixed random directions restricted to those columns. The dimension changes over time, so levels are not "
      f"strictly comparable across eras (expanding percentiles are used). Spearman correlation of the percentile scores of panel SW1 and market-only W1: {_f(pm['corr_pct_SW1_vs_W1'], 2)}.\n")
    w("| sample | days | positives | SW1 panel | W1 market | rv21 market | rv21 panel mean | vol ratio |")
    w("|---|---:|---:|---|---|---|---|---|")
    for key, tb in pm["auc"].items():
        a = tb["auc"]
        w(f"| {key.replace('|', ' / ')} | {tb['n_days']} | {tb['n_pos']} | " + " | ".join(_ci(a[k]) for k in ("SW1_panel", "W1", "rv21", "rv21_panel", "vol_ratio")) + " |")
    d1 = pm["auc"]["peak|not_in_drawdown"]["diff"]
    w("")
    w("Paired differences (not-in-drawdown): " + "; ".join(f"{k}: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" for k, v in d1.items()) +
      f". Expanding logistic: vol-only {_ci(pm['oos_logit']['auc']['vol_only'])}, vol + panel SW1 {_ci(pm['oos_logit']['auc']['vol_plus_SW1'])}.\n")
    w("![panel series](figures/wass_panel_series.png)\n")

    # ------------------------------------------------------------------ 7. TimesFM
    if tf:
        w("### 7. Real data (optional): W1 as a forecast-reliability monitor for TimesFM\n")
        tc = tf["config"]
        w(f"TimesFM 3.0 (zero-shot, context {tc['context_len']}) and an empirical-quantile baseline forecast the next-day French Mkt-RF from {tc['n_origins']} origins "
          f"(every 3rd trading day, {tc['first_origin']} to {tc['last_origin']}, after TimesFM's documented pretraining cutoffs; residual leakage is UNVERIFIED). The predictive law "
          f"of each origin is rebuilt from its nine deciles (linear interpolation, linear tail extension); the monitor is W1 between the equal-weight MIXTURE of the "
          f"last {tc['K_window']} predictive laws and the {tc['K_window']} realised outcomes. Representation error alone gives W1 around 0.1 return-sd units for a perfect Gaussian forecast.\n")
        w("| model | mean rolling W1 | mean pinball | 80% interval coverage | Spearman(W1, rolling pinball) | Spearman(W1, |coverage-0.8|) | Spearman(W1, realised mean |return|) |")
        w("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in tf["metrics"]["models"].items():
            w(f"| {k} | {_f(v['mean_w1'], 3)} | {_f(v['mean_pinball'], 3)} | {_f(v['coverage80'], 3)} | {_f(v['spearman_w1_vs_pinball'], 2)} | "
              f"{_f(v['spearman_w1_vs_abscov_err'], 2)} | {_f(v['spearman_w1_vs_realised_abs_return'], 2)} |")
        w("")
        w("Reading: rolling W1 of both models is almost perfectly rank-correlated with the realised mean absolute return of the window (columns above), i.e. on this "
          "target it mostly monitors the volatility regime that the forecasts under- or over-state; it is not shown to be a reliability signal beyond what rolling "
          "pinball loss or realised volatility already give, and 150 origins in about 21 months is a very small sample.\n")
        w("![TimesFM monitor](figures/wass_timesfm_monitor.png)\n")

    # ------------------------------------------------------------------ limits
    w("### Limits: where this does not work\n")
    w("- **Finite windows.** Empirical W1 between two windows is positively biased (decay about n^-1/2 in 1-D, much slower in 20-D); the null level depends on the window sizes, "
      "so thresholds must be calibrated for them. The iid-permutation null is invalid for returns (see the measured rejection rates above).\n"
      "- **Few crises.** The episode count is small and clustered (several episodes inside 1929-34 and 2000-02); block-bootstrap intervals widen accordingly "
      "and the VIX comparison rests on a handful of post-1990 episodes. AUCs near 0.5 are not distinguishable from no signal, and several comparisons were "
      "run (two targets, two samples, two window variants, several baselines): nothing here is corrected for multiple testing beyond reporting everything.\n"
      "- **W1 vs volatility.** A rolling W1 of daily returns is dominated by the change of scale, so on market data it is largely a volatility measure; where it does "
      "not beat realised volatility or VIX in the tables above, it adds no usable information for drawdown prediction.\n"
      "- **Look-ahead in labels.** Episode peaks/troughs are ex-post labels used only for scoring; the 20%/20% rule and the window lengths (21/252) were fixed before "
      "looking at results, but the choice of the 20% rule is itself a researcher degree of freedom.\n"
      "- **Sliced W** is a projection-averaged distance, not an estimator of W2; Monte-Carlo error decays like L^-1/2 and in 48-D short windows are very noisy. "
      "**Sinkhorn** is biased O(eps) and slow for small eps. **Barycenters** on a grid carry an entropic blur.\n"
      "- Economic interpretations are model analogies; synthetic results say nothing about markets.\n")
    return L
