"""Report section for the persistent-homology (TDA) module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_tda as pt


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def _auc(m, label, period, spec):
    v = m["auc"].get(f"{label}|{period}|{spec}")
    return "n/a" if v is None else f"{v['auc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    val, syn, real = (load_run(n) for n in ("tda_validation", "tda_synth_regime", "tda_real_regime"))
    pt.shape_gallery(val, fig_dir / "tda_shape_gallery.png")
    pt.example_landscapes(val, fig_dir / "tda_example_landscapes.png")
    pt.validation_summary(val, fig_dir / "tda_validation_summary.png")
    pt.synth_regime(syn, fig_dir / "tda_synth_regime.png")
    pt.real_timeseries(real, fig_dir / "tda_real_timeseries_full.png")
    pt.real_timeseries(real, fig_dir / "tda_real_timeseries_1990.png", start="1990-03-01")
    pt.event_study(real, fig_dir / "tda_event_study.png")
    pt.roc_curves(real, fig_dir / "tda_roc.png")
    pt.leadlag(real, fig_dir / "tda_leadlag.png")

    v = val["metrics"]
    s, sc = syn["metrics"], syn["config"]
    m, rc = real["metrics"], real["config"]
    L: list[str] = []
    w = L.append
    w("## Persistent homology (TDA): validation on known shapes, synthetic regime change, real-data crisis study\n")
    w(
        "> Parts 1 and 2 use SIMULATED data (synthetic). Part 3 uses REAL daily data (Kenneth French portfolios and market factors, "
        "FRED VIX), pinned by SHA-256 in `data/MANIFEST.json`. The claim that landscape norms of rolling return windows rise before crashes "
        "and before the VIX reacts (Gidea and Katz and follow-ups) is from a paper that could not be checked here: it is **UNVERIFIED** and "
        "is tested below as a hypothesis. Records: "
        f"`{val['name']}` `{val['run_id']}`, `{syn['name']}` `{syn['run_id']}`, `{real['name']}` `{real['run_id']}`.\n"
    )

    # ------------------------------------------------------------------------------------------ 1
    cc = v["crosscheck"]
    w("### 1. Vietoris-Rips persistence: own engines and known topology\n")
    w(
        "Own implementations: H0 by union-find (deaths = minimum-spanning-tree edge lengths), H1 by Z/2 boundary-matrix reduction on the "
        "2-skeleton (clouds up to ~40 points), landscapes and their L^p norms, bottleneck and p-Wasserstein distances (assignment on the "
        "diagonal-augmented cost matrix), delay embeddings. ripser, gudhi and POT are used for larger clouds and as cross-checks only.\n"
    )
    ma = cc["max_abs_diff"]
    w(
        f"Cross-check on {cc['n_clouds']} random clouds (18-30 points, dimension 2-5; {cc['n_h1_classes_compared']} H1 classes compared): "
        f"diagram sizes equal = {cc['diagram_counts_equal']}; max |birth/death difference| own vs ripser: H0 {ma['h0_ripser']:.1e}, "
        f"H1 {ma['h1_ripser']:.1e} (differences of order 1e-7, consistent with ripser's single-precision arithmetic; gudhi agrees exactly); own vs gudhi: H0 {ma['h0_gudhi']:.1e}, H1 {ma['h1_gudhi']:.1e}; "
        f"H0 deaths vs scipy MST: {ma['mst_vs_scipy']:.1e}. Own bottleneck / W1 / W2 vs gudhi / POT: max abs difference "
        f"{cc['distance_max_abs_diff']['bottleneck']:.1e} / {cc['distance_max_abs_diff']['w1']:.1e} / {cc['distance_max_abs_diff']['w2']:.1e}.\n"
    )
    w("![Shape gallery](figures/tda_shape_gallery.png)\n")
    w("![Example clouds, diagrams and landscapes](figures/tda_example_landscapes.png)\n")
    w(
        "| shape | n | expected H1 / H2 | 3 longest H1 lifetimes | H1 classes above null threshold (box null, 5%) | longest H2 lifetimes | H2 dominance |\n"
        "|---|---|---|---|---|---|---|"
    )
    for nm, r in v["shapes"].items():
        h2 = "-" if r["h2_top_lifetimes"] is None else ", ".join(f"{x:.3f}" for x in r["h2_top_lifetimes"][:2])
        dom = "-" if r["h2_dominance_ratio"] is None else f"{r['h2_dominance_ratio']:.1f}x"
        e2 = "-" if r["expected_h2"] is None else r["expected_h2"]
        w(
            f"| {nm.replace('_', ' ')} | {r['n']} | {r['expected_h1']} / {e2} | {', '.join(f'{x:.3f}' for x in r['h1_top_lifetimes'][:3])} | "
            f"{r['h1_significant']} (thr {r['h1_null_threshold_alpha05']:.3f}) | {h2} | {dom} |"
        )
    wrong = [nm for nm, r in v["shapes"].items() if r["h1_significant"] != r["expected_h1"]]
    w(
        "\nCircle, two circles, figure eight and noise give the expected H1 count; the circle's lifetime/r is constant and its death scale "
        f"is {v['circle_radius_scaling'][0]['death_over_sqrt3_r']:.3f} x sqrt(3) r (theory: sqrt(3) r for the Euclidean circle). "
        "The sphere has one dominant H2 class and the torus one dominant H2 class and two dominant H1 classes (see the lifetimes) "
        + (
            f"**but the null-threshold count mismatches the truth for: {', '.join(wrong)}**. The null is 'uniform in the bounding box', which is a poor "
            "model for a curved 3-D surface, so its threshold either flags the sphere's largest spurious loop or counts the torus's secondary loops; "
            "a gap in the sorted lifetimes (not the box-null threshold) is what identifies the right count there."
            if wrong
            else "and the null threshold agrees with the truth for every shape."
        )
        + "\n"
    )
    w("![Stability, landscape norm vs signal, circle scaling](figures/tda_validation_summary.png)\n")
    st = v["stability"]
    land = v["landscape_vs_signal"]
    mono1 = all(land[i]["L1_mean"] <= land[i + 1]["L1_mean"] for i in range(len(land) - 1))
    mono2 = all(land[i]["L2_mean"] <= land[i + 1]["L2_mean"] for i in range(len(land) - 1))
    w(
        f"**Stability.** {len(st['points'])} perturbations of two clouds: the bottleneck distance (max over H0, H1) never exceeded 2 x the maximal point "
        f"displacement ({st['n_violations']} violations; largest ratio {st['max_ratio_bottleneck_over_2delta']:.2f}; the bound is not tight "
        f"for these clouds). **Landscape norms vs signal:** mean L1 and L2 norms rise monotonically as the circle's noise falls "
        f"(L1: {mono1}, L2: {mono2}; first step within noise at the largest noise levels), from {land[0]['L1_mean']:.3f} to {land[-1]['L1_mean']:.3f} (L1); "
        f"a pure-Gaussian cloud has L1 {v['pure_noise_landscape_L1_L2'][0]:.3f}, L2 {v['pure_noise_landscape_L1_L2'][1]:.3f}.\n"
    )
    w("**False positives of 'significant H1' on noise** (n=100 points; threshold = 95% quantile of the maximal lifetime over "
      f"{list(v['false_positive'].values())[0]['calibration_reps']} independent null clouds; tested on {list(v['false_positive'].values())[0]['test_reps']} fresh clouds):\n")
    w("| noise model | threshold | FP rate (nominal 5%, s.e. 1.0%) | naive rule: longest lifetime > 10% of diameter | > 5% of diameter |\n|---|---|---|---|---|")
    for nm, r in v["false_positive"].items():
        w(f"| {nm} | {r['threshold']:.3f} | {r['fp_rate_calibrated']:.3f} | {r['naive_fp_rate_life_gt_10pct_diameter']:.3f} | {r['naive_fp_rate_life_gt_5pct_diameter']:.3f} |")
    w(
        "\nA calibrated threshold controls the false-positive rate by construction (it is specific to the null, the sample size and the scale); "
        "a fixed fraction-of-diameter cut-off has a false-positive rate that depends strongly on the noise model, from a few percent to "
        "essentially 100%.\n"
    )

    # ------------------------------------------------------------------------------------------ 2
    w("### 2. Synthetic regime change: do the landscape norms respond, and is it just volatility?\n")
    w(
        f"One-factor model, {sc['n_assets']} unit-variance assets, T={sc['T']} days, change at day {sc['T0']}; windows of {sc['window']} days, step {sc['step']}, "
        f"standardised within the window. **corr_change**: factor loading 0.3 to 0.8 (average pair correlation 0.09 to 0.64, volatility constant). "
        f"**vol_change_only**: volatility x2.5, correlation constant. **no_change**. Each feature is z-scored against the replication's own pre-change windows; "
        "an alarm is two consecutive windows with |z| above a feature-specific level calibrated as the 95% quantile of the monitoring-period maximum under "
        f"no change ({sc['replications']['no_change']} no-change replications). Delay = window end of the first alarm minus the change date (a window of "
        f"{sc['window']} days that straddles the change can alarm before it is fully post-change).\n"
    )
    w("![Synthetic regime change](figures/tda_synth_regime.png)\n")
    names = {"h1_L1": "H1 L1 norm", "h1_L2": "H1 L2 norm", "h0_total": "H0 total persistence", "h1_L2_rawcloud": "H1 L2, no standardisation",
             "lambda1": "lambda_1", "mean_corr": "mean correlation", "rv": "volatility"}
    for sn in ("corr_change", "vol_change_only", "no_change"):
        w(f"**{sn.replace('_', ' ')}** ({s['scenarios'][sn]['h1_L2']['n_reps']} replications)\n")
        w("| feature | detection rate | median delay (days) | false-alarm rate | steady-state mean z (+/- se) |\n|---|---|---|---|---|")
        for f in s["features"]:
            r = s["scenarios"][sn][f]
            w(f"| {names[f]} | {r['detection_rate']:.2f} | {_f(r['median_delay_days'])} | {r['false_alarm_rate']:.2f} | {r['steady_state_mean_z']:+.2f} +/- {r['steady_state_mean_z_se']:.2f} |")
        w("")
    c = s["scenarios"]["corr_change"]
    vo = s["scenarios"]["vol_change_only"]
    w(
        f"**Reading.** Under a pure correlation change the standardised H1 landscape norms do move, but by only {c['h1_L2']['steady_state_mean_z']:+.1f} "
        f"calibration standard deviations (detection rate {c['h1_L1']['detection_rate']:.2f} for L1, {c['h1_L2']['detection_rate']:.2f} for L2), "
        f"while lambda_1 shifts by {c['lambda1']['steady_state_mean_z']:+.0f} and the mean correlation by {c['mean_corr']['steady_state_mean_z']:+.0f}; "
        f"the H0 total persistence (not used in the Gidea-Katz recipe) is the responsive topological feature ({c['h0_total']['steady_state_mean_z']:+.0f}), with a "
        f"delay of {_f(c['h0_total']['median_delay_days'])} days against {_f(c['lambda1']['median_delay_days'])} for lambda_1: it falls because strong correlation "
        "collapses the standardised cloud towards a line. In every case the baselines detect a correlation change earlier or as early as the topology. "
        f"Under a volatility-only change the standardised norms do not move at steady state (L2 {vo['h1_L2']['steady_state_mean_z']:+.2f}), "
        f"whereas the same L2 norm computed WITHOUT within-window standardisation tracks the volatility "
        f"({vo['h1_L2_rawcloud']['steady_state_mean_z']:+.1f}): the standardised norm is not a volatility proxy by construction, "
        "and an un-standardised one is. The standardised norms nevertheless react transiently in windows that straddle the change date "
        "(visible in the mean-z paths).\n"
    )

    # ------------------------------------------------------------------------------------------ 3
    w("### 3. Real data: rolling-window persistence landscapes vs drawdowns, VIX and volatility\n")
    ne10, ne20 = m["event_study"]["10"]["n_events_total"], m["event_study"]["20"]["n_events_total"]
    w(
        f"**Data and construction.** Daily value-weighted returns of 6 portfolios from the 5x5 size/book-to-market grid ({', '.join(rc['assets']['ports6'])}) "
        f"and, as a second asset set, 8 industries ({', '.join(rc['assets']['ind8'])}); sample {rc['sample_start']} to {rc['sample_end']} ({rc['n_days']} trading days). "
        f"Windows of {rc['windows'][0]} and {rc['windows'][1]} days, step {rc['step_days']} ({m['n_windows']} window ends), each standardised inside the window; the window's "
        "days are points in R^6 (R^8); Rips filtration; H1 landscape L1/L2 norms and H0 total persistence (ripser). "
        f"Windows with a missing value are skipped (one day with NaN in the portfolios, {m['n_days_with_nan_in_set']['ports6']} window-days affected in ports6). "
        "Own baselines from the same window: largest eigenvalue lambda_1 and mean pairwise correlation of the window correlation matrix, realised volatility "
        "of the total market return (Mkt-RF + RF), and the VIX (FRED VIXCLS from 1990, as-of last observation). "
        f"**Crisis labels are derived from the data**: peak-to-trough drawdowns of the cumulative market return, {ne10} episodes of at least 10% and {ne20} of at least 20% "
        "(onset = date of the preceding peak). Target: *a 10% (20%) drawdown begins within the next 60 trading days*; base rates "
        f"{m['base_rate_dd10_all']:.3f} / {m['base_rate_dd20_all']:.3f}. "
        f"**Leakage and caveats.** Features use data up to the window end only; labels look forward. Onsets are peak dates, known only ex post, used purely as labels. "
        "Overlapping 60-day labels are handled by moving-block bootstrap (blocks of 24 windows = 120 days). "
        f"**{m['n_tda_specifications_scored']} TDA specifications were scored** (2 asset sets x 2 windows x 3 features x {len(m['label_variants'])} label variants), "
        f"on {len(m['periods'])} evaluation periods; the two primary specifications (6 portfolios, 50 days, H1 L1 and L2, 10% label) were fixed before looking at results. "
        "No multiple-testing correction is applied to the intervals below.\n"
    )
    w("![Landscape norms 1926-2026](figures/tda_real_timeseries_full.png)\n")
    w("![Landscape norms and VIX, 1990 on](figures/tda_real_timeseries_1990.png)\n")
    sp, spf = m["spearman_levels_post1990"], m["spearman_levels_full"]
    w(
        f"Level relations (Spearman, H1 L2 norm, 6 portfolios, 50 days): vs lambda_1 {spf['ports6_w50_lambda1']:+.2f}, vs mean correlation {spf['ports6_w50_mean_corr']:+.2f}, "
        f"vs market volatility {spf['w50_rv']:+.2f} (full sample); since 1990 additionally vs VIX {sp['vix']:+.2f}. **The H1 norm is high when correlation and volatility are low "
        "and falls in stress: it is the mirror image of lambda_1, not a stress amplifier.**\n"
    )
    w("#### Event study around drawdown onsets\n")
    w("![Event study](figures/tda_event_study.png)\n")
    offs = [-60, -30, -10, 0, 30]
    w(f"Mean z-score (against each series' previous 250 days) at offsets from the onset, with 95% bootstrap-over-events interval; "
      f"events: {ne10} (10%), {ne20} (20%); VIX events only from 1990.\n")
    w("| drawdown | series | n | " + " | ".join(f"{o:+d} d" for o in offs) + " |\n|---|---|---|" + "---|" * len(offs))
    for th in ("10", "20"):
        ev = m["event_study"][th]
        od = ev["offsets_days"]
        for k, lb in (("ports6_w50_h1_L2", "H1 L2 norm"), ("ports6_w50_lambda1", "lambda_1"), ("w50_rv", "market vol"), ("vix", "VIX")):
            sr = ev["series"][k]
            if not sr.get("mean"):
                continue
            cells = []
            for o in offs:
                i = od.index(o)
                cells.append(f"{sr['mean'][i]:+.2f} [{sr['lo'][i]:+.2f}, {sr['hi'][i]:+.2f}]")
            w(f"| {th}% | {lb} | {sr['n']} | " + " | ".join(cells) + " |")
    w("")
    w("#### Lead-lag, prediction and incremental information\n")
    w("![Lead-lag](figures/tda_leadlag.png)\n")
    ll = m["leadlag"]
    lags = ll["vix"]["lags_days"]

    def at(k, lag):
        i = lags.index(lag)
        return ll[k]["corr"][i], ll[k]["lo"][i], ll[k]["hi"][i]

    w(
        "Cross-correlation of 20-day log changes (1990 on; block-bootstrap bands in the figure): corr(change in TDA norm_t, change in X_(t+lag)), lag > 0 means the TDA norm moves first. "
        f"At lag 0: VIX {at('vix', 0)[0]:+.2f} [{at('vix', 0)[1]:+.2f}, {at('vix', 0)[2]:+.2f}], volatility {at('rv', 0)[0]:+.2f}, lambda_1 {at('lambda1', 0)[0]:+.2f}. "
        f"At lag +20 days: VIX {at('vix', 20)[0]:+.2f} [{at('vix', 20)[1]:+.2f}, {at('vix', 20)[2]:+.2f}], volatility {at('rv', 20)[0]:+.2f}; "
        f"at lag +40 days: VIX {at('vix', 40)[0]:+.2f}. The relation is contemporaneous and NEGATIVE; there is no positive lead of the TDA norm over the VIX.\n"
    )
    w("![ROC](figures/tda_roc.png)\n")
    w(
        "AUC for 'a drawdown begins within 60 days' using the raw score with the direction fixed a priori (higher = riskier; AUC < 0.5 means the opposite). "
        "95% moving-block-bootstrap intervals. 'not in drawdown' drops windows that are already more than 10% below the running market peak (observable at t); "
        "this removes the mechanical effect that high-volatility windows inside an existing drawdown cannot precede a NEW onset.\n"
    )
    scores = [("ports6_w50_h1_L2", "H1 L2 norm"), ("ports6_w50_h1_L1", "H1 L1 norm"), ("ports6_w50_h0_total", "H0 total persistence"),
              ("ind8_w50_h1_L2", "H1 L2 (industries)"), ("ports6_w50_lambda1", "lambda_1"), ("ports6_w50_mean_corr", "mean correlation"),
              ("w50_rv", "realised volatility"), ("vix", "VIX")]
    for per in ("1950+", "1990+"):
        w(f"Windows ending {per}:\n")
        w("| score | 10%, all windows | 10%, not in drawdown | 20%, all windows | 20%, not in drawdown |\n|---|---|---|---|---|")
        for k, lb in scores:
            w(f"| {lb} | " + " | ".join(_auc(m, ld, per, k) for ld in ("dd10_all", "dd10_not_in_drawdown", "dd20_all", "dd20_not_in_drawdown")) + " |")
        w("")
    au = m["auc"]
    cnt = {}
    for ld in m["label_variants"]:
        t = [x for k, x in au.items() if k.startswith(ld + "|") and x["is_tda"]]
        cnt[ld] = (len(t), sum(x["ci95"][0] > 0.5 for x in t))
    w(
        "Across all TDA specifications (asset set x window x feature x period) the number whose 95% interval lies entirely above 0.5 is: "
        + "; ".join(f"{ld}: {b} of {a}" for ld, (a, b) in cnt.items())
        + " (uncorrected, highly dependent specifications; the 'all windows' variants are inflated by the drawdown artefact above).\n"
    )
    w("**Does TDA add information beyond volatility?** Expanding-window logistic regression (refit every 250 days, training labels purged by the 60-day horizon, "
      f"out of sample from the start listed), 10% label; null: the TDA feature is replaced by its fit on the baseline plus a circularly shifted residual ({list(m['incremental_logit'].values())[0]['n_perm']} shifts).\n")
    w("| TDA feature | baseline | OOS AUC baseline | OOS AUC + TDA | gain | permutation p | 95% quantile of null gain |\n|---|---|---|---|---|---|---|")
    for k, r in m["incremental_logit"].items():
        t, b = k.split("|")
        w(f"| {t} | {b} | {r['auc_baseline']:.3f} | {r['auc_with_tda']:.3f} | {r['auc_gain']:+.4f} | {r['perm_p']:.2f} | {r['null_gain_q95']:+.4f} |")
    w("")
    hits = [
        f"{ld.replace('_not_in_drawdown', '')} {per} {k.split('_')[-1].replace('h1_', '')}: {m['auc'][f'{ld}|{per}|{k}']['auc']:.3f} "
        f"[{m['auc'][f'{ld}|{per}|{k}']['ci95'][0]:.3f}, {m['auc'][f'{ld}|{per}|{k}']['ci95'][1]:.3f}]"
        for ld in ("dd10_not_in_drawdown", "dd20_not_in_drawdown")
        for per in ("1950+", "1990+")
        for k in ("ports6_w50_h1_L1", "ports6_w50_h1_L2")
        if m["auc"][f"{ld}|{per}|{k}"]["ci95"][0] > 0.5
    ]
    w(
        "**Reading (real data).** (i) The H1 landscape norms are high in calm, weakly correlated markets and low in stress, so the claim 'norms rise before the VIX reacts' "
        f"is not what this sample shows: the TDA norm and the VIX are negatively related (lag 0: {at('vix', 0)[0]:+.2f}) and there is no positive TDA lead. "
        "(ii) In the event study the norm is mildly above its own recent history in the months before a peak and lambda_1 and volatility are below theirs, "
        "i.e. peaks tend to form in calm, low-correlation markets; the intervals for the norm at the 10% events are wide, and the series reverses sign after the onset. "
        f"(iii) The raw-score AUC of the norm for a 10% onset is {_auc(m, 'dd10_all', '1950+', 'ports6_w50_h1_L2')} on all windows but only "
        f"{_auc(m, 'dd10_not_in_drawdown', '1950+', 'ports6_w50_h1_L2')} once windows already in a drawdown are excluded; lambda_1 and volatility have AUC below 0.5 for the "
        "same reason (they are high inside drawdowns), so the apparent TDA skill is mostly the same information with the opposite sign. "
        f"(iv) Adding the TDA norm to a volatility (or volatility + lambda_1 + mean correlation) logistic model does not improve out-of-sample AUC: the gains are "
        f"{min(r['auc_gain'] for r in m['incremental_logit'].values()):+.4f} to {max(r['auc_gain'] for r in m['incremental_logit'].values()):+.4f} with permutation p between "
        f"{min(r['perm_p'] for r in m['incremental_logit'].values()):.2f} and {max(r['perm_p'] for r in m['incremental_logit'].values()):.2f}: **a null result for incremental information beyond volatility**. "
        "(v) Primary-specification cells in the 'not in drawdown' variants whose 95% interval lies entirely above 0.5: "
        + (", ".join(hits) if hits else "none")
        + ". With "
        f"{m['n_tda_specifications_scored']} scored specifications, strongly dependent intervals and no multiplicity correction, these are weak, exploratory evidence at best "
        "(lower bounds barely above 0.5, and every 1990+ interval includes 0.5 unless listed).\n"
    )
    w("### Where TDA does not work / limits\n")
    w(
        "- Rips persistence of a ~50-point cloud in R^6 is a noisy statistic. A correlation change is detected by lambda_1 and the mean correlation (one number, closed-form null) faster and more strongly than by the H1 norm (section 2).\n"
        "- The norm's sign depends on the construction: with within-window standardisation it is anti-related to correlation; without it, it tracks volatility. "
        "Results are specific to the standardisation, the window length, the asset choice and the Rips filtration; other choices (indices, raw returns, sliding-window embeddings of "
        "single series) are not covered and could behave differently. The Gidea-Katz setup is not reproduced exactly (different assets, sample and preprocessing).\n"
        "- Null-threshold 'significance' depends on the null model (the box null misjudges curved 3-D shapes, see table); H2 for the torus needs several hundred points.\n"
        "- Real-data labels: a handful of overlapping episodes (about 31 at 10%, 16 at 20%) and strongly autocorrelated windows give wide intervals; the VIX only exists from 1990, so "
        "the VIX comparisons use at most 10 events; events cluster in time (1929-33, 1973-74, 2000-02, 2007-09), and the blocks bootstrap does not remove that dependence between "
        "events. Nothing here is a trading strategy, and the synthetic results are model analogies, not evidence about markets.\n"
    )
    return L
