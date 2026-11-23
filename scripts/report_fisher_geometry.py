"""Report section for the Fisher information / information geometry module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_fisher_geometry as pf


def _g(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}g}"


def _verdict(est, lo, hi):
    if lo > 0:
        return "interval above 0"
    if hi < 0:
        return "interval below 0"
    return "interval contains 0"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    val, cr, idn = load_run("fisher_validation"), load_run("fisher_cramer_rao"), load_run("fisher_identification")
    geo, ng = load_run("fisher_geometry"), load_run("fisher_natural_gradient")
    syn, real = load_run("fisher_trigger_synthetic"), load_run("fisher_real_trigger")

    pf.info_spectra(idn, fig_dir / "fisher_spectra.png")
    pf.cramer_rao(cr, fig_dir / "fisher_cramer_rao.png")
    pf.geodesics(geo, fig_dir / "fisher_geodesics.png")
    pf.natural_gradient(ng, fig_dir / "fisher_natural_gradient.png")
    pf.trigger_synthetic(syn, fig_dir / "fisher_trigger_synthetic.png")
    pf.trigger_example(syn, fig_dir / "fisher_trigger_examples.png")
    pf.trigger_real(real, fig_dir / "fisher_trigger_real.png")
    pf.risk_coverage(real, fig_dir / "fisher_risk_coverage.png")
    pf.risk_coverage_gain(real, fig_dir / "fisher_risk_coverage_gain.png")

    L: list[str] = []
    w = L.append
    v, g, rm, rc = val["metrics"], geo["metrics"], real["metrics"], real["metrics"]["risk_coverage"]
    cfg, tc = real["config"], real["config"]["trigger"]
    w("## Fisher information, information geometry and a Fisher-based ABSTAIN trigger\n")
    w(
        "> SYNTHETIC records (`fisher_validation`, `fisher_cramer_rao`, `fisher_identification`, `fisher_geometry`, "
        "`fisher_natural_gradient`, `fisher_trigger_synthetic`) use simulators with known truth. The single REAL record "
        "(`fisher_real_trigger`) uses the pinned Fama-French daily US market excess return and FRED VIXCLS (descriptive only). "
        "Nothing here is investment advice; the economic readings are model analogies.\n"
    )
    w("### 1. Validation against known answers\n")
    w(
        f"The jax likelihoods agree with the numpy modules to rounding (max relative difference: GARCH {_g(v['garch_ll_max_rel_diff'])}, "
        f"Hawkes {_g(v['hawkes_ll_max_rel_diff'])}, Markov switching {_g(v['ms_ll_max_rel_diff'])}). Autodiff observed information of the "
        f"Gaussian at the MLE equals the analytic n*diag(1/s2, 1/(2 s2^2)) (max relative difference {_g(v['gaussian_observed_vs_analytic_max_rel'])}); "
        "exponential, Poisson and Bernoulli observed information match their closed forms "
        f"({', '.join(f'{k}: {_g(a)} vs {_g(b)}' for k, (a, b) in v['expfam'].items())}). Monte Carlo expected information E[ss'] "
        f"matches the analytic Gaussian and AR(1) matrices (largest |z| over entries: {_g(float(np.max(np.abs(v['gaussian_mc']['z_scores']))))} and "
        f"{_g(float(np.max(np.abs(v['ar1_mc']['z_scores']))))}) and the information equality E[ss'] = E[-H] holds for GARCH "
        f"(largest |z| {_g(float(np.max(np.abs(v['garch_information_equality']['z_scores']))))}).\n"
    )
    w("### 2. Cramer-Rao: inverse Fisher information against the simulated covariance of the MLE\n")
    w("Ratio = simulated var(MLE) / (F^-1)_jj; 1 = efficient. MLE started at the truth (no global search), so this says nothing about local optima. Hawkes and MS use Monte Carlo F.\n")
    w("| model | n | reps | parameter | ratio | 95% sampling band | bias | converged |")
    w("|---|---|---|---|---|---|---|---|")
    for k, d in cr["metrics"].items():
        for i, nm in enumerate(d["names"]):
            er, se = d["efficiency_ratio"][i], d["ratio_se"][i]
            w(f"| {k} | {_g(d['n'])} | {d['n_rep']} | {nm} | {_g(er)} | {_g(er - 1.96 * se)} .. {_g(er + 1.96 * se)} | {_g(d['bias'][i])} | {_g(d['converged_fraction'])} |")
    w("\n![Cramer-Rao efficiency](figures/fisher_cramer_rao.png)\n")
    w("### 3. Identification failure: spectrum, condition number, sloppiness\n")
    w("Condition numbers of the log-parameter information (unit-free) and the spread log10(lmax/lmin). Per-time information for Hawkes (T = %s), n = 1500 for MS, n = 1000 for GARCH.\n" % _g(idn["metrics"]["hawkes"][0]["T"]))
    w("| model | setting | log10 cond (log-params) | log10 cond (raw) | Cramer-Rao sd of key quantity |")
    w("|---|---|---|---|---|")
    for h in idn["metrics"]["hawkes"]:
        w(f"| Hawkes | branching ratio {h['branching']} | {_g(h['log']['log10_cond'])} | {_g(h['raw']['log10_cond'])} | sd(n_hat) = {_g(h['sd_branching_T'])} |")
    for h in idn["metrics"]["ms2"]:
        w(f"| 2-regime MS | mean separation {h['separation']} sd | n/a | {_g(h['spectrum']['log10_cond'])} | sd(mu1) = {_g(h['crb_sd'][0])} |")
    for h in idn["metrics"]["garch"]:
        w(f"| GARCH(1,1) | persistence {h['persistence']} | {_g(h['log']['log10_cond'])} | {_g(h['raw']['log10_cond'])} | sd(alpha+beta) = {_g(h['crb_sd_persistence'])} |")
    w("\nCondition numbers depend on the parameterisation (raw vs log), so both are shown; a monotone rise is not guaranteed in either (see the table), and with Monte Carlo F the smallest eigenvalues of an ill-conditioned matrix are themselves noisy.\n")
    w("![Information spectra](figures/fisher_spectra.png)\n")
    w("### 4. Information geometry\n")
    jf = g["jeffreys"]
    w(
        f"Fisher-Rao geodesics of the Gaussian family: the closed-form distance sqrt(2) arccosh(1 + (dmu^2/2 + dsigma^2)/(2 s1 s2)) matches numerical integration of the "
        f"geodesic ODE (Christoffel symbols by autodiff of the metric) to {_g(g['geodesic_max_abs_error'])} over {len(g['fans'])} geodesics. The same displacement of the mean has Fisher-Rao length "
        f"{_g(g['scale_vs_location']['d_mu_at_sigma_0.1'])} at sigma = 0.1 and {_g(g['scale_vs_location']['d_mu_at_sigma_2'])} at sigma = 2. "
        f"KL(theta, theta+d) / (0.5 d'Fd) tends to 1 with relative error of order {_g(g['local_kl_order'])} in |d| (fitted log-log slope). "
        f"Jeffreys prior: Gaussian density in sigma^2 {_g(jf['gauss_sigma2_density'], 6)} (closed form {_g(jf['closed_form'], 6)}), transformed to sigma {_g(jf['transformed'], 6)} vs direct {_g(jf['gauss_sigma_density'], 6)}; "
        f"Bernoulli normaliser {_g(jf['bernoulli_normaliser'], 8)} vs pi {_g(jf['pi'], 8)}.\n"
    )
    w("![Geodesics](figures/fisher_geodesics.png)\n")
    w("Natural gradient (Fisher scoring) against gradient descent with step 1/L on a logistic MLE with correlated regressors of very different scales:\n")
    w("| target cond | Fisher cond | GD iterations | GD converged | natural-gradient iterations |")
    w("|---|---|---|---|---|")
    for r in ng["metrics"]["runs"]:
        w(f"| {_g(r['cond_target'])} | {_g(r['fisher_cond'])} | {r['gd_iterations']} | {r['gd_converged']} | {r['ng_iterations']} |")
    w(f"\n(GD cap {ng['config']['gd_cap']} iterations; `False` means it had not reached the tolerance. For logistic regression the natural gradient is Newton's method, so its speed here is the textbook case, not a general claim.)\n")
    w("![Natural gradient](figures/fisher_natural_gradient.png)\n")

    w("### 5. The ABSTAIN trigger\n")
    w(
        "Definition (fixed before any real-data result was seen; full text in the module docstring of `axiom/geometry/fisher.py`): at the close of each day fit a zero-mean normal GARCH(1,1) to the trailing "
        f"{tc['window']} observations (standardised by the window mean and sd), recompute every {tc['step']} days, and take from the autodiff observed information "
        "**T1** = log10 condition number in log-parameters (primary), **T2** = log10 trace of the inverse information of (alpha, beta), **T3** = log10 delta-method variance of alpha+beta. "
        f"Trigger = median/MAD z-score against the previous {tc['ref_len']} refits (~{tc['ref_len'] * tc['step']} days) above {tc['z_threshold']}. No parameter was tuned.\n"
    )
    w("#### 5a. Synthetic: known changes\n")
    sc = syn["config"]
    w(f"GARCH(1,1) series, n = {sc['n']}, change at {sc['change_at']}, {sc['reps']} replications per scenario; unconditional variance held at 1 except `level_shift` (x3). `param_shift`: (alpha, beta) 0.08/0.90 -> 0.15/0.80. `drift_critical`: persistence 0.98 -> 0.998 over 1000 obs. `vol` = same rule on log realised variance (baseline).\n")
    w("| scenario | statistic | detection rate | median delay | false-alarm rate before change | any false alarm before change | alarm rate after change |")
    w("|---|---|---|---|---|---|---|")
    for s in sc["scenarios"]:
        for k in ("T1", "T2", "T3", "vol"):
            d = syn["metrics"][s][k]
            w(f"| {s} | {k} | {_g(d['detection_rate'])} | {_g(d['median_delay'])} | {_g(d['pre_alarm_rate'])} | {_g(d['pre_any_alarm_rate'])} | {_g(d['post_alarm_rate'])} |")
    w("\nIn the `null` scenario the post-change columns are simply the same stationary process again, so they are additional false-alarm estimates. A well-calibrated one-sided z > 3 alarm would fire on well under 1% of refits; the rates above are what the pre-registered threshold actually delivers.\n")
    w("![Synthetic detection](figures/fisher_trigger_synthetic.png)\n")
    w("![Example paths](figures/fisher_trigger_examples.png)\n")

    w("#### 5b. Real data: daily US market excess return\n")
    w(
        f"Data: {cfg['dataset']}, sample {cfg['sample']} ({cfg['n_days']} days); evaluation origins {cfg['eval_window']} ({cfg['eval_origin_days']} days, after the warm-up of the window, the reference period and the first GARCH fit). "
        f"Targets: {cfg['outcomes']}. QLIKE: {cfg['qlike']}. Forecast model: expanding-window GARCH(1,1)-normal, parameters re-estimated on all data up to the refit date, forecast for the next day only. "
        f"Leakage: {cfg['leakage']}\n"
    )
    w(f"Multiple comparisons: {cfg['multiple_comparisons']}.\n")
    f20 = cfg["fracs"].index(0.2) if 0.2 in cfg["fracs"] else int(np.argmin(np.abs(np.array(cfg["fracs"]) - 0.2)))
    q = rc["qlike"]
    prim = q["scores"]["T1"]
    w(
        f"**Primary cell** (T1, next-day QLIKE, abstain on the top 20% of days): mean QLIKE on all {q['n']} days {_g(q['mean_loss_all'], 4)}; "
        f"abstaining on T1 changes it by {_g(-prim['gain'][f20], 3)} (90% interval {_g(-prim['gain_hi'][f20], 3)} .. {_g(-prim['gain_lo'][f20], 3)}); "
        f"gain of T1 minus gain of trailing 21-day volatility = {_g(prim['gain_minus_ref'][f20], 3)} "
        f"(90% interval {_g(prim['gain_minus_ref_lo'][f20], 3)} .. {_g(prim['gain_minus_ref_hi'][f20], 3)}; {_verdict(prim['gain_minus_ref'][f20], prim['gain_minus_ref_lo'][f20], prim['gain_minus_ref_hi'][f20])}). "
        "Positive gain = the loss on the answered days falls when abstaining.\n"
    )
    w("Loss drop when abstaining on the top 20% (gain = mean loss on all days minus mean loss on answered days; 90% block-bootstrap interval, 60-day blocks), and gain minus the volatility baseline:\n")
    w("| outcome | score | gain | 90% interval | gain - gain(vol21) | 90% interval | vs 0 |")
    w("|---|---|---|---|---|---|---|")
    for lk in ("qlike", "fwd_vol", "fwd_dd"):
        r = rc[lk]
        for sk in ("T1", "T2", "T3", "volz", "vol21", "garchvol"):
            d = r["scores"][sk]
            if sk == "vol21":
                w(f"| {lk} | {sk} (reference) | {_g(d['gain'][f20])} | {_g(d['gain_lo'][f20])} .. {_g(d['gain_hi'][f20])} | - | - | - |")
            else:
                w(f"| {lk} | {sk} | {_g(d['gain'][f20])} | {_g(d['gain_lo'][f20])} .. {_g(d['gain_hi'][f20])} | {_g(d['gain_minus_ref'][f20])} | {_g(d['gain_minus_ref_lo'][f20])} .. {_g(d['gain_minus_ref_hi'][f20])} | {_verdict(d['gain_minus_ref'][f20], d['gain_minus_ref_lo'][f20], d['gain_minus_ref_hi'][f20])} |")
    w("\nSpearman correlation of the score with the outcome, and partial Spearman controlling for trailing 21-day volatility (90% block-bootstrap intervals):\n")
    w("| outcome | score | Spearman | partial given vol21 | 90% interval of partial |")
    w("|---|---|---|---|---|")
    for lk, d in rm["correlations"].items():
        for sk, c in d.items():
            w(f"| {lk} | {sk} | {_g(c['spearman_x_y']['est'])} | {_g(c['partial_x_y_given_z']['est'])} | {_g(c['partial_x_y_given_z']['lo'])} .. {_g(c['partial_x_y_given_z']['hi'])} |")
    w("\nSubperiods (abstain 20%, next-day QLIKE; gain of T1 minus gain of vol21):\n")
    w("| period | days | gain(T1) | gain(T1) - gain(vol21) | 90% interval |")
    w("|---|---|---|---|---|")
    for nm, r in rm["subperiods"].items():
        d = r["scores"]["T1"]
        w(f"| {nm} | {r['n']} | {_g(d['gain'][f20])} | {_g(d['gain_minus_ref'][f20])} | {_g(d['gain_minus_ref_lo'][f20])} .. {_g(d['gain_minus_ref_hi'][f20])} |")
    w(f"\nRelation to implied volatility (descriptive, {rm['vix_descriptive']['n']} days with VIX): Spearman(T1, log VIX) = {_g(rm['vix_descriptive']['spearman_T1_vs_logVIX'])}, Spearman(vol21, log VIX) = {_g(rm['vix_descriptive']['spearman_vol21_vs_logVIX'])}.\n")
    w("Drawdown episodes (peak-to-recovery depth >= 20%, derived from the data) and whether an alarm (z > 3) occurred in the 63 trading days up to the first day the drawdown reached 10% (only episodes whose onset is inside the evaluation window):\n")
    w("| peak | onset (-10%) | trough | depth | T1 fired | T2 fired | T3 fired | vol-z fired |")
    w("|---|---|---|---|---|---|---|---|")
    for e in rm["drawdown_events"]:
        w(f"| {e['peak_date']} | {e['onset_date']} | {e['trough_date']} | {_g(e['depth'], 2)} | {e['fired_T1']} | {e['fired_T2']} | {e['fired_T3']} | {e['fired_volz']} |")
    b = rm["alarm_base_rates"]
    w("\nBase rates over evaluation days (fraction of days with an alarm; fraction of all 63-day windows that contain an alarm): " + "; ".join(f"{k}: {_g(v['alarm_day_fraction'])}, {_g(v['any_alarm_in_63d_window_fraction'])}" for k, v in b.items()) + ".\n")
    w("![Trigger series](figures/fisher_trigger_real.png)\n")
    w("![Risk-coverage](figures/fisher_risk_coverage.png)\n")
    w("![Gain over volatility baseline](figures/fisher_risk_coverage_gain.png)\n")
    w("#### Where it does not work / limits\n")
    w(
        "(i) The statistic is computed from a misspecified model (normal GARCH on heavy-tailed returns): observed information measures quasi-likelihood curvature, not the QMLE sampling variance, and it hits parameter boundaries "
        "(alpha near 0 makes the log-parameter conditioning explode), which makes T1 heavy-tailed; a median/MAD z-score then fires far more often than its nominal rate, as the synthetic null shows. "
        "(ii) The statistic is entangled with the volatility level of the window, so the relevant comparison is the volatility baseline, not a random one; read the 'vs 0' column, and treat every interval as exploratory except the one primary cell. "
        "(iii) Only one asset (US market), one refit grid (20 days, so values are up to 19 days stale), one window (500) and one threshold were run; changing them is a new comparison that this report does not correct for. "
        "(iv) Large drawdown episodes are few (about a dozen in a century, overlapping in time, with the earliest before the evaluation window), so the event table has almost no statistical power; day-level losses are heavy-tailed and autocorrelated and the block bootstrap with 60-day blocks is an approximation. "
        "(v) The Cramer-Rao study starts the optimiser at the truth and uses Monte Carlo F for GARCH, Hawkes and MS; for ill-conditioned F the smallest eigenvalues are noisy. "
        "(vi) The ABSTAIN signal is evaluated only as a loss-ranking device for one variance-forecast model; no decision engine, costs or portfolio is involved. "
        "(vii) Fama-French returns are a revised research dataset (not real-time vintages) and pre-1952 daily data have known quality limits (UNVERIFIED here).\n"
    )
    return L
