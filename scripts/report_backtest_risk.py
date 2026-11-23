"""Report section for the backtest-validation / tail-risk module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_backtest_risk as pb


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def _p(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    names = ["btr_engine_validation", "btr_validation_sharpe", "btr_validation_cv", "btr_validation_evt", "btr_validation_varbt",
             "btr_validation_copula", "btr_real_multiple_testing", "btr_real_classic_strategies", "btr_real_evt_market",
             "btr_real_var_backtest", "btr_real_tail_dependence"]
    R = {n: load_run(n) for n in names}
    eng, shp, cv, ev, vb, cop, mt, cl, em, var, td = (R[n] for n in names)

    pb.expected_max_sharpe(shp, fig_dir / "btr_expected_max_sharpe.png")
    pb.leakage_bars(cv, fig_dir / "btr_cv_leakage.png")
    pb.evt_diagnostics(ev, fig_dir / "btr_evt_sim_diagnostics.png", source="sim")
    pb.evt_diagnostics(em, fig_dir / "btr_evt_market_diagnostics.png", source="market")
    pb.return_level(em, fig_dir / "btr_return_levels.png")
    pb.var_violations(var, fig_dir / "btr_var_violations.png")
    pb.sharpe_distribution(mt, fig_dir / "btr_sharpe_distribution.png")
    pb.pbo_logits(mt, shp, fig_dir / "btr_pbo_logits.png")
    pb.copula_tail(td, fig_dir / "btr_copula_tail_usd.png", "MKT_vs_negUSD", "raw")
    pb.equity_curves(cl, fig_dir / "btr_equity_curves.png")

    L: list[str] = []
    w = L.append
    w("## Backtesting, validation of backtests, tail risk and copulas (Phase 3)\n")
    w(
        "> Research code, NOT investment advice. Sections 1-3 use SIMULATED data with known truth (synthetic records "
        f"`{'`, `'.join(n for n in names[:6])}`). Section 4 uses REAL public data through `axiom.data` only (records "
        f"`{'`, `'.join(n for n in names[6:])}`, hashes pinned in `data/MANIFEST.json`). Literature formulas "
        "(Bailey & Lopez de Prado PSR/DSR/PBO, Kupiec, Christoffersen, Acerbi-Szekely, Hill, Politis-Romano, ...) were implemented from "
        "memory: all attributions are UNVERIFIED; the implementations are validated by simulation below.\n"
    )

    # ------------------------------------------------------------------ 1 engine
    e = eng["metrics"]
    w("### 1. Backtest engine: analytic validation\n")
    w(
        "Weights decided at the close of day t are applied to the returns of day t+1; the engine additionally re-evaluates the weights "
        "function on truncated histories and raises `LookAheadError` if any past weight changes (prefix invariance). Costs: proportional bps "
        "x turnover plus an optional quadratic impact term; leverage/short/per-asset caps; cash earns rf; financing spread above 100% long.\n"
    )
    w("| check | result |\n|---|---|")
    w(f"| constant weights = closed form `w.r_t` (max abs error) | {e['max_err_constant_weights']:.2e} |")
    w(f"| gross - net = cost x lagged turnover (max abs error) | {e['max_err_cost_identity']:.2e} |")
    w(f"| zero signal earns exactly rf (max abs error) | {e['max_err_zero_signal_rf']:.2e} |")
    for k, v in e["lookahead_caught"].items():
        w(f"| deliberate look-ahead `{k}` caught | {v} |")
    w(f"| (Sharpe the uncaught `shift(-1)` peeker would have reported) | {_f(e['sharpe_of_uncaught_peeker_annualised'], 3)} |")
    for phi, h in e["hac_vs_sampling_sd"].items():
        w(f"| Sharpe HAC SE vs sampling sd, AR(1) phi={phi}, T={e['hac_T']}, {e['hac_reps']} reps | mean HAC SE {h['mean_hac_se']:.4f} vs MC sd {h['mc_sd_sr']:.4f} |")
    w("\nLimit: a weights function that reads the future from a closure over the original array (not from its argument) cannot be detected by any black-box test.\n")

    # ------------------------------------------------------------------ 2 validation
    s = shp["metrics"]
    c = cv["metrics"]
    w("### 2. Validation methods (simulation checks)\n")
    w("**Purged / embargoed CV and CPCV.** Overlapping labels y_i = W[i+H]-W[i] (H=20) on a random walk are pure noise with respect to a time-index "
      "feature, but a 1-nearest-neighbour model can memorise neighbours' overlapping labels. Naive K-fold reports a positive R^2 (leak); purging removes it:\n")
    w("| scheme | mean CV R^2 | min | max |\n|---|---|---|---|")
    for k, v in c["r2_oos"].items():
        import numpy as np

        w(f"| {k} | {np.mean(v):.3f} | {np.min(v):.3f} | {np.max(v):.3f} |")
    w(f"\nCPCV with N={c['cpcv']['N']}, k={c['cpcv']['k']}: {c['cpcv']['n_splits']} splits, {c['cpcv']['n_paths']} backtest paths (C(N-1,k-1)).\n")
    w("![leakage](figures/btr_cv_leakage.png)\n")
    w("**Expected maximum Sharpe** of N zero-skill strategies (T=%d): extreme-value formula vs Monte Carlo vs exact normal order-statistic mean.\n" % s["T_expected_max"])
    w("| N | MC mean (se) | formula | exact normal |\n|---|---|---|---|")
    for x in s["expected_max"]:
        w(f"| {x['N']} | {x['mc_mean']:.4f} ({x['mc_se']:.4f}) | {x['formula']:.4f} | {x['exact_normal']:.4f} |")
    w("\n![emax](figures/btr_expected_max_sharpe.png)\n")
    w("**PSR/DSR calibration** (rejection rate of the null SR=0 at nominal 5%; binomial se of a rate is about " + _f((0.05 * 0.95 / min(v["R"] for v in s["psr_calibration"].values())) ** 0.5, 2) + " at the smallest R used):\n")
    w("| data | PSR, estimated skew/kurtosis | PSR assuming normal |\n|---|---|---|")
    for k, v in s["psr_calibration"].items():
        w(f"| {k} | {v['rej_psr_estimated_moments']:.3f} | {v['rej_psr_assuming_normal']:.3f} |")
    w("\nSelect the best of N null strategies, then test it:\n")
    w("| N | raw PSR rejects | DSR rejects |\n|---|---|---|")
    for k, v in s["dsr_selection"].items():
        w(f"| {k} | {v['rej_best_raw_psr']:.3f} | {v['rej_best_dsr']:.3f} |")
    pn = s["pbo_noise"]
    w(f"\n**PBO (CSCV, S={pn['S']}, N={pn['N']} strategies, T={pn['T']}).** Pure noise: mean PBO {pn['mean']:.3f} (sd across datasets {pn['sd']:.3f}; "
      "CSCV is biased slightly above or around 0.5 for noise). With one strategy given a known daily Sharpe edge: "
      + "; ".join(f"edge {k}: PBO {v['mean']:.3f}" for k, v in s["pbo_edge"].items()) + ".\n")
    w("Minimum track record length for PSR(0)>=0.95 (years): " + "; ".join(
        f"SR {m['sr_annual']:g}: {m['min_trl_years_normal']:.1f} (normal), {m['min_trl_years_skew-0.8_kurt9']:.1f} (skew -0.8, kurt 9)" for m in s["min_trl"]) + ".\n")
    w(f"Stationary-bootstrap 95% Sharpe CI coverage (T=500, {s['bootstrap_reps']} reps): " + ", ".join(f"AR(1) phi={k}: {v:.3f}" for k, v in s["bootstrap_coverage_95"].items()) + ".\n")

    # ------------------------------------------------------------------ 3 tail risk validation
    g, t, hl = ev["metrics"]["gpd_recovery"], ev["metrics"]["student_t_pot"], ev["metrics"]["hill"]
    h = vb["metrics"]["hit_tests"]
    z = vb["metrics"]["z2"]
    cm = cop["metrics"]
    w("### 3. Tail-risk toolkit: validation on simulated data\n")
    w(f"**GPD MLE** (truth xi={g['truth']['xi']}, beta={g['truth']['beta']}, n={g['n']}, {g['R']} reps): mean xi_hat {g['xi_mean']:.3f} "
      f"(sd {g['xi_sd']:.3f} vs asymptotic {g['xi_sd_theory']:.3f}), mean beta_hat {g['beta_mean']:.3f}; Wald 95% coverage for xi {g['xi_wald_coverage']:.3f}.\n")
    w(f"**POT on Student-t({t['nu']})** (n={t['n']}, tail prob {t['p']}, {t['R']} reps; true xi=1/nu={t['true_xi']:.2f}): mean xi_hat {t['xi_mean']:.3f} "
      "(negative second-order bias: t is only slowly GPD-like). "
      f"True VaR {t['true_var']:.3f}, ES {t['true_es']:.3f}. POT VaR mean {t['pot_var_mean']:.3f} (RMSE {t['pot_var_rmse']:.3f}), "
      f"ES mean {t['pot_es_mean']:.3f} (RMSE {t['pot_es_rmse']:.3f}); historical RMSE VaR {t['hist_var_rmse']:.3f}, ES {t['hist_es_rmse']:.3f}; "
      f"normal-fit VaR/ES mean {t['normal_var_mean']:.3f}/{t['normal_es_mean']:.3f}; delta-method VaR 95% CI coverage {t['var_ci_coverage_95']:.3f}. "
      f"Hill (Pareto alpha={hl['alpha']}, k={hl['k']}): xi_hat {hl['xi_mean']:.3f} vs {hl['xi_true']:.3f}, sampling sd {hl['xi_sd']:.4f} vs reported SE {hl['se_reported']:.4f}.\n")
    w("![evt sim](figures/btr_evt_sim_diagnostics.png)\n")
    ks = h["size_kupiec_ind_cc"]
    w(f"**VaR backtests: size and power** (hits Bernoulli({h['p']}), n={h['n']}, {h['R']} reps, nominal 5%): Kupiec size {ks[0]:.3f}, Christoffersen "
      f"independence size {ks[1]:.3f} (oversized: too few joint-hit transitions for the chi2 limit), conditional-coverage size {ks[2]:.3f}. Power: Kupiec vs true rate 0.08 "
      f"{h['power_kupiec_true_rate_0.08']:.3f}; for Markov-clustered hits with the right unconditional rate: independence test rejects {h['markov_clustering']['ind_reject']:.3f}, "
      f"Kupiec {h['markov_clustering']['kupiec_reject']:.3f}. Acerbi-Szekely Z2 (one-sided MC p-value): size {z['size_t4_p5pct']:.3f}; power of unit-variance normal forecasts at 1% against t(3) data {z['power_normal_vs_t3_p1pct']:.3f}.\n")
    w(f"**Pipeline on simulated GARCH(1,1)-t5 returns** ({vb['metrics']['pipeline_reps']} datasets x {vb['metrics']['pipeline_forecasts_per_rep']} forecasts, target 1% violations):\n")
    w("| method | mean violation rate | Kupiec rejects | cond. coverage rejects | Z2 rejects | mean Z2 |\n|---|---|---|---|---|---|")
    for k, v in vb["metrics"]["garch_t5_pipeline"].items():
        w(f"| {pb.METHOD_LABEL[k]} | {v['mean_violation_rate']:.4f} | {v['kupiec_reject_rate_5pct']:.2f} | {v['cc_reject_rate_5pct']:.2f} | {v['z2_reject_rate_5pct']:.2f} | {v['mean_z2']:.3f} |")
    w("\n**Copulas** (bivariate; n=%d, %d reps): " % (cm["n"], cm["reps"]) + "; ".join(
        f"{fam}: " + ", ".join(f"{k} {v['mean']:.3f} (sd {v['sd']:.3f}) vs truth {r['truth'][k]}" for k, v in r.items() if k != "truth") for fam, r in cm["recovery"].items()) + ".\n")
    lr = cm["lr_gaussian_vs_t"]
    w(f"LR test Gaussian vs t copula (n={lr['n']}, {lr['reps']} reps): size under Gaussian data {lr['size_5pct']:.3f}, power under t(4) data {lr['power_t4']:.3f}. "
      "AIC selection among {Gaussian, t, Clayton} (fraction picked; rows = true family): " + "; ".join(
          f"{k}: " + ", ".join(f"{a} {b:.2f}" for a, b in v.items()) for k, v in cm["aic_selection"].items()) + ". "
      "Model tail dependence vs simulated finite-q coefficients: " + "; ".join(
          f"{x['family']} lambda_L {x['lambda_L_theory']:.3f} vs empirical q=0.005/0.01/0.05: " + "/".join(f"{y:.3f}" for y in x["empirical_q"]["lower"]) for x in cm["tail_dependence_check"]) + ".\n")

    # ------------------------------------------------------------------ 4 real data
    w("### 4. Real-data experiments (public data via `axiom.data`; research only)\n")
    m = mt["metrics"]["main"]
    mc = mt["config"]
    b = m["best"]
    w("#### (a) Multiple testing on a library of rule-based strategies\n")
    w(f"Data: Fama-French daily Mkt-RF, SMB, HML (Kenneth French library) and spot FX (EUR, JPY, GBP) and the broad trade-weighted dollar index (FRED), "
      f"{mc['data_window'][0]} to {mc['data_window'][1]} ({mc['n_days']} common dates). Library: **{mc['n_strategies_tried']} strategies** "
      f"(families {', '.join(mc['families'])}; parameter grids over lookbacks/thresholds/targets, long-flat and long-short) on {len(mc['assets'])} series, "
      f"net of {mc['cost_bps']:g} bps per unit traded. In-sample {m['is_start']} to {m['split']} ({m['T_is']} days); held out {m['split']} to {m['oos_end']} ({m['T_oos']} days). "
      f"Leakage/snooping note: {mc['leakage_note']}\n")
    w("| quantity | value |\n|---|---|")
    w(f"| best in-sample strategy | `{b['name']}` |")
    w(f"| its in-sample Sharpe (HAC se) | {b['is_sharpe']:.2f} ({b['is_sharpe_hac_se']:.2f}) |")
    w(f"| its PSR vs 0 (no deflation) | {b['psr_vs_0']:.3f} |")
    w(f"| expected max Sharpe of {m['n_strategies']} null trials (variance of trial Sharpes {m['var_trials_sr_annual']:.3f}) | {b['expected_max_sharpe_null_annual']:.2f} |")
    w(f"| Deflated Sharpe Ratio (N={m['n_strategies']}) | {b['dsr']:.3f} |")
    w(f"| effective number of independent trials (participation ratio) / DSR with it | {b['n_eff']:.1f} / {b['dsr_with_n_eff']:.3f} |")
    w(f"| its out-of-sample Sharpe | **{b['oos_sharpe']:.2f}** |")
    w(f"| mean Sharpe, all strategies: in-sample / out-of-sample | {m['mean_is_sharpe']:.2f} / {m['mean_oos_sharpe']:.2f} |")
    w(f"| top-decile (by IS) mean Sharpe: IS / OOS | {m['top_decile_mean_is']:.2f} / {m['top_decile_mean_oos']:.2f} |")
    w(f"| Spearman correlation IS vs OOS Sharpe | {m['spearman_is_oos']:.2f} |")
    w(f"| strategies with raw one-sided p<5% in-sample (expected {m['expected_false_positives_if_all_null']:.1f} if all null) | {m['n_raw_p_lt_5pct']} |")
    w(f"| ... surviving Benjamini-Hochberg FDR 5% | {m['n_bh_fdr5_significant_is']} |")
    w(f"| fraction with deflated PSR > 0.95 | {m['frac_psr_deflated_gt_95']:.3f} |")
    w(f"| Probability of Backtest Overfitting (CSCV, S=16, {m['pbo_n_combos']} splits) | {m['pbo']:.3f} |")
    w("\nTop 10 by in-sample Sharpe:\n")
    w("| strategy | IS Sharpe | OOS Sharpe |\n|---|---|---|")
    for x in m["top10"]:
        w(f"| `{x['name']}` | {x['is_sharpe']:.2f} | {x['oos_sharpe']:.2f} |")
    w("\nSensitivity to the split date (same library, same procedure):\n")
    w("| IS ends | best strategy | IS Sharpe | OOS Sharpe | DSR | PBO | Spearman IS/OOS | top-decile OOS mean |\n|---|---|---|---|---|---|---|---|")
    for x in mt["metrics"]["other_splits"] + [{"split": m["split"], "best": b, "pbo": m["pbo"], "spearman_is_oos": m["spearman_is_oos"], "top_decile_mean_oos": m["top_decile_mean_oos"]}]:
        bb = x["best"]
        w(f"| {x['split']} | `{bb['name']}` | {bb['is_sharpe']:.2f} | {bb['oos_sharpe']:.2f} | {bb['dsr']:.3f} | {x['pbo']:.2f} | {x['spearman_is_oos']:.2f} | {x['top_decile_mean_oos']:.2f} |")
    w("\nFamily averages (annualised Sharpe): " + "; ".join(f"{k} IS {v['mean_is']:.2f} / OOS {v['mean_oos']:.2f} (n={v['n']})" for k, v in mt["metrics"]["family_stats"].items()) + ".\n")
    w("![sharpe distribution](figures/btr_sharpe_distribution.png)\n")
    w("![pbo](figures/btr_pbo_logits.png)\n")

    cc = cl["metrics"]
    w("#### (b) Classic documented strategies, transparently (US market, Fama-French daily total market return + RF)\n")
    w("Three rules fixed in advance from textbook definitions (so N=3 for deflation purposes, though the author knows their reputations): "
      "(i) time-series trend '12-1' (long if the 231-day return ending 21 days ago is positive, else cash at RF; monthly rebalance), "
      "(ii) 200-day moving-average trend (daily), (iii) volatility targeting of the market at 10% with 21-day realised vol, cap 1.5x, weekly rebalance. "
      "Net scenario: 10 bps per unit traded and 0.5%/yr financing spread above 1x; no shorts. Sharpe on excess returns with HAC se, stationary-bootstrap 95% CI and PSR.\n")
    for wn in cl["config"]["windows"]:
        w(f"\n*Window {wn}*\n")
        w("| strategy | scenario | CAGR | vol | Sharpe (HAC se) | boot 95% CI | max DD | Calmar | turnover/yr | exposure |\n|---|---|---|---|---|---|---|---|---|---|")
        for k, v in cc["stats"].items():
            x = v.get(wn)
            if x is None:
                continue
            sn, sc = k.split("|")
            ci = f"[{x['sharpe_boot_lo']:.2f}, {x['sharpe_boot_hi']:.2f}]" if x["sharpe_boot_lo"] == x["sharpe_boot_lo"] else "-"
            w(f"| {sn} | {sc} | {x['cagr'] * 100:.1f}% | {x['ann_vol'] * 100:.1f}% | {x['sharpe']:.2f} ({x['sharpe_se_hac']:.2f}) | {ci} | {x['max_drawdown'] * 100:.0f}% | {x['calmar']:.2f} | {x['ann_turnover']:.1f} | {x['mean_gross_exposure']:.2f} |")
    w("\nDifference in Sharpe vs buy-and-hold, net, paired stationary bootstrap 95% CI:\n")
    w("| strategy | window | dSharpe | 95% CI |\n|---|---|---|---|")
    for sn, d in cc["sharpe_diff_vs_buy_and_hold_net10"].items():
        for wn, x in d.items():
            w(f"| {sn} | {wn} | {x['diff_annual']:+.2f} | [{x['lo']:+.2f}, {x['hi']:+.2f}] |")
    w("\n![equity](figures/btr_equity_curves.png)\n")

    ec, ep = em["metrics"], em["metrics"]["fit"]
    w("#### (c) EVT and VaR/ES backtests on the US market return\n")
    w(f"Series: Fama-French Mkt-RF + RF, daily, {ec['sample'][0]} to {ec['sample'][1]} ({ec['n_obs']} days). POT at the {ec['threshold_quantile']:.0%} quantile: threshold {ep['u'] * 100:.2f}% daily loss, "
      f"{ep['n_u']} exceedances, xi = {ep['xi']:.3f} (se {ep['se_xi']:.3f}), beta = {ep['beta'] * 100:.3f}%. Exceedances are NOT declustered, so the se is optimistic. "
      f"The GARCH-standardised residual tail (90% threshold) gives xi = {ec['garch_standardised']['xi_residual_tail']:.3f} (se {ec['garch_standardised']['se_xi']:.3f}).\n")
    w("| level p | POT VaR (95% CI) | POT ES | hist VaR | hist ES | normal VaR | normal ES |\n|---|---|---|---|---|---|---|")
    for p, v in ec["var_es_unconditional"].items():
        w(f"| {p} | {v['pot_var'] * 100:.2f}% ({v['pot_var_ci'][0] * 100:.2f}, {v['pot_var_ci'][1] * 100:.2f}) | {v['pot_es'] * 100:.2f}% | {v['hist_var'] * 100:.2f}% | {v['hist_es'] * 100:.2f}% | {v['normal_var'] * 100:.2f}% | {v['normal_es'] * 100:.2f}% |")
    w("\n![evt market](figures/btr_evt_market_diagnostics.png)\n")
    w("![return levels](figures/btr_return_levels.png)\n")
    vc = var["config"]
    w(f"Rolling one-day-ahead forecasts ({vc['forecast_window'][0]} to {vc['forecast_window'][1]}, {vc['n_forecasts']} days), 1000-day window, GARCH refit every {vc['refit_step']} days. "
      "Violations vs expected, Kupiec POF p, Christoffersen independence p, conditional-coverage p, Acerbi-Szekely Z2 (and its MC p-value on the full sample). "
      "Crisis windows contain few expected violations: tests there have low power and individual p-values should not be over-read.\n")
    for p in vc["p_levels"]:
        w(f"\n**p = {p} (VaR at {100 * (1 - p):.0f}%)**\n")
        w("| method | window | n | violations (expected) | Kupiec p | indep. p | cond. cov. p | Z2 | Z2 MC p |\n|---|---|---|---|---|---|---|---|---|")
        for mth in vc["methods"]:
            row = var["metrics"]["results"][f"{mth}|{p}"]
            for wn in ("full", *[k for k in vc["crisis_windows"]]):
                x = row.get(wn)
                if x is None:
                    continue
                w(f"| {pb.METHOD_LABEL[mth]} | {wn} | {x['n']} | {x['violations']} ({x['expected']:.1f}) | {_p(x.get('kupiec_p'))} | {_p(x.get('christoffersen_ind_p'))} | {_p(x.get('christoffersen_cc_p'))} | {x['z2']:+.2f} | {_p(x.get('z2_pvalue'))} |")
    w("\n![violations](figures/btr_var_violations.png)\n")

    tdm = td["metrics"]
    w("#### (d) Tail dependence: market vs broad dollar (and HY spread)\n")
    for pair, v in tdm.items():
        w(f"\n**{pair}**: n={v['n']}, {v['start']} to {v['end']}; second variable = {v['y_definition']}.\n")
        w("| marginal treatment | Kendall tau | best by AIC | Gaussian AIC | t AIC (rho, nu) | Clayton AIC (theta) | surv. Clayton AIC | LR Gauss-vs-t p | t lambda | Clayton lambda_L |\n|---|---|---|---|---|---|---|---|---|---|")
        for filt in ("raw", "garch_filtered"):
            x = v[filt]
            f_ = x["fits"]
            w(f"| {filt} | {x['tau']:.3f} | {x['best_aic']} | {f_['gaussian']['aic']:.1f} | {f_['t']['aic']:.1f} ({f_['t']['params']['rho']:.2f}, {f_['t']['params']['nu']:.1f}) | {f_['clayton']['aic']:.1f} ({f_['clayton']['params']['theta']:.2f}) | {x['fit_survival_clayton']['aic']:.1f} | {x['lr_gaussian_vs_t']['pvalue']:.3f} | {f_['t']['lambda_L']:.3f} | {f_['clayton']['lambda_L']:.3f} |")
        x = v["raw"]
        q = x["q"]
        w("\nFinite-q lower-tail coefficient P(U<=q, V<=q)/q (raw ranks): empirical [95% bootstrap] vs fitted copulas\n")
        w("| q | empirical | Gaussian | t | Clayton |\n|---|---|---|---|---|")
        for i, qq in enumerate(q):
            w(f"| {qq} | {x['empirical_lower'][i]:.3f} [{x['empirical_lower_ci'][0][i]:.3f}, {x['empirical_lower_ci'][1][i]:.3f}] | {x['model_lower']['gaussian'][i]:.3f} | {x['model_lower']['t'][i]:.3f} | {x['model_lower']['clayton'][i]:.3f} |")
        w("\nUpper tail (both variables large):\n")
        w("| q | empirical | Gaussian | t | survival Clayton |\n|---|---|---|---|---|")
        for i, qq in enumerate(q):
            w(f"| {qq} | {x['empirical_upper'][i]:.3f} [{x['empirical_upper_ci'][0][i]:.3f}, {x['empirical_upper_ci'][1][i]:.3f}] | {x['model_upper']['gaussian'][i]:.3f} | {x['model_upper']['t'][i]:.3f} | {x['model_upper_survival_clayton'][i]:.3f} |")
    w("\n![copula](figures/btr_copula_tail_usd.png)\n")

    # ------------------------------------------------------------------ limits
    oos_se = (252.0 / m["T_oos"]) ** 0.5
    exp_v = {k: var["metrics"]["results"]["hist|0.01"][k]["expected"] for k in vc["crisis_windows"]}
    hy = tdm["MKT_vs_negHYspread"]
    w("### Where this does not work / honest limits\n")
    w(
        f"* **Data snooping persists in this very study.** The strategy library has {mc['n_strategies_tried']} members (and the grids, families, the 2 bps cost and the 2021 split were chosen by the author); "
        "the DSR/PBO numbers deflate for those N but not for the author's unrecorded choices, so they are optimistic. The effective number of independent trials is smaller than N "
        "(strategies are highly correlated), which is why both N and a participation-ratio N_eff are shown; the truth lies between and is not identifiable. "
        "Benjamini-Hochberg counts and PBO are the multiple-comparison corrections reported.\n"
        "* **Short samples.** The out-of-sample window is one sample path of a few years; the annualised Sharpe standard error there is about " + f"{oos_se:.2f}" + " (sqrt(252/T_oos), zero-Sharpe approximation), so OOS differences of that size are noise. "
        "Crisis-window 99% VaR tests have expected violation counts of " + ", ".join(f"{k}: {v:.1f}" for k, v in exp_v.items()) + f"; the HY-spread tail-dependence pair has only n={hy['n']} days ({hy['start']} to {hy['end']}).\n"
        "* **Regime dependence.** Trend and vol-targeting results differ strongly across sub-periods (see the window tables); GARCH parameters and tail indices are estimated on rolling windows and drift. "
        "A single full-sample number hides this.\n"
        "* **Costs and frictions are stylised.** Proportional bps and a quadratic impact term, no borrow fees on shorts, no taxes, daily closes assumed tradable at the close; FX rates are noon fixings (non-synchronous with equity closes), "
        "spot FX returns exclude carry, and Fama-French factors are paper portfolios.\n"
        "* **EVT**: threshold choice is by eye (mean-excess and stability plots), exceedances are not declustered, xi has a negative finite-sample bias for t-like tails (shown in the simulation), and extrapolated return levels beyond the sample are model-dependent.\n"
        "* **Acerbi-Szekely Z2** here is the one-sided Monte-Carlo version with ES at the same level as VaR; it is sensitive to both the violation count and tail magnitude and has low power at 1% with a few thousand days. "
        "The Christoffersen independence test is oversized for small hit counts (measured above).\n"
        "* **Copulas** are bivariate and static; pseudo-MLE with ranks assumes stationary dependence; the LR Gaussian-vs-t p-value uses an approximate boundary mixture. "
        "Finite-q empirical tail coefficients are biased relative to the q->0 limit; only model-vs-empirical comparison at the same q is meaningful.\n"
        "* All citations to the literature in the docstrings are UNVERIFIED (from memory, no access to the papers); the validation here is by simulation against known truth. Nothing in this section is investment advice.\n"
    )
    return L
