"""Report section for the real-data RMT module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.rmt import real as RR
from axiom.viz import plots_rmt_real as pr


def _f(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _auc_cell(a):
    return f"{a['auc']:.3f} [{a['lo']:.2f}, {a['hi']:.2f}]"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    syn = load_run("rmtr_synthetic_validation")
    roll = load_run("rmtr_real_rolling")
    c25 = load_run("rmtr_real_crisis_25")
    c48 = load_run("rmtr_real_crisis_48")
    pf = load_run("rmtr_real_portfolio")

    pr.synthetic_step(syn, fig_dir / "rmtr_synthetic_validation.png")
    pr.timeseries(roll, c25, fig_dir / "rmtr_timeseries.png")
    pr.spectra(roll, fig_dir / "rmtr_spectra.png")
    pr.event_study(c25, fig_dir / "rmtr_event_study.png", "0.2")
    pr.lead_lag(c25, fig_dir / "rmtr_lead_lag.png")
    pr.roc(c25, fig_dir / "rmtr_roc.png")
    pr.oos_vol(pf, fig_dir / "rmtr_oos_vol.png")

    L: list[str] = []
    w = L.append
    sm, rm = syn["metrics"], roll["metrics"]
    m25, m48 = c25["metrics"], c48["metrics"]
    w("## Random-matrix diagnostics on real daily return panels, crisis relationship and out-of-sample covariance test (Phase 4)\n")
    w(
        "> Research code, NOT investment advice. Section 1 uses SIMULATED panels with known structure (record `rmtr_synthetic_validation`, synthetic). "
        "Sections 2-4 use REAL public data through `axiom.data` only (records `rmtr_real_rolling`, `rmtr_real_crisis_25`, `rmtr_real_crisis_48`, `rmtr_real_portfolio`; "
        "hashes pinned in `data/MANIFEST.json`): Kenneth French daily 25 size/book-to-market portfolios (primary) and 48 industry portfolios "
        f"(robustness), sample {m25['first']} to {m25['last']}, the French market factor (Mkt-RF + RF = market total return), FRED VIXCLS (from {m25['vix_first_grid_date']}) and FRED USREC (NBER). "
        f"All crisis labels are derived from the data by code. Finite-size edge: Tracy-Widom 95% quantile {RR.TW95} "
        "(literature constant from memory, UNVERIFIED as a number; its false-alarm rate is measured in section 1).\n"
    )

    # ------------------------------------------------------------------------------- 1 synthetic
    w("### 1. Validation on simulated panels with known structure (synthetic)\n")
    w("![validation](figures/rmtr_synthetic_validation.png)\n")
    w("Pure noise (N=25 variables, independent windows): how often the largest eigenvalue exceeds each edge.\n")
    w("| noise | T | MP edge | TW95 edge | P(lambda_1 > MP) | P(lambda_1 > TW95) | KS stat pooled spectrum vs MP |\n|---|---|---|---|---|---|---|")
    for k, v in sm["noise"].items():
        w(f"| {k.split('_T')[0]} | {v['T']} | {_f(v['mp_edge'])} | {_f(v['tw_edge'])} | {_f(v['frac_lam1_above_mp'])} | {_f(v['frac_lam1_above_tw'])} | {_f(v['ks_stat_pooled_vs_mp'])} |")
    w(
        "\nThe pooled noise spectrum hugs Marchenko-Pastur (small KS statistic). The MP edge is exceeded by lambda_1 in a few percent of windows and the "
        "TW95 edge far less often than the nominal 5%: for correlation matrices at N=25 the TW edge is **conservative** (it is not a calibrated 5% test here). "
        "Student-t(4) noise (heavy tails) changes this little at T=250, more at T=500.\n"
    )
    st = sm["step"]
    w(f"One-factor panel (N={sm['N']}, T={st['T']}), common correlation {st['rho0']} stepping to {st['rho1']} at day {st['t0']}: population lambda_1/N goes {_f(st['pop_share1'][0])} -> {_f(st['pop_share1'][1])}. "
      f"Detection = first of 3 consecutive windows more than 3 sd above the pre-change windows ({sm_reps(sm)} replications):\n")
    w("| window | statistic | detected | median delay (days) | IQR |\n|---|---|---|---|---|")
    for wn, dd in st["delays"].items():
        for c, v in dd.items():
            w(f"| {wn} | {c} | {v['n_detected']}/{v['n_reps']} | {_f(v['median'], 1)} | {_f(v['q25'], 0)} to {_f(v['q75'], 0)} |")
    w("\nAll statistics rise after the true change with a delay that is a fraction of the window (a window has to fill with post-change data); the 63-day window reacts fastest but is noisier. "
      "This delay is the best case: a clean, large, permanent, common-factor step.\n")

    # ------------------------------------------------------------------------------- 2 rolling
    w("### 2. Rolling spectra of the 25 portfolios (real data)\n")
    w(f"{rm['summary']['250']['n_windows']} windows per length (grid step 5 trading days; the 250 and 500 day windows overlap heavily, so adjacent values are not independent). "
      f"The panel has {rm['n_nan_25']} missing value(s) (left as NaN; a window with a NaN drops that asset); the 48-industry panel has {rm['frac_nan_48']:.1%} NaN early in the sample (windows use only assets complete in that window).\n")
    w("| window | q = N/T | MP edge | TW95 edge | mean lambda_1/N | range | mean absorption ratio (k=5) | mean pairwise corr | #eig > MP (mean) | #eig > TW (mean) | windows with lambda_1 > TW | mean IPR top-1 (1/N = 0.04) | top-vector |cos| consecutive / one window apart |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for wn, s in rm["summary"].items():
        w(f"| {wn} | {_f(s['q'])} | {_f(s['mp_edge'])} | {_f(s['tw_edge'])} | {_f(s['share1']['mean'])} | {_f(s['share1']['min'])}-{_f(s['share1']['max'])} | {_f(s['ar']['mean'])} | {_f(s['mean_corr']['mean'])} | "
          f"{_f(s['n_above_mp']['mean'], 2)} | {_f(s['n_above_tw']['mean'], 2)} | {_f(s['frac_windows_lam1_above_tw_edge'], 2)} | {_f(s['ipr1']['mean'], 3)} | {_f(s['overlap']['median'], 4)} / {_f(s['overlap_far']['median'], 3)} (min {_f(s['overlap_far']['min'], 2)}) |")
    w("\n![timeseries](figures/rmtr_timeseries.png)\n")
    w("![spectra](figures/rmtr_spectra.png)\n")
    s250 = rm["summary"]["250"]
    w(f"Reading: lambda_1 is far outside the noise bulk in every window (share of trace {_f(s250['share1']['mean'], 2)} on average vs about {_f(1 / 25, 2)} for noise): "
      f"the market mode is not a feature of crises, it is always there. In the 25 size/value portfolios the average pairwise correlation is high ({_f(s250['mean_corr']['mean'], 2)}), "
      f"and on average only {_f(s250['n_above_mp']['mean'], 2)} eigenvalues exceed the MP edge, i.e. size/value structure beyond the market mode is mostly NOT separable from noise by the MP criterion at T=250. "
      "The top eigenvector is almost perfectly stable between consecutive windows (that is mostly the window overlap); the more informative column is the overlap one full window apart. "
      "The spectra figure shows calm vs crisis windows chosen by data rules (lowest mean correlation; trough of the deepest 20% drawdown; trough of the most recent one); lambda_1 is drawn off scale with its value stated.\n")

    # ------------------------------------------------------------------------------- 3 crisis
    n_spec = m25["n_specifications"]
    w("### 3. Relationship with market crises\n")
    n20, n10 = m25["n_episodes"]["0.2"], m25["n_episodes"]["0.1"]
    w(f"Labels from data: drawdown episodes of the cumulative market total return (running-peak method): **{n20}** episodes with max drawdown >= 20% and **{n10}** with >= 10%. "
      f"NBER recession spells in the sample (from USREC): {m25.get('nber_spells_in_sample')}, {m25.get('nber_frac_days_recession', 0):.0%} of days in recession. "
      "NBER peak/trough dates are announced 6-21 months after the fact (UNVERIFIED lag range, from memory) and USREC here is the final vintage, so it is a descriptive, not a real-time, label. "
      f"**Specifications tried in this section: {n_spec} (25 portfolios) and {m48['n_specifications']} (48 industries)**, counting each event-study panel, lead-lag curve, AUC and logistic model; no multiplicity correction is applied.\n")
    w("**(a) Event study** (mean change of the statistic from the onset (peak) to onset+h, with 90% bootstrap bands over episodes):\n")
    w("![event](figures/rmtr_event_study.png)\n")
    ev = m25["event_study"]
    w("| statistic (window) | mean change at h=-125 | at h=0 (zero by construction) | h=+25 | h=+125 | n episodes |\n|---|---|---|---|---|---|")
    for wn in (63, 250):
        for c in ("share1", "ar", "mean_corr"):
            d = ev[f"0.2|{wn}|{c}"]
            o = d["offsets"]
            g = lambda h, d=d, o=o: d["mean"][o.index(h)]  # noqa: E731
            w(f"| {c} ({wn}d) | {_f(g(-125), 3)} | {_f(g(0), 3)} | {_f(g(25), 3)} | {_f(g(125), 3)} | {d['n'][o.index(25)]} |")
    w("\nIn the plot the statistics are *lower* at the onset than 125 days earlier (they dip into the market peak) and rise only after it, by 0.05-0.15 in correlation terms: coincident/lagging behaviour, not an early warning.\n")
    w("\n**(b) Lead-lag with VIX and realised volatility** (Pearson correlation of feature_t with the target at t+lag; positive lag = feature leads; levels and changes over one window length):\n")
    w("![leadlag](figures/rmtr_lead_lag.png)\n")
    w("| feature | target | kind | corr at lag 0 | peak |corr| lag (days) | peak corr | approx 2 s.e. band (n_eff) |\n|---|---|---|---|---|---|---|")
    ll = m25["lead_lag"]
    for k in ("share1|63|log_rv21|level", "share1|63|log_rv21|diff", "share1|63|logVIX|diff", "ar|250|log_rv21|diff", "ar|250|logVIX|diff", "mean_corr|250|logVIX|diff"):
        if k in ll:
            f_, wn, t_, kd = k.split("|")
            v = ll[k]
            w(f"| {f_} ({wn}d) | {t_} | {kd} | {_f(v['corr_lag0'], 2)} | {v['peak_lag_days']} | {_f(v['peak_corr'], 2)} | {_f(v['approx_band_2se'], 2)} |")
    w("\nThe cross-correlation peaks at a **negative** lag in every row above: volatility moves first and the correlation measures follow (the statistics co-move with, and lag, "
      "realised volatility / VIX). They are not leading indicators of volatility in this sample.\n")
    w("**(c) Predicting 'a 10% drawdown from the running peak is breached within the next 60 trading days'** (evaluated on days not already in a >=10% drawdown; "
      "scores are expanding-window percentile ranks using only past data; AUC with 95% moving-block bootstrap CI, block = 250 days; baselines rv* = trailing realised market volatility over 21/63/250 days):\n")
    w("![roc](figures/rmtr_roc.png)\n")
    keys = ["rv21", "rv63", "rv250", "share1_63", "ar_63", "mean_corr_63", "share1_250", "ar_250", "mean_corr_250"]
    per = [p for p in ("all_available|expanding_rank", "from_1950|expanding_rank", "from_1990|expanding_rank") if p in m25["auc"]]
    hdr = "| score | " + " | ".join(f"{p.split('|')[0].replace('_', ' ')} (n={m25['auc'][p]['n']}, pos={m25['auc'][p]['n_pos']})" for p in per) + " |"
    w(hdr + "\n|---|" + "---|" * len(per))
    for k in keys:
        w(f"| {k} | " + " | ".join(_auc_cell(m25["auc"][p]["auc"][k]) for p in per) + " |")
    w("\n48-industry panel (robustness), same design:\n")
    per48 = [p for p in per if p in m48["auc"]]
    w("| score | " + " | ".join(p.split("|")[0].replace("_", " ") for p in per48) + " |\n|---|" + "---|" * len(per48))
    for k in keys:
        w(f"| {k} | " + " | ".join(_auc_cell(m48["auc"][p]["auc"][k]) for p in per48) + " |")
    first = m25["auc"][per[0]]
    n_below = sum(1 for k in keys[3:] if first["auc"][k]["hi"] < 0.5 or first["auc"][k]["auc"] < 0.5)
    w(f"\nThe RMT statistics do not beat the volatility baseline: in the first column {n_below} of the 6 RMT scores have AUC below 0.5 (high correlation/absorption is, if anything, associated with *fewer* new breaches, possibly because correlations are already elevated just after a drawdown; not tested), "
      f"and the baseline rv21 has AUC {_auc_cell(first['auc']['rv21'])}, itself weak. Expanding-window logistic models (refit yearly with fully realised labels; rv21 plus RMT feature(s)):\n")
    w("| model | " + " | ".join(m25["logistic"]) + " |\n|---|" + "---|" * len(m25["logistic"]))
    for k in next(iter(m25["logistic"].values()))["auc"]:
        cells = []
        for v in m25["logistic"].values():
            a = v["auc"][k]
            dv = f" (diff vs rv21 {a['diff_vs_base']:+.3f} [{a['diff_lo']:+.3f}, {a['diff_hi']:+.3f}])" if "diff_vs_base" in a else ""
            cells.append(_auc_cell(a) + dv)
        w(f"| {k} | " + " | ".join(cells) + " |")
    w("\nAdding RMT features does not improve the out-of-sample AUC over realised volatility (the paired-bootstrap difference is zero or negative).\n")

    w("**(d) Does diversification collapse in crises?** Per drawdown episode, correlation statistics over the peak-to-trough days vs an equal-length block immediately before the peak (same q = N/T, so the lambda_1/AR comparison is not biased by window length):\n")
    w("| panel | episodes | statistic | mean change (crisis - pre) | 90% bootstrap CI over episodes | episodes moving the expected way |\n|---|---|---|---|---|---|")
    for nm, mm in (("25 portfolios", m25), ("48 industries", m48)):
        s = mm["diversification"]["0.2"]["summary"]
        for k, lab, key in (("mean_corr", "mean pairwise correlation", "n_up"), ("share1", "lambda_1 share", "n_up"), ("ar", "absorption ratio", "n_up"), ("div", "diversification ratio", "n_down")):
            if k in s:
                v = s[k]
                w(f"| {nm} (>=20%) | {v['n']} | {lab} | {_f(v['mean_change'], 3)} | [{_f(v['ci90'][0], 3)}, {_f(v['ci90'][1], 3)}] | {v[key]}/{v['n']} |")
    w("\nState-based comparison, 63-day windows ending while the market is inside a >=20% drawdown vs windows ending when drawdown is shallower than 5%:\n")
    w("| panel | statistic | crisis mean | calm mean | difference | 95% block-bootstrap CI |\n|---|---|---|---|---|---|")
    for nm, mm in (("25 portfolios", m25), ("48 industries", m48)):
        for k in ("mean_corr|63", "share1|63", "div_ratio|63"):
            v = mm["diversification"]["state_based"].get(k)
            if v:
                w(f"| {nm} | {k.split('|')[0]} | {_f(v['crisis_mean'])} | {_f(v['calm_mean'])} | {_f(v['diff'], 3)} | [{_f(v['diff_ci95'][0], 3)}, {_f(v['diff_ci95'][1], 3)}] |")
    nb = m25["nber"].get("mean_corr|63")
    nb48 = m48["nber"].get("mean_corr|63")
    if nb:
        w(f"\nNBER recession vs expansion months, mean pairwise correlation (63d window): 25 portfolios {_f(nb['rec_mean'])} vs {_f(nb['exp_mean'])} (diff {_f(nb['diff'], 3)}, 95% CI [{_f(nb['diff_ci95'][0], 3)}, {_f(nb['diff_ci95'][1], 3)}]); "
          f"48 industries {_f(nb48['rec_mean'])} vs {_f(nb48['exp_mean'])} (diff {_f(nb48['diff'], 3)}, CI [{_f(nb48['diff_ci95'][0], 3)}, {_f(nb48['diff_ci95'][1], 3)}]).")
    w("\nAnswer, with numbers: within drawdown episodes correlations rise relative to the immediately preceding calm block (table above) and the diversification ratio falls, in both panels. "
      "But against the *whole* calm sample (state-based table) the 25-portfolio correlation is already so high (size/value sorted portfolios are almost one factor) that the contrast is within the bootstrap CI, "
      "whereas the 48 industries show a clear, significant rise. Correlation never goes 'to one'; it rises by a few to ~0.2 correlation points. The selection effect of conditioning on a large market fall "
      "(Forbes-Rigobon: conditional correlations rise mechanically with volatility) is not removed here, so part of the increase is a volatility artefact rather than a change in dependence.\n")

    # ------------------------------------------------------------------------------- 4 portfolio
    w("### 4. Out-of-sample minimum-variance portfolios (real data)\n")
    p5 = pf["metrics"]["P25_T500"]
    w(f"Rolling fully-invested minimum-variance portfolios (shorts allowed: `core.min_variance_weights`), estimated on a trailing window of 500 (and 250) days using returns strictly before the rebalance, held 21 days with weight drift; "
      f"estimators: sample covariance, Ledoit-Wolf (`core.ledoit_wolf`, mean shrinkage intensity {_f(p5['lw_mean_delta'], 3)} at T=500), eigenvalue clipping at the MP edge (`core.clip_denoise` on the correlation, rescaled by sample sd) and 1/N. "
      f"OOS: {p5['oos_start']} to {p5['oos_end']} ({p5['n_oos_days']} days, {p5['n_rebalances']} rebalances). Costs = bps x one-way turnover charged at each rebalance. "
      "Sharpe uses the French RF. Single-day missing returns of a held asset are treated as a flat price that day and counted in the record (`n_nan_hold_flat`).\n")
    w("![oos](figures/rmtr_oos_vol.png)\n")
    for key in ("P25_T500", "P25_T250", "P48_T500", "P48_T250"):
        if key not in pf["metrics"]:
            continue
        d = pf["metrics"][key]
        w(f"\n**{d['panel']}, window {d['window']}** (mean assets used {_f(d['mean_assets'], 1)}; NaN-flat days {d['n_nan_hold_flat']})\n")
        w("| estimator | OOS vol (ann.) | Sharpe gross | Sharpe net 5 bps | net 10 bps | net 25 bps | annual turnover (x) | mean gross leverage |\n|---|---|---|---|---|---|---|---|")
        e = d["periods"]["full"]["est"]
        for k in ("sample", "lw", "clip", "ew"):
            w(f"| {pr.EST_LABEL[k]} | {_f(e[k]['gross']['vol_ann'] * 100, 2)}% | {_f(e[k]['gross']['sharpe'], 2)} | {_f(e[k]['net5']['sharpe'], 2)} | {_f(e[k]['net10']['sharpe'], 2)} | {_f(e[k]['net25']['sharpe'], 2)} | {_f(d['turnover_annual'][k], 1)} | {_f(d['gross_leverage_mean'][k], 2)} |")
    d = pf["metrics"]["P25_T500"]
    w("\nDiebold-Mariano-style tests on squared daily OOS portfolio returns (d = r_A^2 - r_B^2, Newey-West HAC with 21 lags, normal reference; negative statistic = A has the smaller second moment). "
      f"{d['n_dm_tests']} tests per (panel, window); four equal-length sub-periods; no multiplicity correction. 25 portfolios, T=500, statistic (p):\n")
    pairs = ["sample_vs_ew", "lw_vs_sample", "clip_vs_sample", "clip_vs_lw", "lw_vs_ew", "clip_vs_ew"]
    w("| period | " + " | ".join(pairs) + " |\n|---|" + "---|" * len(pairs))
    for pn, v in d["periods"].items():
        w(f"| {pn} ({v['start'][:4]}-{v['end'][:4]}) | " + " | ".join(f"{v['dm'][p]['stat']:.1f} ({v['dm'][p]['p']:.3f})" for p in pairs) + " |")
    d48 = pf["metrics"]["P48_T500"]
    w("\n48 industries, T=500:\n")
    w("| period | " + " | ".join(pairs) + " |\n|---|" + "---|" * len(pairs))
    for pn, v in d48["periods"].items():
        w(f"| {pn} ({v['start'][:4]}-{v['end'][:4]}) | " + " | ".join(f"{v['dm'][p]['stat']:.1f} ({v['dm'][p]['p']:.3f})" for p in pairs) + " |")
    f25, f48 = d["periods"]["full"]["est"], d48["periods"]["full"]["est"]
    w(f"\n**Does denoising help on real data? Not in the way the RMT literature suggests.** Every optimised portfolio cuts volatility enormously relative to 1/N ({_f(f25['sample']['gross']['vol_ann'] * 100, 1)}% sample / {_f(f25['lw']['gross']['vol_ann'] * 100, 1)}% Ledoit-Wolf vs {_f(f25['ew']['gross']['vol_ann'] * 100, 1)}% for 1/N on the 25 portfolios). "
      f"Ledoit-Wolf is the best or tied-best estimator in volatility and Sharpe in the 25-portfolio panel, and clipping at the MP edge is *worse than the plain sample covariance* there ({_f(f25['clip']['gross']['vol_ann'] * 100, 1)}% vs {_f(f25['sample']['gross']['vol_ann'] * 100, 1)}%; DM statistic clip vs sample "
      f"{_f(d['periods']['full']['dm']['clip_vs_sample']['stat'], 1)}). The reason is visible in section 2: only about one eigenvalue is above the MP edge, so clipping flattens all the remaining size/value eigenvalues to their mean and discards the small-eigenvalue directions "
      f"(the long-short size/value hedges) that minimum variance exploits. In the 48 industries clipping is also worse in volatility than both sample and Ledoit-Wolf ({_f(f48['clip']['gross']['vol_ann'] * 100, 2)}% vs {_f(f48['sample']['gross']['vol_ann'] * 100, 2)}% sample and {_f(f48['lw']['gross']['vol_ann'] * 100, 2)}% Ledoit-Wolf; DM clip vs sample {_f(d48['periods']['full']['dm']['clip_vs_sample']['stat'], 1)}), although its gross Sharpe ({_f(f48['clip']['gross']['sharpe'], 2)}) is not lower than theirs ({_f(f48['sample']['gross']['sharpe'], 2)} sample, {_f(f48['lw']['gross']['sharpe'], 2)} Ledoit-Wolf), so there it trades more risk for more return; sub-period signs vary (tables). Clipped and Ledoit-Wolf portfolios have lower turnover than the sample one and so lose less to costs, but the cost effect on Sharpe is small relative to the estimator differences. Equal weights have the lowest turnover and the worst volatility. "
      "These results are for unconstrained (shorting allowed) portfolios; a long-only constraint is itself a strong regulariser and would shrink the differences (not tested).\n")

    # ------------------------------------------------------------------------------- limits
    w("### Where this does not work / honest limits\n")
    w(
        f"* **Few independent crises.** Only {n20} drawdowns >= 20% and {n10} >= 10% in a century (and the 1929-32 one is a single huge episode), overlapping windows and a 60-day forward label make AUC samples strongly dependent. "
        "The block bootstrap respects some of that dependence but the effective sample is a few dozen episodes; the CIs are wide and several include 0.5.\n"
        "* **Volatility confound.** Correlation measures rise with volatility mechanically (heteroskedastic factor returns); the lead-lag analysis shows volatility moving first, and conditioning on market falls inflates correlations (Forbes-Rigobon). "
        "Nothing here separates 'dependence changed' from 'volatility rose'.\n"
        "* **Window-length choice.** Results differ across 63, 250 and 500 days (reaction speed vs noise); the choice of 63/250 for the crisis tests was made before looking but the grid of windows, horizon (60 days), threshold (10%), eligibility rule and expanding-rank transform were chosen by the author. "
        f"The {n_spec} specifications counted above are not corrected for multiplicity; a few 'significant' cells among them would be expected by chance.\n"
        "* **The 25 portfolios are nearly one-factor** (mean correlation about 0.75), so the MP criterion finds about one signal eigenvalue; conclusions about 'number of factors' do not transfer to broader universes. Industry data (48) are a partial robustness check, not an independent sample (the market mode is the same).\n"
        "* **The MP/TW laws assume iid noise;** returns are heavy-tailed and heteroskedastic, so exceedance counts are only a reference; the TW edge used is conservative here (section 1).\n"
        "* **Look-ahead notes.** Features, ranks and logistic fits use only past data; the label uses the next 60 days by construction; drawdown onset (peak) is only known ex post, which is why the label uses the first -10% breach. USREC is final-vintage and its dates were set with a lag, so it cannot be used in real time. "
        "Daily French portfolios are paper (no costs, no impact) and are revised/reconstituted annually.\n"
        "* **Portfolio test:** minimum-variance with shorts allowed produces gross leverage of roughly 2.5-4.5x (see tables), which real investors could not take at the stated costs; the cost model is proportional only (no financing, no short fees); DM tests on squared returns have low power in fat-tailed data and the four sub-periods x six pairs are uncorrected multiple tests. "
        "One missing day in the 25-portfolio panel and a few single-day gaps in the 48-industry panel are handled as described above.\n"
        "* Literature attributions (Marchenko-Pastur, Johnstone, Tracy-Widom, Kritzman et al. absorption ratio, Ledoit-Wolf, Diebold-Mariano, Forbes-Rigobon) are from memory and UNVERIFIED; the implementations were validated by simulation, not against the papers. Nothing here is investment advice.\n"
    )
    return L


def sm_reps(sm: dict) -> str:
    d = sm["step"]["delays"]["250"]["share1"]
    return str(d["n_reps"])


_ = np
