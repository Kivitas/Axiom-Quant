"""Figures for the backtest / validation / tail-risk module. Built ONLY from recorded benchmark JSON (see ``scripts/report_backtest_risk.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

CRISES = {"GFC": ("2007-07-01", "2009-06-30"), "COVID": ("2020-02-15", "2020-06-30")}
METHOD_LABEL = {"hist": "historical (1000d)", "normal": "rolling normal", "garch_n": "GARCH-normal", "fhs": "GARCH-FHS", "garch_evt": "GARCH-EVT"}
METHOD_COLOR = {"hist": PALETTE["gray"], "normal": PALETTE["orange"], "garch_n": PALETTE["purple"], "fhs": PALETTE["teal"], "garch_evt": PALETTE["blue"]}


def evt_diagnostics(rec, path, source: str = "market"):
    """Mean-excess, threshold-stability (xi), Hill and GPD QQ plots. ``source`` = 'market' (real) or 'sim' (t(4), truth known)."""
    _style()
    m = rec["metrics"]
    d = m["example_t4"] if source == "sim" else m
    me, ts = d["mean_excess"], d["stability"]
    fit = d["fit"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    a = ax[0, 0]
    a.plot(me["u"], me["e"], color=PALETTE["blue"], lw=1.5)
    a.fill_between(me["u"], me["lo"], me["hi"], color=PALETTE["blue"], alpha=0.2)
    a.axvline(fit["u"], color=PALETTE["red"], ls="--", lw=1, label=f"chosen threshold u={fit['u']:.4g}")
    a.set(xlabel="threshold u", ylabel="mean excess e(u)", title="Mean-excess plot (linear and rising => GPD, xi>0)")
    a.legend(fontsize=8)
    a = ax[0, 1]
    a.plot(ts["u"], ts["xi"], color=PALETTE["blue"], lw=1.5, label="GPD MLE xi(u)")
    a.fill_between(ts["u"], ts["xi_lo"], ts["xi_hi"], color=PALETTE["blue"], alpha=0.2, label="95% Wald band")
    if source == "sim":
        a.axhline(d["xi_true"], color=PALETTE["green"], ls="-", lw=1, label=f"truth xi={d['xi_true']:.2f}")
    a.axvline(fit["u"], color=PALETTE["red"], ls="--", lw=1)
    a.set(xlabel="threshold u", ylabel="xi", title="Threshold stability of the tail index")
    a.legend(fontsize=8)
    a = ax[1, 0]
    if source == "market":
        h = m["hill"]
        a.plot(h["k"], h["xi"], color=PALETTE["purple"], lw=1.5, label="Hill xi_k")
        a.fill_between(h["k"], np.array(h["xi"]) - 1.96 * np.array(h["se"]), np.array(h["xi"]) + 1.96 * np.array(h["se"]), color=PALETTE["purple"], alpha=0.2)
        a.axhline(fit["xi"], color=PALETTE["blue"], ls="--", lw=1, label="POT xi at chosen u")
        a.set(xlabel="k (number of upper order statistics)", ylabel="xi", title="Hill plot")
        a.legend(fontsize=8)
    else:
        a.plot(ts["q"], ts["beta_mod"], color=PALETTE["orange"], lw=1.5)
        a.set(xlabel="threshold quantile", ylabel="beta - xi u", title="Modified scale (flat if GPD holds)")
    a = ax[1, 1]
    qm, qe = np.array(d["qq_model"]), np.array(d["qq_emp"])
    a.plot(qm, qe, "o", ms=3, color=PALETTE["blue"], alpha=0.7)
    lim = [0, max(qm.max(), qe.max())]
    a.plot(lim, lim, color=PALETTE["red"], lw=1)
    a.set(xlabel="GPD model quantile of excess", ylabel="empirical excess", title=f"GPD QQ plot (xi={fit['xi']:.3f}, n_u={fit['n_u']})")
    _save(fig, rec, path)


def return_level(rec, path):
    _style()
    m = rec["metrics"]
    rl = m["return_levels"]
    yrs = np.array([r["years"] for r in rl])
    lv = np.array([r["level"] for r in rl]) * 100
    lo = np.array([r["lo"] for r in rl]) * 100
    hi = np.array([r["hi"] for r in rl]) * 100
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.fill_between(yrs, lo, hi, color=PALETTE["blue"], alpha=0.2, label="95% delta-method CI")
    ax.plot(yrs, lv, "-o", color=PALETTE["blue"], ms=4, label="GPD return level")
    emp = [(r["years"], r["empirical"] * 100) for r in rl if r["empirical"] is not None]
    if emp:
        ax.plot(*zip(*emp), "s", color=PALETTE["orange"], ms=5, label="empirical quantile")
    wd = m["worst_days"][:5]
    for w in wd[:3]:
        ax.axhline(w["loss"] * 100, color=PALETTE["gray"], lw=0.6, ls=":")
        ax.text(yrs.min(), w["loss"] * 100, f" {w['date']}", fontsize=7, va="bottom", color=PALETTE["gray"])
    ax.set_xscale("log")
    ax.set(xlabel="return period (years of trading days)", ylabel="daily loss level (%)",
           title=f"US market daily-loss return levels, {m['sample'][0][:4]}-{m['sample'][1][:4]} (dotted: three worst days)")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def var_violations(rec, path, p_label="99% VaR"):
    _style()
    s = rec["metrics"]["series"]
    d = pd.to_datetime(s["dates"])
    L = np.array(s["loss"]) * 100
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ranges = [(d[0], d[-1]), (pd.Timestamp("2007-06-01"), pd.Timestamp("2009-09-30")), (pd.Timestamp("2019-12-01"), pd.Timestamp("2020-09-30"))]
    for ai, (ax, (a, b)) in enumerate(zip(axes, ranges)):
        msk = (d >= a) & (d <= b)
        ax.plot(d[msk], L[msk], color=PALETTE["gray"], lw=0.5, alpha=0.7, label="daily loss (%)")
        for meth in ("normal", "hist", "garch_evt"):
            v = np.array(s["var_p1"][meth]) * 100
            ax.plot(d[msk], v[msk], color=METHOD_COLOR[meth], lw=1.0 if ai == 0 else 1.4, label=f"{p_label}: {METHOD_LABEL[meth]}")
            viol = msk & (L > v)
            ax.plot(d[viol], L[viol], "o", ms=3 if ai == 0 else 5, mfc="none", color=METHOD_COLOR[meth])
        for _nm, (c0, c1) in CRISES.items():
            ax.axvspan(pd.Timestamp(c0), pd.Timestamp(c1), color=PALETTE["red"], alpha=0.08)
        ax.set_ylabel("loss (%)")
        ax.set_xlim(a, b)
    axes[0].set_title("One-day-ahead 99% VaR vs realised loss (circles = violations; shaded = GFC and COVID windows)")
    axes[0].legend(fontsize=7, ncol=4, loc="upper right")
    axes[1].set_title("Zoom: 2007-2009")
    axes[2].set_title("Zoom: 2020")
    _save(fig, rec, path)


def expected_max_sharpe(rec, path):
    _style()
    m = rec["metrics"]
    em = m["expected_max"]
    N = np.array([e["N"] for e in em])
    T = m["T_expected_max"]
    ann = np.sqrt(252)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.errorbar(N, [e["mc_mean"] * ann for e in em], yerr=[1.96 * e["mc_se"] * ann for e in em], fmt="o", color=PALETTE["orange"], label="Monte Carlo (mean of max, 95% CI)")
    Ng = np.unique(np.round(np.logspace(np.log10(2), np.log10(N.max()), 50)).astype(int))
    from axiom.backtest.validation import expected_max_sharpe as emf

    ax.plot(Ng, [emf(int(n), 1.0 / T) * ann for n in Ng], color=PALETTE["blue"], lw=1.6, label="extreme-value formula")
    ax.plot(N, [e["exact_normal"] * ann for e in em], "k--", lw=1, label="exact E[max of N normals]")
    ax.set_xscale("log")
    ax.set(xlabel="number of independent null strategies N", ylabel="expected maximum annualised Sharpe",
           title=f"Selection bias: best of N zero-skill strategies (T={T} days, annualised x sqrt(252))")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def sharpe_distribution(rec, path):
    _style()
    m = rec["metrics"]["main"]
    si, so = np.array(m["sr_is_annual"]), np.array(m["sr_oos_annual"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    bins = np.linspace(min(si.min(), so.min()), max(si.max(), so.max()), 40)
    ax[0].hist(si, bins, color=PALETTE["blue"], alpha=0.6, label=f"in-sample (to {m['split']})")
    ax[0].hist(so, bins, color=PALETTE["orange"], alpha=0.6, label="out-of-sample (held out)")
    ax[0].axvline(m["best"]["expected_max_sharpe_null_annual"], color=PALETTE["red"], ls="--", lw=1.2, label="E[max] of N null trials (deflation hurdle)")
    ax[0].axvline(m["best"]["is_sharpe"], color=PALETTE["blue"], lw=1.5, label="best in-sample strategy")
    ax[0].set(xlabel="annualised Sharpe (net of 2 bps costs)", ylabel="strategies", title=f"{m['n_strategies']} rule-based strategies")
    ax[0].legend(fontsize=7)
    ax[1].scatter(si, so, s=10, color=PALETTE["gray"], alpha=0.6)
    b = m["best"]
    ax[1].scatter([b["is_sharpe"]], [b["oos_sharpe"]], s=60, color=PALETTE["red"], zorder=5, label="selected (best in-sample)")
    ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set(xlabel="in-sample Sharpe", ylabel="out-of-sample Sharpe", title=f"IS vs OOS (Spearman {m['spearman_is_oos']:.2f})")
    ax[1].legend(fontsize=8)
    ps = np.array(m["psr_deflated_each"])
    ax[2].hist(ps, np.linspace(0, 1, 21), color=PALETTE["purple"], alpha=0.7)
    ax[2].axvline(0.95, color=PALETTE["red"], ls="--", lw=1)
    ax[2].set(xlabel="deflated Sharpe ratio (PSR vs E[max null])", ylabel="strategies", title=f"{m['frac_psr_deflated_gt_95'] * 100:.1f}% of strategies pass DSR>0.95")
    _save(fig, rec, path)


def pbo_logits(rec_real, rec_sim, path):
    _style()
    m = rec_real["metrics"]["main"]
    s = rec_sim["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(-4, 4, 33)
    ax[0].hist(np.clip(s["pbo_logits_noise"], -4, 4), bins, color=PALETTE["gray"], alpha=0.6, label=f"simulated noise only (PBO={s['pbo_single_noise']:.2f})", density=True)
    ax[0].hist(np.clip(s["pbo_logits_edge"], -4, 4), bins, color=PALETTE["green"], alpha=0.6, label=f"one strategy with known edge (PBO={s['pbo_single_edge']:.2f})", density=True)
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set(xlabel="logit of OOS relative rank of the IS-best strategy", ylabel="density", title="Simulation: PBO logits (validation)")
    ax[0].legend(fontsize=7)
    ax[1].hist(np.clip(m["pbo_logits"], -4, 4), bins, color=PALETTE["blue"], alpha=0.7, density=True)
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set(xlabel="logit", ylabel="density", title=f"Real strategy library\n(in-sample {m['is_start']}..{m['split']}): PBO={m['pbo']:.2f} ({m['pbo_n_combos']} CSCV splits)")
    _save(fig, rec_real, path)


def copula_tail(rec, path, pair="MKT_vs_negUSD", filt="raw"):
    _style()
    r = rec["metrics"][pair][filt]
    raw = rec["metrics"][pair]["raw"]
    q = np.array(r["q"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    sc = np.array(raw["scatter"])
    ax[0].scatter(sc[:, 0], sc[:, 1], s=3, color=PALETTE["blue"], alpha=0.4)
    ax[0].set(xlabel="market return (rank)", ylabel="-dollar change (rank)", title=f"pseudo-observations (n={rec['metrics'][pair]['n']})")
    for k, a in ((1, "lower"), (2, "upper")):
        axx = ax[k]
        lo, hi = r[f"empirical_{a}_ci"]
        axx.fill_between(q, lo, hi, color=PALETTE["gray"], alpha=0.25, label="empirical 95% bootstrap band")
        axx.plot(q, r[f"empirical_{a}"], "ko-", ms=4, label="empirical")
        for fam, col in (("gaussian", PALETTE["orange"]), ("t", PALETTE["blue"]), ("clayton", PALETTE["green"])):
            curve = r[f"model_{a}"][fam]
            if a == "upper" and fam == "clayton":
                curve = r["model_upper_survival_clayton"]
                lab = "survival Clayton"
            else:
                lab = fam
            axx.plot(q, curve, "-", color=col, label=f"fitted {lab}")
        axx.set(xlabel="q", ylabel=f"{a}-tail dependence at q", title=f"{a} tail (P(both beyond q-quantile)/q), {filt}")
        axx.set_xscale("log")
        axx.legend(fontsize=7)
    _save(fig, rec, path)


def equity_curves(rec, path):
    _style()
    c = rec["metrics"]["equity_curves"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for nm, col in (("buy_and_hold", PALETTE["gray"]), ("trend_12_1_monthly", PALETTE["blue"]), ("sma200_daily", PALETTE["teal"]), ("voltarget_10pct_weekly", PALETTE["orange"])):
        d = pd.to_datetime(c[f"{nm}|net_10bps"]["dates"])
        ax[0].plot(d, c[f"{nm}|net_10bps"]["equity"], color=col, lw=1.2, label=nm.replace("_", " "))
        if nm != "buy_and_hold":
            ax[1].plot(d, np.array(c[f"{nm}|net_10bps"]["equity"]) / np.array(c["buy_and_hold|net_10bps"]["equity"]), color=col, lw=1.2, label=nm.replace("_", " "))
    ax[0].set_yscale("log")
    ax[0].set(title="Growth of $1 (log), net of 10 bps per unit traded", ylabel="equity")
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set(title="Equity relative to buy-and-hold (net)", ylabel="ratio")
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=8)
    # cost effect on the 12-1 trend rule
    d = pd.to_datetime(c["trend_12_1_monthly|gross_0bps"]["dates"])
    ax[0].plot(d, c["trend_12_1_monthly|gross_0bps"]["equity"], color=PALETTE["blue"], lw=0.8, ls="--", label="12-1 trend, gross of costs")
    ax[0].legend(fontsize=7)
    _save(fig, rec, path)


def leakage_bars(rec, path):
    _style()
    r2 = rec["metrics"]["r2_oos"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = list(r2)
    data = [r2[n] for n in names]
    ax.boxplot(data, tick_labels=["naive K-fold", "purged", "purged + embargo"][: len(names)], showmeans=True)
    ax.axhline(0, color=PALETTE["red"], lw=1, ls="--")
    ax.set(ylabel="cross-validated R^2 (truth: unpredictable, so R^2 <= 0)", title="Leakage with overlapping labels (pure-noise target)")
    _save(fig, rec, path)
