"""Figures for the Fisher information / information geometry module. Each function takes loaded record(s) and a path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE as C  # noqa: E402
from axiom.viz.plots import _save, _style  # noqa: E402

_CYC = [C["blue"], C["orange"], C["green"], C["purple"], C["red"], C["teal"]]


def info_spectra(rec, path):
    """Eigenvalue spectra (parameter-unit-free, i.e. of the log-parameter information) when identification degrades."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, h in enumerate(m["hawkes"]):
        ev = np.array(h["log"]["eigenvalues"])
        ax[0].plot(range(1, len(ev) + 1), ev, "o-", color=_CYC[i], label=f"n = {h['branching']}  (log10 cond {h['log']['log10_cond']:.1f})")
    ax[0].set(yscale="log", xlabel="eigenvalue index", ylabel="eigenvalue of per-time information (log-params)", title="Hawkes: branching ratio -> 1")
    ax[0].legend(fontsize=7)
    for i, h in enumerate(m["ms2"]):
        ev = np.array(h["spectrum"]["eigenvalues"])
        ax[1].plot(range(1, len(ev) + 1), ev, "o-", color=_CYC[i], label=f"separation {h['separation']} sd  (log10 cond {h['spectrum']['log10_cond']:.1f})")
    ax[1].set(yscale="log", xlabel="eigenvalue index", ylabel="eigenvalue (raw parameters, n = 1500)", title="2-regime switching: mean separation")
    ax[1].legend(fontsize=7)
    for i, h in enumerate(m["garch"]):
        ev = np.array(h["log"]["eigenvalues"])
        ax[2].plot(range(1, len(ev) + 1), ev, "o-", color=_CYC[i], label=f"persistence {h['persistence']}  (log10 cond {h['log']['log10_cond']:.1f})")
    ax[2].set(yscale="log", xlabel="eigenvalue index", ylabel="eigenvalue (log-params, n = 1000)", title="GARCH(1,1): persistence -> 1")
    ax[2].legend(fontsize=7)
    fig.suptitle("Expected Fisher information spectra (Monte Carlo): sloppiness grows as identification fails", y=1.0)
    _save(fig, rec, path)


def cramer_rao(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, len(m), figsize=(14, 3.8), sharey=True)
    for a, (k, v) in zip(np.atleast_1d(ax), m.items(), strict=True):
        er, se = np.array(v["efficiency_ratio"]), np.array(v["ratio_se"])
        x = np.arange(len(er))
        a.errorbar(x, er, yerr=1.96 * se, fmt="o", color=C["blue"], capsize=3)
        a.axhline(1.0, color=C["gray"], ls="--", lw=1)
        a.set_xticks(x, v["names"], rotation=40, fontsize=8)
        a.set_title(f"{k}\n{v['n_rep']} reps", fontsize=9)
    np.atleast_1d(ax)[0].set_ylabel("var(MLE) / Cramer-Rao bound")
    _save(fig, rec, path)


def geodesics(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    cols = {0.4: C["blue"], 1.0: C["orange"], 2.5: C["green"]}
    for f in m["fans"]:
        ax[0].plot(f["mu"], f["sigma"], color=cols[f["base"][1]], lw=1)
    for b, c in cols.items():
        ax[0].plot([0], [b], "o", color=c, label=f"start (0, {b}): all curves have Fisher-Rao length 1")
    ax[0].set(xlabel="mean mu", ylabel="standard deviation sigma", title="Geodesics of the Gaussian family (ODE from autodiff Christoffel symbols)")
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=7, loc="upper right")
    kl = m["local_kl"]
    h = np.array([r["h"] for r in kl])
    ax[1].loglog(h, [r["gauss_rel_err"] for r in kl], "o-", color=C["blue"], label=f"Gaussian (fitted slope {m['local_kl_order']:.2f})")
    ax[1].loglog(h, [r["exp_rel_err"] for r in kl], "s-", color=C["orange"], label="exponential")
    ax[1].loglog(h, h, "--", color=C["gray"], label="slope 1")
    ax[1].set(xlabel="|delta|", ylabel="|KL / (0.5 d'Fd) - 1|", title="Local KL = 0.5 d'Fd + O(|d|^3)")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def natural_gradient(rec, path):
    _style()
    runs = rec["metrics"]["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, r in enumerate(runs):
        gd = np.array(r["gd_loss_history"]) - r["loss_opt"] + 1e-16
        x = np.r_[np.arange(0, min(50, len(gd))), 50 * np.arange(1, len(gd) - 49)][: len(gd)] if len(gd) > 50 else np.arange(len(gd))
        ng = np.array(r["ng_loss_history"]) - r["loss_opt"] + 1e-16
        ax[0].loglog(np.maximum(x, 0.8), gd, color=_CYC[i], label=f"GD, Fisher cond {r['fisher_cond']:.0e}")
        ax[0].loglog(np.maximum(np.arange(len(ng)), 0.8), ng, "--", color=_CYC[i])
    ax[0].set(xlabel="iteration", ylabel="loss - optimum", title="Ordinary (solid) vs natural gradient (dashed)")
    ax[0].legend(fontsize=8)
    cond = [r["fisher_cond"] for r in runs]
    ax[1].loglog(cond, [r["gd_iterations"] for r in runs], "o-", color=C["red"], label="gradient descent (open = hit cap, not converged)")
    for c, r in zip(cond, runs, strict=True):
        if not r["gd_converged"]:
            ax[1].loglog([c], [r["gd_iterations"]], "o", mfc="white", color=C["red"], ms=9)
    ax[1].loglog(cond, [r["ng_iterations"] for r in runs], "s-", color=C["green"], label="natural gradient (Fisher scoring)")
    ax[1].set(xlabel="condition number of Fisher information", ylabel="iterations to ||grad||_{F^-1} < 1e-6", title="Iterations vs conditioning")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def trigger_synthetic(rec, path):
    _style()
    m = rec["metrics"]
    scen = rec["config"]["scenarios"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    stats = ["T1", "T2", "T3", "vol"]
    w = 0.2
    for j, (key, ttl) in enumerate((("detection_rate", "post-change detection rate"), ("pre_alarm_rate", "false-alarm rate before the change\n(per scored refit)"), ("median_delay", "median detection delay (obs), if detected"))):
        for i, s in enumerate(stats):
            vals = [m[sc][s][key] if m[sc][s][key] is not None else np.nan for sc in scen]
            ax[j].bar(np.arange(len(scen)) + (i - 1.5) * w, vals, w, color=_CYC[i], label=s if j == 0 else None)
        ax[j].set_xticks(range(len(scen)), scen, fontsize=8, rotation=15)
        ax[j].set_title(ttl, fontsize=9)
    ax[0].set_ylim(0, 1.2)
    ax[0].legend(fontsize=8, ncol=4, loc="upper center", title="statistic (vol = baseline)")
    fig.suptitle(f"Synthetic GARCH, change at obs {rec['config']['change_at']}, {rec['config']['reps']} replications per scenario, z > {rec['config']['z_threshold']}", y=1.0)
    _save(fig, rec, path)


def trigger_example(rec, path):
    """One simulated path per scenario: trigger statistic z against the volatility baseline z."""
    _style()
    ex = rec["metrics"]["example_paths"]
    chg = rec["config"]["change_at"]
    fig, ax = plt.subplots(1, len(ex), figsize=(14, 3.6), sharey=True)
    for a, (sc, d) in zip(ax, ex.items(), strict=True):
        e = np.array(d["end_idx"])
        a.plot(e, np.array(d["T1"]["z"], float), color=C["blue"], lw=1.2, label="T1 z (cond. number)")
        a.plot(e, np.array(d["vol"]["z"], float), color=C["orange"], lw=1.2, label="realised-variance z")
        a.axvline(chg, color=C["red"], ls="--", lw=1)
        a.axhline(rec["config"]["z_threshold"], color=C["gray"], ls=":")
        a.set_title(sc, fontsize=9)
        a.set_xlabel("observation")
    ax[0].set_ylabel("robust z")
    ax[0].legend(fontsize=7)
    ax[0].set_ylim(-6, 14)
    _save(fig, rec, path)


def _dt(strs):
    return mdates.date2num(np.array(strs, dtype="datetime64[D]").astype("datetime64[ms]").astype(object))


def trigger_real(rec, path):
    _style()
    s = rec["metrics"]["series"]
    d = _dt(s["dates"])
    eps = rec["metrics"]["all_drawdown_episodes"]
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(d, s["T1"], color=C["blue"], lw=0.9)
    ax[0].set_ylabel("T1: log10 cond.\nof Fisher info")
    ax[1].plot(d, s["z_T1"], color=C["blue"], lw=0.9, label="trigger z (T1)")
    ax[1].plot(d, s["z_volz"], color=C["orange"], lw=0.9, alpha=0.8, label="same rule on realised variance")
    ax[1].axhline(rec["config"]["trigger"]["z_threshold"], color=C["gray"], ls=":")
    ax[1].set_ylabel("robust z")
    ax[1].set_ylim(-6, 20)
    ax[1].legend(fontsize=8, loc="upper right")
    ax[2].plot(d, s["vol21_at_grid"], color=C["orange"], lw=0.9)
    ax[2].set_ylabel("21-day realised vol\n(% per day)")
    ax[2].set_yscale("log")
    ax[3].fill_between(d, 100 * np.array(s["drawdown_at_grid"]), 0, color=C["red"], alpha=0.5)
    ax[3].set_ylabel("drawdown of market\nwealth index (%)")
    for a in ax:
        for e in eps:
            a.axvspan(_dt([e["onset_date"]])[0], _dt([e["trough_date"]])[0], color=C["gray"], alpha=0.18, lw=0)
    ax[0].set_title("Rolling trigger on the US market excess return; shaded = onset-to-trough of drawdown episodes >= 20% (derived from the data)")
    ax[3].xaxis_date()
    _save(fig, rec, path)


def risk_coverage(rec, path):
    _style()
    rc = rec["metrics"]["risk_coverage"]
    names = {"qlike": "next-day QLIKE of GARCH forecast", "fwd_vol": "next-21-day realised vol (%)", "fwd_dd": "next-21-day max drawdown (%)"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    sty = {"T1": (C["blue"], "trigger T1 (z)"), "vol21": (C["orange"], "trailing 21d vol"), "garchvol": (C["purple"], "GARCH forecast vol")}
    for a, (k, ttl) in zip(ax, names.items(), strict=True):
        r = rc[k]
        cov = 1 - np.array(r["fracs"])
        for s, (c, lab) in sty.items():
            d = r["scores"][s]
            a.plot(cov, d["curve"], color=c, label=lab, lw=1.5)
            if s in ("T1", "vol21"):
                a.fill_between(cov, d["curve_lo"], d["curve_hi"], color=c, alpha=0.18, lw=0)
        a.plot(cov, r["random_curve"], color=C["gray"], ls="--", label="random abstention")
        a.set_xlabel("coverage (fraction of days answered)")
        a.set_title(ttl, fontsize=9)
        a.invert_xaxis()
    ax[0].set_ylabel("mean loss on answered days")
    ax[0].legend(fontsize=7)
    fig.suptitle("Risk-coverage: abstain on the highest-scoring days (90% block-bootstrap bands)", y=1.0)
    _save(fig, rec, path)


def risk_coverage_gain(rec, path):
    """Gain of the trigger over the volatility baseline: gain(T1) - gain(vol21), paired bootstrap interval."""
    _style()
    rc = rec["metrics"]["risk_coverage"]
    names = {"qlike": "next-day QLIKE", "fwd_vol": "next-21d realised vol", "fwd_dd": "next-21d max drawdown"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
    for a, (k, ttl) in zip(ax, names.items(), strict=True):
        f = np.array(rc[k]["fracs"])
        for s, c in (("T1", C["blue"]), ("T2", C["teal"]), ("garchvol", C["purple"]), ("volz", C["orange"])):
            d = rc[k]["scores"][s]
            a.plot(f, d["gain_minus_ref"], color=c, label=s)
            if s == "T1":
                a.fill_between(f, d["gain_minus_ref_lo"], d["gain_minus_ref_hi"], color=c, alpha=0.2, lw=0)
        a.axhline(0, color=C["gray"], lw=1)
        a.set_xlabel("abstained fraction")
        a.set_title(ttl, fontsize=9)
    ax[0].set_ylabel("loss drop of score minus loss drop of 21d vol")
    ax[0].legend(fontsize=7)
    fig.suptitle("Does the score beat trailing volatility? (band: 90% paired block bootstrap for T1)", y=1.0)
    _save(fig, rec, path)
