"""Figures for the statespace module (Kalman, GARCH, Markov switching, unit roots). Built ONLY from recorded JSON runs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from axiom.viz.plots import PALETTE, _save, _style


def _f(a):
    return np.array([np.nan if v is None else v for v in a], float)


def _shade(ax, dates, flag, color="#9aa4ae", alpha=0.35):
    flag = np.nan_to_num(_f(flag)) > 0.5
    d = pd.to_datetime(dates)
    i = 0
    while i < len(flag):
        if flag[i]:
            j = i
            while j + 1 < len(flag) and flag[j + 1]:
                j += 1
            ax.axvspan(d[i], d[min(j + 1, len(d) - 1)], color=color, alpha=alpha, lw=0)
            i = j + 1
        else:
            i += 1


# ------------------------------------------------------------------------------------------------ Kalman
def kalman_states(rec, path):
    """Filtered vs smoothed local-level state with 95% bands and the simulated truth (missing obs marked)."""
    _style()
    d = rec["metrics"]["demo"]
    t = np.arange(len(d["y"]))
    y, truth = _f(d["y"]), _f(d["truth"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, key, title in zip(axs, ("filtered", "smoothed"), ("Filtered E[a_t | y_1..t]", "Smoothed E[a_t | y_1..n]"), strict=True):
        m, s = _f(d[key + "_mean"]), _f(d[key + "_sd"])
        ax.fill_between(t, m - 1.96 * s, m + 1.96 * s, color=PALETTE["blue"], alpha=0.2, lw=0, label="95% band")
        ax.plot(t, m, color=PALETTE["blue"], lw=1.4, label=key)
        ax.plot(t, truth, color=PALETTE["ink"], lw=1.0, ls="--", label="simulated true level")
        ax.plot(t, y, ".", ms=3, color=PALETTE["gray"], label="observations")
        miss = np.isnan(y)
        ax.plot(t[miss], truth[miss], "x", ms=6, color=PALETTE["red"], label="missing obs (skipped)")
        ax.set_title(title)
        ax.set_xlabel("t")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Local-level model (SIMULATED): filter vs smoother, missing observations skipped", fontsize=11, fontweight="bold")
    _save(fig, rec, path)


def _bias_cov_panels(axs, by_T, params, Ts, colors):
    for k, nm in enumerate(params):
        bias = [by_T[str(T)]["params"][nm]["bias"] / abs(by_T[str(T)]["params"][nm].get("truth", 1.0)) if False else by_T[str(T)]["params"][nm]["bias"] for T in Ts]
        bse = [by_T[str(T)]["params"][nm]["bias_se"] for T in Ts]
        cov = [by_T[str(T)]["params"][nm]["coverage95" if "coverage95" in by_T[str(T)]["params"][nm] else "coverage95_robust"] for T in Ts]
        lo = [by_T[str(T)]["params"][nm]["coverage_wilson95"][0] for T in Ts]
        hi = [by_T[str(T)]["params"][nm]["coverage_wilson95"][1] for T in Ts]
        c = colors[k % len(colors)]
        axs[0].errorbar(Ts, bias, yerr=1.96 * np.array(bse), marker="o", color=c, capsize=3, label=nm)
        axs[1].errorbar(Ts, cov, yerr=[np.array(cov) - np.array(lo), np.array(hi) - np.array(cov)], marker="o", color=c, capsize=3, label=nm)
    axs[0].axhline(0, color=PALETTE["gray"], lw=1)
    axs[1].axhline(0.95, color=PALETTE["gray"], lw=1, ls="--")
    for a in axs:
        a.set_xscale("log")
        a.set_xlabel("sample size T")
    axs[0].set_ylabel("bias (+/- 1.96 MC se)")
    axs[1].set_ylabel("95% Wald coverage (Wilson bars)")
    axs[1].set_ylim(0.5, 1.02)


def kalman_recovery(rec, path):
    _style()
    res = rec["metrics"]
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7))
    cols = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    for row, (mname, title) in enumerate((("local_level", "Local level"), ("ar1_noise", "AR(1) + noise"))):
        by_T = res[mname]["by_T"]
        Ts = sorted(int(k) for k in by_T)
        names = list(by_T[str(Ts[0])]["params"])
        _bias_cov_panels(axs[row], by_T, names, Ts, cols)
        axs[row][0].set_title(f"{title}: bias")
        axs[row][1].set_title(f"{title}: Wald coverage")
        axs[row][1].legend(fontsize=7, loc="lower right")
    _save(fig, rec, path)


# ------------------------------------------------------------------------------------------------ GARCH
def garch_recovery(rec, path):
    _style()
    res = rec["metrics"]["by_model"]
    fig, axs = plt.subplots(len(res), 2, figsize=(10.5, 3.6 * len(res)), squeeze=False)
    cols = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["red"], PALETTE["teal"]]
    for r, (mname, m) in enumerate(res.items()):
        Ts = sorted(int(k) for k in m["by_T"])
        names = [k for k in m["by_T"][str(Ts[0])]["params"] if k != "mu"]
        _bias_cov_panels(axs[r], m["by_T"], names, Ts, cols)
        axs[r][0].set_title(f"{mname}: bias")
        axs[r][1].set_title(f"{mname}: sandwich-SE coverage")
        axs[r][1].legend(fontsize=7, loc="lower right", ncol=2)
    _save(fig, rec, path)


def garch_nic(rec, path):
    """News impact curves of GARCH-t, GJR-t, EGARCH-t (real-data fits), at the reference variance."""
    _style()
    nic = rec["metrics"]["nic"]
    g = np.array(nic["grid"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cols = {"garch-t": PALETTE["gray"], "gjr-t": PALETTE["orange"], "egarch-t": PALETTE["blue"]}
    for k, v in nic["curves"].items():
        ax.plot(g, np.sqrt(_f(v)), color=cols.get(k, PALETTE["ink"]), lw=2, label=k)
    ax.set_xlabel("shock e_t = r_t - mu (percent)")
    ax.set_ylabel("next-day volatility sigma_{t+1} (percent), sigma_t fixed")
    ax.set_title(f"News impact curves, US market excess return, fits on {nic['sample']} sample")
    ax.legend()
    ax.text(0.02, 0.95, f"sigma_t^2 held at sample mean fitted variance = {nic['sigma2_ref']:.3f}", transform=ax.transAxes, va="top", fontsize=8)
    _save(fig, rec, path)


def garch_vol(rec, path):
    _style()
    vp = rec["metrics"]["vol_path"]
    d = pd.to_datetime(vp["dates"])
    ar, v1, v2 = _f(vp["abs_return"]), _f(vp["vol_gjr_t"]), _f(vp["vol_egarch_t"])
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(d, ar, ".", ms=1.6, color=PALETTE["gray"], alpha=0.5, label="|r_t - mu| (daily, percent)")
    ax.plot(d, v1, color=PALETTE["orange"], lw=0.9, label="GJR-t conditional sd")
    ax.plot(d, v2, color=PALETTE["blue"], lw=0.9, label="EGARCH-t conditional sd")
    for a, b, nm in (("2000-03-01", "2002-10-31", "dot-com bust"), ("2008-09-01", "2009-06-30", "GFC"), ("2020-02-18", "2020-06-30", "COVID")):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=PALETTE["red"], alpha=0.10, lw=0)
        ax.text(pd.Timestamp(a), 0.97, nm, transform=ax.get_xaxis_transform(), fontsize=7, va="top", color=PALETTE["red"])
    ax.set_yscale("log")
    ax.set_ylim(0.05, max(10, np.nanmax(ar) * 1.1))
    ax.set_ylabel("percent per day (log scale)")
    ax.legend(loc="lower left", ncol=3, fontsize=8)
    ax.set_title("Fitted conditional volatility vs absolute returns (zeros of |r| are off the log axis; crisis windows shaded)")
    _save(fig, rec, path)


def garch_oos(rec, path):
    """Out-of-sample QLIKE and MSE by model for both training samples."""
    _style()
    oos = rec["metrics"]["oos"]
    fig, axs = plt.subplots(len(oos), 2, figsize=(10.5, 3.4 * len(oos)), squeeze=False)
    for r, (sname, o) in enumerate(oos.items()):
        names = list(o["models"])
        for c, loss in enumerate(("qlike", "mse")):
            v = np.array([o["models"][n][loss] for n in names])
            base = o["models"]["garch-t"][loss]
            colors = [PALETTE["blue"] if n.endswith("-t") or n == "garch-normal" else PALETTE["gray"] for n in names]
            axs[r][c].barh(names, v - base, color=colors)
            axs[r][c].axvline(0, color=PALETTE["ink"], lw=1)
            axs[r][c].set_title(f"training from {sname}: {loss.upper()} minus GARCH-t (lower is better)", fontsize=9)
            axs[r][c].invert_yaxis()
    _save(fig, rec, path)


# ------------------------------------------------------------------------------------------------ Markov switching
def ms_probabilities(rec, path):
    _style()
    m = rec["metrics"]
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.4))
    for ax, key, title in zip(axs, ("gdp", "indpro"), ("US real GDP growth (quarterly, annualised)", "US industrial production growth (monthly, annualised)"), strict=True):
        s = m[key]["series"]
        d = pd.to_datetime(s["dates"])
        _shade(ax, s["dates"], s["nber"])
        ax.plot(d, _f(s["smooth_mean-K2"]), color=PALETTE["blue"], lw=1.4, label="smoothed P(low-mean regime), mean-switching K=2")
        ax.plot(d, _f(s["filt_mean-K2"]), color=PALETTE["orange"], lw=1.0, ls="--", label="filtered (uses data up to t only; parameters full-sample)")
        auc = m[key]["models"]["mean-K2"]["auc_smoothed"]
        ax.set_title(f"{title}; AUC(smoothed vs NBER) = {auc:.3f}", fontsize=10)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("probability")
    axs[0].legend(fontsize=7, loc="upper right")
    axs[1].set_xlabel("Grey = NBER recession months (latest vintage; dated with a lag of many months). Comparison is descriptive; sample ends 2019-12.", fontsize=8)
    _save(fig, rec, path)


def ms_accuracy_vs_separation(rec, path):
    _style()
    m = rec["metrics"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    a = m["mean_switching"]
    x = [r["separation"] for r in a]
    axs[0].plot(x, [r["acc_oracle_params"] for r in a], "s-", color=PALETTE["green"], label="oracle (true parameters)")
    axs[0].errorbar(x, [r["acc_estimated"] for r in a], yerr=[r["acc_estimated_sd"] / np.sqrt(r["reps"]) for r in a], fmt="o-", color=PALETTE["blue"], capsize=3, label="estimated (EM)")
    axs[0].plot(x, [r["acc_majority_baseline"] for r in a], ":", color=PALETTE["gray"], label="always the majority regime")
    axs[0].set_xlabel("separation d = (mu_1 - mu_0) / sigma")
    axs[0].set_ylabel("classification accuracy vs simulated state")
    axs[0].set_title("Mean-switching: accuracy vs separation")
    axs[0].legend(fontsize=8)
    v = m["variance_switching"]
    x = [r["variance_ratio"] for r in v]
    axs[1].plot(x, [r["acc_oracle_params"] for r in v], "s-", color=PALETTE["green"], label="oracle")
    axs[1].plot(x, [r["acc_estimated"] for r in v], "o-", color=PALETTE["blue"], label="estimated")
    axs[1].plot(x, [r["acc_majority_baseline"] for r in v], ":", color=PALETTE["gray"], label="majority regime")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("variance ratio sigma_1^2 / sigma_0^2")
    axs[1].set_title("Variance-switching: accuracy vs variance ratio")
    axs[1].legend(fontsize=8)
    _save(fig, rec, path)


# ------------------------------------------------------------------------------------------------ UC / unit root / cross-check
def uc_gap(rec, path):
    _style()
    s = rec["metrics"]["series"]
    d = pd.to_datetime(s["dates"])
    cyc, sd = _f(s["cycle_smoothed"]), _f(s["cycle_sd"])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    _shade(ax, s["dates"], s["nber"])
    ax.fill_between(d, cyc - 1.96 * sd, cyc + 1.96 * sd, color=PALETTE["blue"], alpha=0.15, lw=0, label="95% band (smoothed, given parameters)")
    ax.plot(d, cyc, color=PALETTE["blue"], lw=1.6, label="UC smoothed cycle (trend + AR(2) cycle)")
    ax.plot(d, _f(s["cycle_filtered"]), color=PALETTE["blue"], lw=0.8, ls=":", label="UC filtered (one-sided)")
    ax.plot(d, _f(s["cbo_gap"]), color=PALETTE["orange"], lw=1.6, label="CBO-style gap: 100 ln(GDP / GDPPOT)")
    ax.plot(d, _f(s["hp_gap"]), color=PALETTE["green"], lw=1.0, ls="--", label="HP(1600) gap")
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_ylabel("percent of trend / potential")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    mm = rec["metrics"]["models"]["slope_var"]
    ax.set_title(f"Output gap: UC vs CBO, corr = {mm['corr_smoothed_gap_vs_cbo']:.2f} (smoothed), {mm['corr_filtered_gap_vs_cbo']:.2f} (filtered)")
    _save(fig, rec, path)


def unitroot_size_power(rec, path):
    _style()
    rows = rec["metrics"]["size_power"]
    Tmax = max(r["T"] for r in rows)
    sel = [r for r in rows if r["T"] == Tmax]
    names = [r["dgp"] for r in sel]
    x = np.arange(len(sel))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for k, (key, lab, c) in enumerate((("adf", "ADF (AIC lag)", PALETTE["blue"]), ("pp", "Phillips-Perron", PALETTE["green"]), ("kpss", "KPSS", PALETTE["orange"]))):
        v = np.array([r[f"{key}_reject_rate"] for r in sel])
        lo = np.array([r[f"{key}_wilson"][0] for r in sel])
        hi = np.array([r[f"{key}_wilson"][1] for r in sel])
        ax.bar(x + (k - 1) * w, v, w, yerr=[v - lo, hi - v], color=c, capsize=2, label=lab)
    ax.axhline(0.05, color=PALETTE["ink"], ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(H0 of ADF/PP true)" if r["adf_null_true"] else f"{n}\n(H0 of KPSS true)" for n, r in zip(names, sel, strict=True)], fontsize=8)
    ax.set_ylabel("rejection rate at nominal 5% (Wilson 95% bars)")
    ax.set_title(f"Unit-root tests: size (rejections when H0 true) and power, T = {Tmax}")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def crosscheck_bars(recs, path):
    """Bar chart of the largest absolute disagreement between own implementations and statsmodels / arch, per check.
    ``recs`` is a list of (label, value, record)."""
    _style()
    labels = [r[0] for r in recs]
    vals = np.array([max(r[1], 1e-16) for r in recs])
    fig, ax = plt.subplots(figsize=(9.5, 0.33 * len(recs) + 1.8))
    y = np.arange(len(recs))
    ax.barh(y, vals, color=PALETTE["teal"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("max |own - reference| (log scale; floor 1e-16)")
    ax.set_title("Agreement of own implementations with statsmodels / arch (same data, same parameters)")
    _save(fig, recs[0][2], path)
