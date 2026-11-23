"""Figures for the real-data RMT module. Built ONLY from recorded benchmark JSON (see ``scripts/report_rmt_real.py``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from axiom.rmt import core as C  # noqa: E402
from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

EST_COLOR = {"sample": PALETTE["gray"], "lw": PALETTE["blue"], "clip": PALETTE["orange"], "ew": PALETTE["green"]}
EST_LABEL = {"sample": "sample cov", "lw": "Ledoit-Wolf", "clip": "MP clipping", "ew": "1/N"}


def _series(roll, w, key):
    cal = pd.to_datetime(roll["metrics"]["calendar"])
    s = roll["metrics"]["series"][str(w)]
    x = np.array([np.nan if v is None else v for v in s[key]], float)
    return cal[np.array(s["end"])], x


def synthetic_step(rec, path):
    _style()
    m = rec["metrics"]
    st = m["step"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    cols = {"63": PALETTE["red"], "250": PALETTE["blue"], "500": PALETTE["green"]}
    for w, d in st["example"].items():
        ax[0].plot(d["end"], d["share1"], color=cols[w], lw=1.1, label=f"window {w}")
    ax[0].axvline(st["t0"], color=PALETTE["ink"], ls="--", lw=1)
    for v in st["pop_share1"]:
        ax[0].axhline(v, color=PALETTE["gray"], ls=":", lw=1)
    ax[0].set_title("One-factor step: lambda_1 share", fontsize=9)
    ax[0].set_xlabel("day (window end); dashed: true change; dotted: population", fontsize=8)
    ax[0].set_ylabel("lambda_1 / N")
    ax[0].legend(fontsize=8)
    ws = ["63", "250", "500"]
    for i, c in enumerate(("share1", "ar", "mean_corr")):
        med = [st["delays"][w][c]["median"] for w in ws]
        lo = [st["delays"][w][c]["q25"] for w in ws]
        hi = [st["delays"][w][c]["q75"] for w in ws]
        x = np.arange(3) + 0.25 * (i - 1)
        ax[1].errorbar(x, med, yerr=[np.array(med) - lo, np.array(hi) - med], fmt="o", capsize=3, label=c,
                       color=[PALETTE["blue"], PALETTE["orange"], PALETTE["green"]][i])
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels(ws)
    ax[1].set_xlabel("window length (days)")
    ax[1].set_ylabel("delay after true change (days; median, IQR)", fontsize=8)
    ax[1].set_title("Detection delay (3 sd, 3 windows in a row)", fontsize=9)
    ax[1].legend(fontsize=8)
    ks = list(m["noise"])
    a = ax[2]
    xx = np.arange(len(ks))
    a.bar(xx - 0.2, [m["noise"][k]["frac_lam1_above_mp"] for k in ks], 0.4, color=PALETTE["orange"], label="lambda_1 > MP edge")
    a.bar(xx + 0.2, [m["noise"][k]["frac_lam1_above_tw"] for k in ks], 0.4, color=PALETTE["blue"], label="lambda_1 > TW95 edge")
    a.axhline(0.05, color=PALETTE["ink"], ls="--", lw=1)
    a.set_xticks(xx)
    a.set_xticklabels([k.replace("_", "\n") for k in ks], fontsize=8)
    a.set_title("Pure noise N=25: P(lambda_1 > edge); dashed 5%", fontsize=9)
    a.legend(fontsize=8)
    _save(fig, rec, path)


def timeseries(roll, crisis, path, w_main=250):
    _style()
    fig, ax = plt.subplots(4, 1, figsize=(12, 10.5), sharex=True)
    panels = [("share1", "lambda_1 / N (share of trace)"), ("ar", "absorption ratio (top N/5)"),
              ("mean_corr", "mean pairwise correlation"), ("div_ratio", "diversification ratio (1/N portfolio)")]
    ep = crisis["metrics"]["episodes"]["0.2"]
    spells = crisis["metrics"].get("nber_spells", [])
    for a, (k, lab) in zip(ax, panels):
        for w, c, lw_ in ((63, PALETTE["red"], 0.7), (w_main, PALETTE["blue"], 1.3), (500, PALETTE["green"], 1.0)):
            d, x = _series(roll, w, k)
            a.plot(d, x, color=c, lw=lw_, label=f"{w}-day window")
        for s, e in spells:
            a.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=PALETTE["gray"], alpha=0.18, lw=0)
        for e in ep:
            a.axvspan(pd.Timestamp(e["peak"]), pd.Timestamp(e["trough"]), color=PALETTE["red"], alpha=0.22, lw=0)
        a.set_ylabel(lab, fontsize=8)
    ax[0].legend(ncol=3, fontsize=8, loc="lower left")
    ax[0].set_title("Rolling RMT statistics, 25 Fama-French portfolios. Red bands: market drawdowns >= 20% "
                    "\n(peak to trough, derived from data); grey: NBER recessions (USREC)", fontsize=10)
    _save(fig, roll, path)


def spectra(roll, path, xmax=4.0):
    _style()
    sp = roll["metrics"]["spectra"]
    names = list(sp)
    fig, ax = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.2), sharey=True)
    ax = np.atleast_1d(ax)
    for a, nm in zip(ax, names):
        d = sp[nm]
        w = np.array(d["w"])
        N, T = d["N"], d["T"]
        q = N / T
        a.hist(w[w <= xmax], bins=np.linspace(0, xmax, 41), density=False, color=PALETTE["blue"], alpha=0.7)
        g = np.linspace(1e-3, xmax, 800)
        binw = xmax / 40
        a.plot(g, C.mp_pdf(g, q) * N * binw, color=PALETTE["red"], lw=1.4, label="Marchenko-Pastur (unit variance)")
        a.axvline(d["mp_edge"], color=PALETTE["red"], ls="--", lw=0.9, label=f"MP edge {d['mp_edge']:.2f}")
        a.axvline(d["tw_edge"], color=PALETTE["orange"], ls=":", lw=1.2, label=f"TW95 edge {d['tw_edge']:.2f}")
        off = w[w > xmax]
        if len(off):
            a.text(0.97, 0.80, "OFF SCALE (axis cut at %g):\nlambda_1 = " % xmax + ", ".join(f"{v:.1f}" for v in off) + "  -->",
                   transform=a.transAxes, ha="right", fontsize=8, color=PALETTE["red"], fontweight="bold")
        a.set_title(f"{nm.replace('_', ' ')}\nwindow ending {d['end_date']}  (N={N}, T={T})", fontsize=9)
        a.set_xlabel("eigenvalue of sample correlation")
        a.text(0.97, 0.66, f"lambda_1/N = {d['share1']:.2f}\nmean corr = {d['mean_corr']:.2f}", transform=a.transAxes,
               ha="right", fontsize=8)
    ax[0].set_ylabel("count of eigenvalues")
    ax[0].legend(fontsize=7, loc="upper left")
    _save(fig, roll, path)


def event_study(crisis, path, th="0.2"):
    _style()
    ev = crisis["metrics"]["event_study"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    labs = {"share1": "lambda_1 / N", "ar": "absorption ratio", "mean_corr": "mean correlation"}
    for i, w in enumerate((63, 250)):
        for j, c in enumerate(("share1", "ar", "mean_corr")):
            d = ev[f"{float(th)}|{w}|{c}"]
            x = np.array(d["offsets"])
            mu = np.array([np.nan if v is None else v for v in d["mean"]], float)
            lo = np.array([np.nan if v is None else v for v in d["lo90"]], float)
            hi = np.array([np.nan if v is None else v for v in d["hi90"]], float)
            un = np.array([np.nan if v is None else v for v in d["unconditional_mean"]], float)
            a = ax[i, j]
            a.fill_between(x, lo, hi, color=PALETTE["blue"], alpha=0.2, lw=0, label="90% bootstrap over episodes")
            a.plot(x, mu, color=PALETTE["blue"], marker="o", ms=3, label="mean change vs onset")
            a.plot(x, un, color=PALETTE["gray"], ls="--", label="unconditional (all dates)")
            a.axvline(0, color=PALETTE["ink"], lw=0.8)
            a.axhline(0, color=PALETTE["ink"], lw=0.5)
            a.set_title(f"{labs[c]}, {w}-day window", fontsize=9)
            if i == 1:
                a.set_xlabel("trading days relative to drawdown onset (peak)")
    ax[0, 0].legend(fontsize=7)
    n = crisis["metrics"]["n_episodes"][th]
    fig.suptitle(f"Event study around onsets of market drawdowns >= {float(th):.0%} (n={n} episodes, {crisis['config']['panel']}). "
                 "Change = feature(onset+h) - feature(onset)", fontsize=10, y=0.995)
    _save(fig, crisis, path)


def lead_lag(crisis, path):
    _style()
    ll = crisis["metrics"]["lead_lag"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for a, (tgt, kind) in zip(ax, (("log_rv21", "level"), ("log_rv21", "diff"), ("logVIX", "diff"))):
        for w, ls in ((63, "-"), (250, "--")):
            for c, col in (("share1", PALETTE["blue"]), ("ar", PALETTE["orange"]), ("mean_corr", PALETTE["green"])):
                d = ll.get(f"{c}|{w}|{tgt}|{kind}")
                if d:
                    a.plot(d["lags_days"], [np.nan if v is None else v for v in d["corr"]], color=col, ls=ls, lw=1.1,
                           label=f"{c} ({w}d)")
        a.axvline(0, color=PALETTE["ink"], lw=0.6)
        a.axhline(0, color=PALETTE["ink"], lw=0.6)
        a.set_title(f"corr(feature_t, {tgt}_t+lag), {kind}s", fontsize=9)
        a.set_xlabel("lag in days (negative: volatility leads the feature)")
    ax[0].set_ylabel("correlation")
    ax[0].legend(fontsize=6.5, ncol=2)
    _save(fig, crisis, path)


def roc(crisis, path):
    _style()
    r = crisis["metrics"]["roc_all_available"]
    A = crisis["metrics"]["auc"]["all_available|expanding_rank"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    cols = {"rv21": PALETTE["ink"], "ar_250": PALETTE["orange"], "share1_250": PALETTE["blue"],
            "mean_corr_250": PALETTE["green"], "mean_corr_63": PALETTE["purple"]}
    for k, d in r.items():
        a = A["auc"][k]
        ax[0].plot(d["fpr"], d["tpr"], color=cols[k], lw=1.4, label=f"{k}: AUC {a['auc']:.3f} [{a['lo']:.2f}, {a['hi']:.2f}]")
    ax[0].plot([0, 1], [0, 1], color=PALETTE["gray"], ls=":")
    ax[0].set_xlabel("false positive rate")
    ax[0].set_ylabel("true positive rate")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_title(f"ROC: 10% breach within 60d (expanding-rank scores, from {A['start']})", fontsize=9)
    # AUC by period for all features
    keys = ["rv21", "rv63", "rv250", "share1_63", "ar_63", "mean_corr_63", "share1_250", "ar_250", "mean_corr_250"]
    per = [p for p in ("all_available|expanding_rank", "from_1950|expanding_rank", "from_1990|expanding_rank")
           if p in crisis["metrics"]["auc"]]
    x = np.arange(len(keys))
    for i, p in enumerate(per):
        au = crisis["metrics"]["auc"][p]["auc"]
        y = np.array([au[k]["auc"] for k in keys])
        e = np.array([[au[k]["auc"] - au[k]["lo"] for k in keys], [au[k]["hi"] - au[k]["auc"] for k in keys]])
        ax[1].errorbar(x + 0.25 * (i - 1), y, yerr=e, fmt="o", ms=4, capsize=2, label=p.split("|")[0].replace("_", " "))
    ax[1].axhline(0.5, color=PALETTE["gray"], ls=":")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax[1].set_ylabel("AUC (95% block-bootstrap CI)")
    ax[1].set_title("AUC by feature and test period (rv* = realised-vol baselines)", fontsize=9)
    ax[1].legend(fontsize=8)
    _save(fig, crisis, path)


def oos_vol(rec, path):
    _style()
    m = rec["metrics"]
    keys = [k for k in ("P25_T500", "P48_T500") if k in m]
    fig, ax = plt.subplots(1, len(keys) + 1, figsize=(5.0 * (len(keys) + 1), 4.6))
    pers = ["full", "block1", "block2", "block3", "block4"]
    for a, k in zip(ax, keys):
        d = m[k]
        x = np.arange(len(pers))
        for i, e in enumerate(("sample", "lw", "clip", "ew")):
            a.bar(x + 0.2 * (i - 1.5), [d["periods"][p]["est"][e]["gross"]["vol_ann"] * 100 for p in pers], 0.2,
                  color=EST_COLOR[e], label=EST_LABEL[e])
        a.set_xticks(x)
        a.set_xticklabels([f"{p}\n{d['periods'][p]['start'][:4]}-{d['periods'][p]['end'][:4]}" for p in pers], fontsize=7)
        a.set_ylabel("OOS annualised volatility (%)")
        a.set_title(f"{d['panel']}: min-variance, {d['window']}d window, 21d hold", fontsize=9)
    ax[0].legend(fontsize=8)
    d = m["P25_T500"]
    yrs = np.array(d["years"])
    for e in ("sample", "lw", "clip", "ew"):
        v = np.array([np.nan if x is None else x * 100 for x in d["yearly_vol"][e]], float)
        ax[-1].plot(yrs, v, color=EST_COLOR[e], lw=1.1, label=EST_LABEL[e])
    ax[-1].set_yscale("log")
    ax[-1].set_xlabel("calendar year")
    ax[-1].set_ylabel("realised vol by year (%)")
    ax[-1].set_title("P25, 500d: yearly realised volatility", fontsize=9)
    _save(fig, rec, path)
