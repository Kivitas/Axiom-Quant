"""Figures for the TDA module. Built ONLY from recorded benchmark JSON (tda_validation, tda_synth_regime, tda_real_regime)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from axiom.tda import persistence as P
from axiom.viz.plots import PALETTE, _save, _style

C = PALETTE


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], dtype=float)


def _diag_axes(ax, dgms, colors, labels, lim=None):
    mx = max([d[:, 1].max() for d in dgms if len(d)] + [1e-9])
    for d, c, lb in zip(dgms, colors, labels):
        if len(d):
            ax.scatter(d[:, 0], d[:, 1], s=9, color=c, alpha=0.8, label=lb, linewidths=0)
    ax.plot([0, mx * 1.05], [0, mx * 1.05], color=C["gray"], lw=0.8)
    ax.set_xlabel("birth")
    ax.set_ylabel("death")
    ax.legend(fontsize=7, loc="lower right")


def _dg(g, key):
    v = g.get(key)
    return np.array(v, dtype=float).reshape(-1, 2) if v else np.zeros((0, 2))


def shape_gallery(rec, path):
    """Validation shapes of known topology: cloud, persistence diagram, barcode (longest bars of H1 and H2)."""
    _style()
    gal = rec["metrics"]["gallery"]
    sh = rec["metrics"]["shapes"]
    names = ["circle", "two_circles", "figure_eight", "noise", "sphere", "torus"]
    fig = plt.figure(figsize=(15, 8.6))
    for j, nm in enumerate(names):
        g = gal[nm]
        X = np.array(g["points"], dtype=float)
        if X.shape[1] == 3:
            ax = fig.add_subplot(3, 6, j + 1, projection="3d")
            ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=2, color=C["blue"])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
        else:
            ax = fig.add_subplot(3, 6, j + 1)
            ax.scatter(X[:, 0], X[:, 1], s=4, color=C["blue"])
            ax.set_aspect("equal")
        exp = f"H1={sh[nm]['expected_h1']}" + (f", H2={sh[nm]['expected_h2']}" if sh[nm]["expected_h2"] is not None else "")
        ax.set_title(f"{nm.replace('_', ' ')} (n={sh[nm]['n']})\nexpected {exp}", fontsize=9)
        ax2 = fig.add_subplot(3, 6, 6 + j + 1)
        d0, d1, d2 = _dg(g, "dgm0"), _dg(g, "dgm1"), _dg(g, "dgm2")
        _diag_axes(ax2, [d0, d1, d2], [C["gray"], C["red"], C["green"]], ["H0", "H1", "H2"])
        ax3 = fig.add_subplot(3, 6, 12 + j + 1)
        bars = [(1, b, d) for b, d in d1[np.argsort(-(d1[:, 1] - d1[:, 0]))][:6]] if len(d1) else []
        bars += [(2, b, d) for b, d in d2[np.argsort(-(d2[:, 1] - d2[:, 0]))][:3]] if len(d2) else []
        for i, (dim, b, d) in enumerate(bars):
            ax3.hlines(i, b, d, color=C["red"] if dim == 1 else C["green"], lw=3)
        ax3.set_yticks([])
        ax3.set_xlabel("filtration (distance)")
        ax3.set_title("barcode: longest H1 (red), H2 (green)", fontsize=8)
        ax3.grid(False)
    _save(fig, rec, path)


def example_landscapes(rec, path):
    """Cloud -> diagram -> persistence landscapes lambda_1..3 for a circle, a figure eight and pure noise."""
    _style()
    gal = rec["metrics"]["gallery"]
    names = ["circle", "figure_eight", "noise"]
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.5))
    for j, nm in enumerate(names):
        g = gal[nm]
        X = np.array(g["points"], dtype=float)
        axs[0, j].scatter(X[:, 0], X[:, 1], s=5, color=C["blue"])
        axs[0, j].set_aspect("equal")
        axs[0, j].set_title(nm.replace("_", " "))
        d1 = _dg(g, "dgm1")
        _diag_axes(axs[1, j], [_dg(g, "dgm0"), d1], [C["gray"], C["red"]], ["H0", "H1"])
        grid = np.linspace(0, max(d1[:, 1].max() if len(d1) else 1, 1e-3) * 1.02, 400)
        lam = P.landscape(d1, grid, kmax=3)
        for k in range(lam.shape[0]):
            axs[2, j].plot(grid, lam[k], color=[C["red"], C["orange"], C["purple"]][k], label=f"$\\lambda_{k + 1}$")
        axs[2, j].set_xlabel("t")
        axs[2, j].set_title(f"H1 landscape: L1={P.landscape_norm(d1, 1):.3f}, L2={P.landscape_norm(d1, 2):.3f}", fontsize=9)
        axs[2, j].legend(fontsize=7)
    _save(fig, rec, path)


def validation_summary(rec, path):
    """Stability theorem, landscape norm vs signal strength, circle lifetime vs radius."""
    _style()
    m = rec["metrics"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    st = m["stability"]["points"]
    for cl, col in (("noisy_circle", C["blue"]), ("gaussian_cloud", C["orange"])):
        pts = [s for s in st if s["cloud"] == cl]
        axs[0].scatter([s["delta"] for s in pts], [max(s["bn_h0"], s["bn_h1"]) for s in pts], s=14, color=col, label=f"{cl} (max over H0, H1)")
    dd = np.array([s["delta"] for s in st])
    xs = np.linspace(dd.min(), dd.max(), 50)
    axs[0].plot(xs, 2 * xs, color=C["red"], lw=1.4, label="bound $2\\delta$")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("max point displacement $\\delta$")
    axs[0].set_ylabel("bottleneck distance")
    axs[0].set_title(f"Stability: max ratio d_B/(2 delta) = {m['stability']['max_ratio_bottleneck_over_2delta']:.2f}, "
                     f"violations {m['stability']['n_violations']}", fontsize=9)
    axs[0].legend(fontsize=7)
    L = m["landscape_vs_signal"]
    sd = np.array([x["noise_sd"] for x in L])
    for key, col, lb in (("L1", C["blue"], "L1 norm"), ("L2", C["orange"], "L2 norm")):
        mu, se = np.array([x[f"{key}_mean"] for x in L]), np.array([x[f"{key}_se"] for x in L])
        axs[1].errorbar(sd, mu, 2 * se, color=col, marker="o", ms=4, label=lb)
    ns = m["pure_noise_landscape_L1_L2"]
    axs[1].axhline(ns[0], color=C["blue"], ls=":", lw=1, label="Gaussian-noise cloud L1")
    axs[1].axhline(ns[1], color=C["orange"], ls=":", lw=1, label="Gaussian-noise cloud L2")
    axs[1].invert_xaxis()
    axs[1].set_xlabel("noise sd added to the unit circle (signal strength grows to the right)")
    axs[1].set_ylabel("H1 landscape norm (mean +/- 2 se)")
    axs[1].set_title("Landscape norm vs signal strength", fontsize=10)
    axs[1].legend(fontsize=7)
    cs = m["circle_radius_scaling"]
    axs[2].plot([c["r"] for c in cs], [c["lifetime"] for c in cs], "o-", color=C["blue"], label="longest H1 lifetime")
    axs[2].plot([c["r"] for c in cs], [c["death"] for c in cs], "s--", color=C["green"], label="its death scale")
    r = np.array([c["r"] for c in cs])
    axs[2].plot(r, np.sqrt(3) * r, color=C["gray"], lw=1, label="$\\sqrt{3}\\,r$ (theory, death)")
    axs[2].set_xlabel("circle radius r")
    axs[2].set_ylabel("filtration scale")
    axs[2].set_title("Circle: lifetime scales with r; death at sqrt(3) r", fontsize=10)
    axs[2].legend(fontsize=7)
    _save(fig, rec, path)


def synth_regime(rec, path):
    """Mean z-score paths (vs replication's own calibration windows) of each feature, correlation change vs vol-only change."""
    _style()
    cfg, m = rec["config"], rec["metrics"]
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.4), sharex=True)
    spec = [("h1_L2", C["red"], "H1 L2 norm (standardised)"), ("h0_total", C["purple"], "H0 total persistence"),
            ("lambda1", C["blue"], "lambda_1"), ("mean_corr", C["teal"], "mean correlation"), ("rv", C["orange"], "volatility"),
            ("h1_L2_rawcloud", C["gray"], "H1 L2, NO standardisation")]
    for i, sn in enumerate(["corr_change", "vol_change_only"]):
        mp = m["mean_z_path"][sn]
        ends = np.array(mp["ends"])
        for j, rng_ in enumerate([(-6, 30), (-6, 6)]):
            ax = axs[i, j]
            for f, col, lb in spec:
                z = _arr(mp[f])
                ax.plot(ends, z, color=col, lw=1.3, label=lb)
            ax.axvline(cfg["T0"], color=C["ink"], ls="--", lw=1)
            ax.axvline(cfg["T0"] + cfg["window"], color=C["ink"], ls=":", lw=1)
            ax.set_ylim(*rng_ if j == 0 else (-6, 6))
            ax.set_title(f"{sn.replace('_', ' ')}: mean z over {m['scenarios'][sn]['h1_L2']['n_reps']} replications"
                         + (" (zoom)" if j else ""), fontsize=10)
            if i == 1:
                ax.set_xlabel("window end (day); dashed = change date, dotted = first fully post-change window end")
            if j == 0:
                ax.set_ylabel("mean z")
    axs[0, 0].legend(fontsize=7, ncol=2)
    _save(fig, rec, path)


def _episodes(rec, th):
    return [(pd.Timestamp(e["onset"]), pd.Timestamp(e["trough"])) for e in rec["metrics"]["episodes"][th]]


def real_timeseries(rec, path, start=None):
    """Market wealth with derived drawdown episodes shaded, H1 landscape norms, lambda_1 and VIX/volatility."""
    _style()
    s = rec["metrics"]["series"]
    d = pd.to_datetime(s["dates"])
    msk = (d >= pd.Timestamp(start)) if start else np.ones(len(d), bool)
    with_vix = start is not None
    n = 4 if with_vix else 3
    fig, axs = plt.subplots(n, 1, figsize=(13, 2.4 * n + 1), sharex=True)
    wealth = _arr(s["wealth_at_end"])
    axs[0].semilogy(d[msk], wealth[msk], color=C["ink"], lw=1)
    axs[0].set_ylabel("market wealth (log)")
    for th, col, lb in (("10", C["orange"], "10% drawdown (onset to trough)"), ("20", C["red"], "20% drawdown (onset to trough)")):
        for k, (a, b) in enumerate(_episodes(rec, th)):
            for ax in axs:
                ax.axvspan(a, b, color=col, alpha=0.18 if th == "10" else 0.30, lw=0, label=lb if k == 0 and ax is axs[0] else None)
    axs[0].legend(fontsize=7, loc="upper left")
    for key, col, lb in (("ports6_w50_h1_L1", C["blue"], "H1 L1 norm"), ("ports6_w50_h1_L2", C["purple"], "H1 L2 norm")):
        axs[1].plot(d[msk], _arr(s[key])[msk], color=col, lw=0.9, label=lb)
    axs[1].set_yscale("log")
    axs[1].set_ylabel("landscape norm (6 portfolios, 50 d)")
    axs[1].legend(fontsize=7, loc="upper left")
    axs[2].plot(d[msk], _arr(s["ports6_w50_lambda1"])[msk], color=C["teal"], lw=0.9, label="lambda_1 of window correlation")
    axs[2].set_ylabel("lambda_1")
    ax2 = axs[2].twinx()
    ax2.plot(d[msk], _arr(s["w50_rv"])[msk], color=C["orange"], lw=0.8, alpha=0.8)
    ax2.set_ylabel("market realised vol (ann.)", color=C["orange"])
    ax2.grid(False)
    axs[2].legend(fontsize=7, loc="upper left")
    if with_vix:
        axs[3].plot(d[msk], _arr(s["vix"])[msk], color=C["red"], lw=0.9)
        axs[3].set_ylabel("VIX")
    if start:
        axs[-1].set_xlim(pd.Timestamp(start), d.max() + pd.Timedelta(days=60))
    axs[-1].set_xlabel("window end date")
    _save(fig, rec, path)


def event_study(rec, path):
    """Mean trailing-z of each series around drawdown onsets (peak dates), with bootstrap-over-events 95% band."""
    _style()
    ev = rec["metrics"]["event_study"]
    names = [("ports6_w50_h1_L2", "H1 L2 norm", C["purple"]), ("ports6_w50_h1_L1", "H1 L1 norm", C["blue"]),
             ("ports6_w50_lambda1", "lambda_1", C["teal"]), ("w50_rv", "market vol", C["orange"]), ("vix", "VIX", C["red"])]
    fig, axs = plt.subplots(2, 5, figsize=(17, 6.2), sharey="row")
    for i, th in enumerate(["10", "20"]):
        off = np.array(ev[th]["offsets_days"])
        for j, (k, lb, col) in enumerate(names):
            ax = axs[i, j]
            sr = ev[th]["series"][k]
            if sr.get("mean"):
                ax.plot(off, _arr(sr["mean"]), color=col, lw=1.5)
                ax.fill_between(off, _arr(sr["lo"]), _arr(sr["hi"]), color=col, alpha=0.2, lw=0)
            ax.axhline(0, color=C["gray"], lw=0.8)
            ax.axvline(0, color=C["ink"], ls="--", lw=0.8)
            ax.set_title(f"{lb}: {th}% drawdowns (n={sr['n']})", fontsize=9)
            if i == 1:
                ax.set_xlabel("trading days from drawdown onset (peak)")
            if j == 0:
                ax.set_ylabel("z vs previous 250 days")
    _save(fig, rec, path)


def roc_curves(rec, path):
    """ROC of the raw (a priori signed) scores for 'a 10% drawdown begins within 60 days', 1950+ and 1990+."""
    _style()
    s = rec["metrics"]["series"]
    d = pd.to_datetime(s["dates"])
    y = _arr(s["label_dd10"])
    specs = [("ports6_w50_h1_L2", "H1 L2 norm", C["purple"], "-"), ("ports6_w50_h1_L1", "H1 L1 norm", C["blue"], "-"),
             ("ports6_w50_lambda1", "lambda_1", C["teal"], "--"), ("ports6_w50_mean_corr", "mean corr", C["green"], "--"),
             ("w50_rv", "realised vol", C["orange"], "--"), ("vix", "VIX", C["red"], ":")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (lab, t0) in zip(axs, (("1950+", "1950-01-01"), ("1990+", "1990-01-01"))):
        m = (d >= pd.Timestamp(t0)) & np.isfinite(y)
        for key, lb, col, ls in specs:
            x = _arr(s[key])
            ok = m & np.isfinite(x)
            if ok.sum() < 50:
                continue
            sc, yy = x[ok], y[ok]
            order = np.argsort(-sc)
            tp, fp = np.cumsum(yy[order]), np.cumsum(1 - yy[order])
            tpr, fpr = tp / yy.sum(), fp / (1 - yy).sum()
            a = rec["metrics"]["auc"].get(f"dd10_all|{lab}|{key}", {}).get("auc")
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.5, label=f"{lb} (AUC {a:.3f})" if a is not None else lb)
        ax.plot([0, 1], [0, 1], color=C["gray"], lw=0.8)
        ax.set_title(f"ROC, windows ending {lab}: 10% drawdown onset within 60 days", fontsize=9)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_aspect("equal")
    _save(fig, rec, path)


def leadlag(rec, path):
    """Cross-correlation of 20-day log changes of the H1 L2 norm with those of VIX, vol and lambda_1 (block-bootstrap bands)."""
    _style()
    ll = rec["metrics"]["leadlag"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, (k, lb, col) in zip(axs, (("vix", "VIX", C["red"]), ("rv", "market realised vol", C["orange"]), ("lambda1", "lambda_1", C["teal"]))):
        lag = np.array(ll[k]["lags_days"])
        ax.plot(lag, ll[k]["corr"], color=col, marker="o", ms=3)
        ax.fill_between(lag, ll[k]["lo"], ll[k]["hi"], color=col, alpha=0.2, lw=0)
        ax.axhline(0, color=C["gray"], lw=0.8)
        ax.axvline(0, color=C["ink"], ls="--", lw=0.8)
        ax.set_title(f"corr(d TDA_t, d {lb}_(t+lag)); lag>0: TDA leads", fontsize=9)
        ax.set_xlabel("lag (trading days)")
    axs[0].set_ylabel("correlation (1990+)")
    _save(fig, rec, path)
