"""Figures for the Wasserstein module. Built ONLY from recorded benchmark JSON (integrity rules)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

P = PALETTE


def transport_plans(rec, path):
    _style()
    m = rec["metrics"]
    x, y = np.array(m["x"]), np.array(m["y"])
    ox, oy = np.argsort(x[:, 0]), np.argsort(y[:, 0])
    plans = [("exact LP (unregularised)", np.array(m["plan_exact"]))]
    for k in sorted(m["plans"], key=lambda s: -float(s)):
        plans.append((f"Sinkhorn, eps = {float(k):g}", np.array(m["plans"][k])))
    fig, ax = plt.subplots(2, len(plans), figsize=(3.3 * len(plans), 6.6), gridspec_kw={"height_ratios": [1, 1]})
    for j, (title, Pm) in enumerate(plans):
        a = ax[0, j]
        a.imshow(Pm[np.ix_(ox, oy)], cmap="Blues", aspect="auto", vmin=0, vmax=max(p[1].max() for p in plans))
        a.set_title(title, fontsize=9)
        a.set_xlabel("target point (sorted by x1)")
        a.set_ylabel("source point (sorted by x1)")
        a.grid(False)
        b = ax[1, j]
        b.scatter(x[:, 0], x[:, 1], s=14, color=P["blue"], zorder=3)
        b.scatter(y[:, 0], y[:, 1], s=14, color=P["orange"], zorder=3)
        mx = Pm.max()
        for i in range(Pm.shape[0]):
            for k in np.where(Pm[i] > 0.02 * mx)[0]:
                b.plot([x[i, 0], y[k, 0]], [x[i, 1], y[k, 1]], color=P["gray"], lw=0.3 + 3.0 * Pm[i, k] / mx, alpha=0.5)
        b.set_aspect("equal", adjustable="datalim")
        b.set_xlabel("x1")
        b.set_ylabel("x2")
    fig.suptitle("Optimal-transport plans between two 2-D samples: entropic blur vanishes as eps -> 0 (blue: source, orange: target)", fontsize=10)
    _save(fig, rec, path)


def sinkhorn_convergence_bias(rec, path):
    _style()
    m = rec["metrics"]
    rows = m["rows"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    cols = [P["blue"], P["teal"], P["green"], P["orange"], P["red"], P["purple"]]
    for r, c in zip(rows, cols):
        h = np.array(r["err_hist"])
        ax[0].semilogy(20 * np.arange(len(h)) + 5, h, color=c, label=f"eps={r['eps']:g}")
    ax[0].set_xlabel("iteration (final eps-stage)")
    ax[0].set_ylabel("L1 row-marginal error")
    ax[0].set_title("Log-domain Sinkhorn convergence")
    ax[0].legend(fontsize=8)
    e = np.array([r["eps"] for r in rows])
    ex = m["exact_cost_lp"]
    ax[1].loglog(e, np.abs([r["cost"] - ex for r in rows]), "o-", color=P["blue"], label="<P,C> - exact")
    ax[1].loglog(e, np.abs([r["reg_cost"] - ex for r in rows]), "s--", color=P["orange"], label="OT_eps - exact (entropic value)")
    ax[1].loglog(e, np.abs([r["divergence"] - ex for r in rows]), "^-", color=P["green"], label="Sinkhorn divergence - exact")
    ax[1].set_xlabel("eps")
    ax[1].set_ylabel("absolute gap to exact OT cost")
    ax[1].set_title(f"Entropic bias (slope of <P,C> gap: {m['loglog_slope_cost_gap_vs_eps']:.2f})")
    ax[1].legend(fontsize=7)
    ax[2].loglog(e, [r["iters"] for r in rows], "o-", color=P["purple"])
    nc = [r for r in rows if not r["converged"]]
    ax[2].loglog([r["eps"] for r in nc], [r["iters"] for r in nc], "x", color=P["red"], ms=10, label="hit iteration cap (not converged)")
    if nc:
        ax[2].legend(fontsize=7)
    ax[2].set_xlabel("eps")
    ax[2].set_ylabel("iterations (to marginal error < 1e-9, cap 20000)")
    ax[2].set_title("Cost of small eps")
    nv = m["naive"]
    ax[3].bar(np.arange(len(nv)), [1.0 if r["finite"] and r["marg_err"] is not None and r["marg_err"] < 1e-3 else 0.0 for r in nv],
              color=[P["green"] if r["finite"] and r["marg_err"] is not None and r["marg_err"] < 1e-3 else P["red"] for r in nv])
    ax[3].set_xticks(np.arange(len(nv)), [f"eps={r['eps']:g}" for r in nv])
    ax[3].set_yticks([0, 1], ["failed", "ok"])
    ax[3].set_title("Naive kernel Sinkhorn (2000 it.)\nlog-domain stays finite at all of these")
    _save(fig, rec, path)


def sliced_convergence(rec, path):
    _style()
    cs = rec["metrics"]["cases"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for c, col in zip(cs, (P["blue"], P["orange"])):
        L = np.array(c["nproj"])
        ax[0].errorbar(L, c["mean"], yerr=np.array(c["sd"]), fmt="o-", color=col, capsize=2, label=f"d={c['d']} (mean +- sd over draws)")
        ax[0].axhline(c["truth_sw2"], color=col, ls=":", lw=1.2)
        ax[1].loglog(L, c["sd"], "o-", color=col, label=f"d={c['d']}: slope {c['slope_sd_vs_L']:.2f}")
    L = np.array(cs[0]["nproj"], float)
    ax[1].loglog(L, cs[0]["sd"][0] * (L / L[0]) ** -0.5, "k--", lw=1, label="L^(-1/2)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("number of projections L")
    ax[0].set_ylabel("sliced W2 (fixed samples)")
    ax[0].set_title("Sliced W2 vs closed form (dotted)")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("number of projections L")
    ax[1].set_ylabel("sd of the estimate over direction draws")
    ax[1].set_title("Monte-Carlo convergence in L")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def val_1d_convergence(rec, path):
    _style()
    c = rec["metrics"]["convergence"]
    n = np.array(c["n"], float)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].loglog(n, c["rmse_w1_shift"], "o-", color=P["blue"], label=f"W1, location shift (slope {c['slope_rmse_w1_shift']:.2f})")
    ax[0].loglog(n, c["rmse_w2sq_scale"], "s-", color=P["orange"], label=f"W2^2, N(0,1) vs N(1,4) (slope {c['slope_rmse_w2sq_scale']:.2f})")
    ax[0].loglog(n, c["rmse_w1_shift"][0] * (n / n[0]) ** -0.5, "k--", lw=1, label="n^(-1/2)")
    ax[0].set_xlabel("n per sample")
    ax[0].set_ylabel("RMSE vs closed form")
    ax[0].set_title("Empirical W vs Gaussian closed form")
    ax[0].legend(fontsize=8)
    ax[1].loglog(n, c["null_w1_mean"], "o-", color=P["red"], label=f"mean W1 under H0 (slope {c['slope_null_w1_mean']:.2f})")
    ax[1].loglog(n, c["null_w1_sd"], "s--", color=P["gray"], label="sd of W1 under H0")
    ax[1].set_xlabel("n per sample")
    ax[1].set_title("Finite-sample bias of W1 when mu = nu")
    ax[1].legend(fontsize=8)
    ax[2].semilogx(n, c["bias_w2sq_scale"], "o-", color=P["teal"])
    ax[2].axhline(0, color=P["gray"], lw=0.8)
    ax[2].set_xlabel("n per sample")
    ax[2].set_ylabel("bias of W2^2 estimate")
    ax[2].set_title("Bias of empirical W2^2 (truth 2)")
    _save(fig, rec, path)


def barycenters(rec, path):
    _style()
    m = rec["metrics"]
    x = np.array(m["x"])
    A = np.array(m["A"])
    dx = x[1] - x[0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    for k in range(A.shape[1]):
        ax[0].plot(x, A[:, k] / dx, color=P["gray"], lw=1.2)
    cols = [P["blue"], P["teal"], P["green"], P["orange"], P["red"]]
    for (eps, b), c in zip(m["bars"].items(), cols):
        ax[0].plot(x, np.array(b) / dx, color=c, lw=1.4, label=f"entropic eps={float(eps):g}")
    ax[0].plot(x, st.norm.pdf(x, m["bregman_truth_mean"], m["bregman_truth_sd"]), "k--", lw=1.2, label="exact W2 barycenter N(1,1)")
    ax[0].set_title("Fixed-support barycenter of N(-2,1), N(4,1) (grey)")
    ax[0].set_xlabel("x")
    ax[0].legend(fontsize=7)
    br = m["bregman"]
    ax[1].semilogx([r["eps"] for r in br], [r["sd"] for r in br], "o-", color=P["orange"], label="barycenter sd")
    ax[1].axhline(m["bregman_truth_sd"], color="k", ls="--", lw=1, label="exact sd = 1")
    ax[1].set_xlabel("eps")
    ax[1].set_title("Entropic blur: sd -> 1 as eps -> 0")
    ax[1].legend(fontsize=8)
    ex = m["exact_1d"]
    ax[2].loglog([r["n"] for r in ex], [r["w2_to_truth"] for r in ex], "o-", color=P["blue"])
    ax[2].set_xlabel("n per input sample")
    ax[2].set_ylabel("W2 to the Gaussian barycenter")
    ax[2].set_title("Exact 1-D barycenter (quantile average)")
    _save(fig, rec, path)


def _roc(null_max, alt_max):
    thr = np.unique(np.concatenate([null_max, alt_max, [np.inf]]))[::-1]
    fpr = np.array([(null_max >= t).mean() for t in thr])
    tpr = np.array([(alt_max >= t).mean() for t in thr])
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def detector_roc_delay(rec, path):
    _style()
    m = rec["metrics"]
    items = [("1d", "mean_shift", "mean shift 0 -> 0.6"), ("1d", "var_shift", "variance x2.25"), ("1d", "tail_shift", "tail-only (t3, equal var)"),
             ("corr2", "corr_shift", "2-D correlation 0 -> 0.7"), ("corr8", "corr_shift", "8-D equicorrelation 0 -> 0.35")]
    names = {"W1": "W1 (sliced if d>1)", "var": "variance ratio", "KS": "KS", "mean": "mean (Welch t)", "corr": "correlation-matrix", "W1_CUSUM": "W1 + CUSUM"}
    colors = {"W1": P["blue"], "var": P["orange"], "KS": P["green"], "mean": P["purple"], "corr": P["red"], "W1_CUSUM": P["teal"]}
    fig, ax = plt.subplots(2, len(items), figsize=(3.6 * len(items), 7.2))
    for j, (g, s, title) in enumerate(items):
        sc = m[g]["scenarios"][s]
        for k in names:
            if k not in sc:
                continue
            fpr, tpr, auc = _roc(np.array(sc[k]["null_max_pre"]), np.array(sc[k]["alt_max_post"]))
            ax[0, j].plot(fpr, tpr, color=colors[k], lw=1.5, label=f"{names[k]} (AUC {auc:.2f})")
        ax[0, j].plot([0, 1], [0, 1], color=P["gray"], lw=0.8, ls=":")
        ax[0, j].set_title(title, fontsize=9)
        ax[0, j].set_xlabel("false-alarm prob. per run (pre-change window)")
        ax[0, j].set_ylabel("detection prob. (post-change window)")
        ax[0, j].legend(fontsize=6.5, loc="lower right")
        ks = [k for k in names if k in sc]
        pw = [sc[k]["power"] for k in ks]
        ax[1, j].bar(np.arange(len(ks)), pw, color=[colors[k] for k in ks])
        for i, k in enumerate(ks):
            d = sc[k]["median_delay_detected"]
            ax[1, j].text(i, pw[i] + 0.02, "n/a" if d is None else f"{d:.0f}d", ha="center", fontsize=8)
        ax[1, j].set_xticks(np.arange(len(ks)), [names[k].split(" (")[0] for k in ks], rotation=35, ha="right", fontsize=7)
        ax[1, j].set_ylim(0, 1.15)
        ax[1, j].set_ylabel("power at 5% per-run false alarm")
        ax[1, j].set_title("power; label = median delay (days)", fontsize=8)
    _save(fig, rec, path)


def real_series(rec, path):
    _style()
    m = rec["metrics"]
    s = m["series"]
    d = pd.to_datetime(s["date"])
    fig, ax = plt.subplots(4, 1, figsize=(12, 9.5), sharex=True)
    ax[0].semilogy(d, s["cum"], color=P["ink"], lw=0.8)
    ax[0].set_ylabel("total market index (log)")
    for a, key, lab, col in ((ax[1], "W1", "W1: last 21 d vs previous 252 d (percent)", P["blue"]), (ax[2], "rv21", "21-day realised vol of Mkt-RF (percent/day)", P["orange"]),
                             (ax[3], "vix", "VIX (FRED VIXCLS, from 1990)", P["purple"])):
        a.plot(d, np.array(s[key], float), color=col, lw=0.7)
        a.set_ylabel(lab, fontsize=8)
    ax[1].set_yscale("log")
    ax[2].set_yscale("log")
    for e in m["episodes"]:
        for a in ax:
            a.axvspan(pd.Timestamp(e["peak"]), pd.Timestamp(e["trough"]), color=P["red"], alpha=0.18, lw=0)
    ax[0].set_title(f"Rolling Wasserstein distance vs volatility and VIX; shaded: {m['n_episodes']} data-derived bear episodes (peak to trough, -20% rule)")
    _save(fig, rec, path)


def event_study_auc(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    cols = {"W1": P["blue"], "rv21": P["orange"], "vol_ratio": P["green"], "vix": P["purple"]}
    labs = {"W1": "W1 (21 vs 252 d)", "rv21": "realised vol 21 d", "vol_ratio": "log vol ratio 21/252", "vix": "VIX level"}
    for a, key, title in ((ax[0], "event_study", "Event study 1931+"), (ax[1], "event_study_1991", "Event study 1991+ (with VIX)")):
        es = m[key]
        off = np.array(es["offsets"])
        for k, v in es["series"].items():
            if "mean" not in v:
                continue
            a.plot(off, v["mean"], color=cols[k], lw=1.5, label=f"{labs[k]} (n={v['n_episodes']})")
            a.fill_between(off, v["lo"], v["hi"], color=cols[k], alpha=0.15, lw=0)
        a.axhline(0.5, color=P["gray"], ls=":", lw=1)
        a.axvline(0, color=P["red"], lw=1)
        a.set_xlabel("trading days relative to the episode peak")
        a.set_ylabel("expanding percentile of the score (past data only)")
        a.set_title(title)
        a.legend(fontsize=7)
    t = m["auc"]["peak|1991+|not_in_drawdown"]["auc"]
    t2 = m["auc"]["peak|1931+|not_in_drawdown"]["auc"]
    ks = [("1931+", k, t2[k]) for k in ("W1", "rv21", "vol_ratio")] + [("1991+", k, t[k]) for k in ("W1", "rv21", "vol_ratio", "vix")]
    for i, (_smp, k, v) in enumerate(ks):
        ax[2].errorbar(v["auc"], i, xerr=[[v["auc"] - v["lo"]], [v["hi"] - v["auc"]]], fmt="o", color=cols[k], capsize=3)
    ax[2].axvline(0.5, color=P["gray"], ls=":")
    ax[2].set_yticks(range(len(ks)), [f"{s} {labs[k]}" for s, k, _ in ks], fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("AUC, peak within 60 d (95% block CI)")
    ax[2].set_title("Predicting the next drawdown onset")
    _save(fig, rec, path)


def panel_series(rec, path, market_rec):
    _style()
    m = rec["metrics"]
    s = m["series"]
    d = pd.to_datetime(s["date"])
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(d, np.array(s["SW1_panel"], float), color=P["blue"], lw=0.7, label="sliced W1, 48-industry panel (21 vs 252 d)")
    ax[0].plot(d, np.array(s["W1"], float), color=P["orange"], lw=0.7, alpha=0.8, label="W1, market excess return")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    ax[1].plot(d, s["d"], color=P["gray"])
    ax[1].set_ylabel("industries with complete window")
    for e in market_rec["metrics"]["episodes"]:
        for a in ax:
            a.axvspan(pd.Timestamp(e["peak"]), pd.Timestamp(e["trough"]), color=P["red"], alpha=0.18, lw=0)
    ax[0].set_title("Sliced Wasserstein distance of the industry panel vs the market-only W1")
    _save(fig, rec, path)


def timesfm_monitor(rec, path):
    _style()
    m = rec["metrics"]
    d = pd.to_datetime(m["origins"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for (name, v), c in zip(m["models"].items(), (P["gray"], P["blue"])):
        ax[0].plot(d, np.array(v["w1"], float), color=c, label=f"{name} (mean {v['mean_w1']:.2f})")
        ax[1].plot(d, np.array(v["pinball_roll"], float), color=c, label=f"{name} (mean {v['mean_pinball']:.3f})")
    ax[0].set_title(f"Rolling W1: predictive mixture vs realised outcomes (K={m['K']} origins)")
    ax[0].set_ylabel("W1 (percent return)")
    ax[1].set_title("Rolling mean pinball loss (same windows)")
    for a in ax:
        a.legend(fontsize=8)
        a.tick_params(axis="x", rotation=30)
    _save(fig, rec, path)
