"""Figures for the Hawkes / stylized-facts module. Built ONLY from recorded benchmark JSON."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style


def hawkes_path(rec, path):
    """Sample intensity path with event marks, plus the stationary mean intensity."""
    _style()
    m = rec["metrics"]["path"]
    p = rec["config"]["params"]
    g, lam, ev = np.array(m["grid"]), np.array(m["intensity"]), np.array(m["events"])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(g, lam, color=PALETTE["blue"], lw=1.2, label=r"$\lambda(t)$")
    ax.axhline(m["stationary_intensity"], color=PALETTE["orange"], ls="--", lw=1.2, label=r"stationary mean $\mu/(1-n)$")
    ax.axhline(p["mu"], color=PALETTE["gray"], ls=":", lw=1.0, label=r"baseline $\mu$")
    ax.vlines(ev, 0, 0.25, color=PALETTE["ink"], lw=0.8, label="events")
    ax.set_xlabel("time")
    ax.set_ylabel("intensity")
    ax.set_xlim(0, rec["config"]["path_T"])
    ax.set_title(
        f"Simulated exponential Hawkes path (thinning): mu={p['mu']}, alpha={p['alpha']}, beta={p['beta']}, "
        f"n={rec['config']['branching_ratio']:.2f}"
    )
    ax.set_ylim(0, lam.max() * 1.2)
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    _save(fig, rec, path)


def compensator_qq(rec, path):
    """Q-Q plots of time-change residuals against Exp(1): correct model vs misspecified generators."""
    _style()
    cases = rec["metrics"]["gof"]
    titles = {
        "true_exp_hawkes": "data from the fitted family",
        "lomax_kernel": "power-law (Lomax) kernel",
        "periodic_poisson_P25": "periodic Poisson, period 25",
    }
    fig, axs = plt.subplots(1, len(cases), figsize=(4.0 * len(cases), 4.0))
    order = ["true_exp_hawkes", "lomax_kernel", "periodic_poisson_P25"]
    for ax, (k, c) in zip(np.atleast_1d(axs), [(k, cases[k]) for k in order if k in cases]):
        th, em = np.array(c["qq_theoretical"]), np.array(c["qq_empirical"])
        lim = max(th.max(), em.max()) * 1.03
        ax.plot([0, lim], [0, lim], color=PALETTE["gray"], lw=1)
        ax.plot(th, em, ".", ms=3, color=PALETTE["blue"] if k == "true_exp_hawkes" else PALETTE["red"])
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Exp(1) quantile")
        ax.set_ylabel(r"empirical quantile of $\tau_i$")
        ax.set_title(titles.get(k, k), fontsize=10)
        ax.text(
            0.04, 0.96, f"N={c['n_events']}\nKS p={c['ks_pvalue']:.2g}\nLjung-Box p={c['lb_pvalue']:.2g}",
            transform=ax.transAxes, va="top", fontsize=8,
        )
    fig.suptitle("Time-change goodness of fit (compensated inter-arrival times vs Exp(1))", fontsize=11, fontweight="bold")
    _save(fig, rec, path)


def estimator_vs_branching(rec, path):
    """Bias / SD / coverage of the MLE for n as the branching ratio -> 1 (stationary intensity 1), two window lengths."""
    _style()
    m = rec["metrics"]
    cfg = rec["config"]
    designs = [
        (m["near_critical"], f"T={cfg['near_critical_T']:g} ({cfg['near_critical_reps']} reps)", "-", "o"),
        (m["near_critical_short"], f"T={cfg['near_critical_short_T']:g} ({cfg['near_critical_short_reps']} reps)", "--", "s"),
    ]
    cols = [PALETTE["blue"], PALETTE["orange"]]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for (nc, lab, ls, mk), c in zip(designs, cols):
        ns = sorted(nc, key=float)
        x = np.array([float(k) for k in ns])
        axs[0].plot(x, [nc[k]["n"]["bias"] for k in ns], marker=mk, ls=ls, color=c, label=lab)
        axs[1].plot(x, [nc[k]["n"]["sd"] for k in ns], marker=mk, ls=ls, color=c, label=f"empirical SD, {lab}")
        axs[1].plot(x, [nc[k]["mean_se_n"] for k in ns], marker=mk, ls=":", color=c, alpha=0.6, label=f"mean Hessian SE, {lab}")
        cov = np.array([nc[k]["coverage_n"]["coverage"] for k in ns])
        lo = np.array([nc[k]["coverage_n"]["wilson_lo"] for k in ns])
        hi = np.array([nc[k]["coverage_n"]["wilson_hi"] for k in ns])
        off = 0.004 if ls == "--" else -0.004
        axs[2].errorbar(x + off, cov, yerr=[cov - lo, hi - cov], fmt=mk + ls, color=c, capsize=3, label=lab)
    axs[0].axhline(0, color=PALETTE["gray"], lw=0.8)
    axs[0].set_title("bias of $\\hat n$")
    axs[0].legend(fontsize=8)
    axs[1].set_title("spread of $\\hat n$ (SD vs reported SE)")
    axs[1].legend(fontsize=6.5)
    axs[2].axhline(0.95, color=PALETTE["gray"], ls="--", lw=1)
    axs[2].set_ylim(0.4, 1.02)
    axs[2].set_title("coverage of 95% Wald CI for n (Wilson bars)")
    axs[2].legend(fontsize=8, loc="lower left")
    for ax in axs:
        ax.set_xlabel("true branching ratio n")
    fig.suptitle("MLE near criticality (beta=1, mu=1-n: stationary intensity 1)", fontsize=11, fontweight="bold")
    _save(fig, rec, path)


def estimator_vs_T(rec, path):
    """RMSE of the estimates vs observation window T (log-log) with a T^-1/2 reference line."""
    _style()
    cons = rec["metrics"]["consistency"]
    Ts = sorted(int(k) for k in cons)
    truth = rec["metrics"]["truth"]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    cols = dict(mu=PALETTE["blue"], alpha=PALETTE["orange"], beta=PALETTE["green"], n=PALETTE["red"])
    for k in ("mu", "alpha", "beta", "n"):
        r = np.array([cons[str(T)][k]["rmse"] for T in Ts]) / truth[k]
        ax.loglog(Ts, r, "o-", color=cols[k], label=f"{k} (relative RMSE)")
    r0 = np.array([cons[str(T)]["n"]["rmse"] for T in Ts]) / truth["n"]
    ax.loglog(Ts, r0[0] * np.sqrt(Ts[0] / np.array(Ts)), ":", color=PALETTE["gray"], label=r"$T^{-1/2}$ reference")
    ax.set_xticks(Ts, [str(T) for T in Ts])
    ax.minorticks_off()
    ax.set_xlabel("observation window T")
    ax.set_ylabel("relative RMSE")
    ax.set_title("MLE consistency in T")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def stylized_heatmap(rec, path):
    """Model-by-fact pass-rate heat map (annotated) with mean ACF(|r|) curves."""
    _style()
    m = rec["metrics"]
    models = list(m["models"])
    facts = m["facts"]
    labels = {
        "heavy_tails": "heavy tails",
        "no_autocorr": "no linear\nautocorr.",
        "vol_clustering": "volatility\nclustering",
        "leverage": "leverage",
        "agg_gaussianity": "aggregational\nGaussianity",
    }
    M = np.array([[m["models"][k]["facts"][f]["rate"] for f in facts] for k in models])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(facts)), [labels[f] for f in facts], fontsize=8)
    ax.set_yticks(range(len(models)), models, fontsize=9)
    ax.grid(False)
    for i, k in enumerate(models):
        for j, f in enumerate(facts):
            c = m["models"][k]["facts"][f]
            ax.text(j, i, f"{c['rate']:.0%}\n[{c['wilson_lo']:.0%}, {c['wilson_hi']:.0%}]", ha="center", va="center", fontsize=7.5, color=PALETTE["ink"])
    ax.set_title(f"pass rate over {m['models'][models[0]]['facts'][facts[0]]['n']} seeds (95% Wilson)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    lags = np.array(m["lags"])
    col = [PALETTE["gray"], PALETTE["blue"], PALETTE["red"], PALETTE["green"]]
    n = rec["config"]["n_periods"]
    for c, k in zip(col, models):
        ax2.plot(lags, m["models"][k]["acf_abs_mean"], color=c, lw=1.4, label=k)
    ax2.axhline(2 / np.sqrt(n), color=PALETTE["ink"], ls=":", lw=1, label=r"$2/\sqrt{n}$ band")
    ax2.set_xlabel("lag")
    ax2.set_ylabel("mean sample ACF of |r|")
    ax2.set_title("autocorrelation of absolute returns")
    ax2.legend(fontsize=7)
    fig.suptitle("Stylized-facts checklist on SIMULATED returns (model comparison, not market evidence)", fontsize=11, fontweight="bold")
    _save(fig, rec, path)
