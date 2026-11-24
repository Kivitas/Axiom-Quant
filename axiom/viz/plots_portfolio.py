"""Figures for the portfolio module, built only from recorded runs (p5pf_*)."""

from __future__ import annotations

import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster import hierarchy  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

SHORT = {"ew": "1/N", "minvar_lo_lw": "MinVar LO (LW)", "maxsharpe_lo_lw": "MaxSharpe LO (LW)", "rp_lw": "Risk parity (LW)",
         "hrp_lw": "HRP (LW)", "herc_lw": "HERC (LW)", "cvar_lo": "CVaR-min", "mv_lo_lw": "MV LO (LW)", "bl_lw": "Black-Litterman",
         "kelly_half_lw": "Half Kelly"}
COL = ["blue", "orange", "green", "purple", "red", "teal", "gray"]


def efficient_frontier(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    f = np.array(m["frontier_long_only"])
    fl = np.array(m["frontier_long_short"])
    ax.plot(fl[:, 1] * 100, fl[:, 0] * 100, color=PALETTE["gray"], ls="--", lw=1.2, label="long/short frontier (LW cov, sample mean)")
    ax.plot(f[:, 1] * 100, f[:, 0] * 100, color=PALETTE["blue"], lw=2, label="long-only frontier")
    sds = [v[1] * 100 for v in m["points"].values()]
    ers = [v[0] * 100 for v in m["points"].values()]
    for i, (n, (er, sd)) in enumerate(m["points"].items()):
        ax.scatter(sd * 100, er * 100, s=60, color=PALETTE[COL[i % len(COL)]], zorder=3, marker="os^vD<>p*h"[i % 10], label=SHORT.get(n, n))
    ax.set_xlim(min(sds) * 0.8, max(sds) * 1.6)
    ax.set_ylim(min(0, min(ers)) - 2, max(ers) * 1.6)
    ax.text(0.02, 0.97, "long/short frontier continues off-scale (axes clipped to the long-only region)", transform=ax.transAxes, fontsize=7, va="top")
    ax.set_xlabel("annualised volatility, %")
    ax.set_ylabel("annualised mean excess return, %")
    ax.set_title(f"In-sample frontier and optimiser portfolios, last {m['n']} days to {m['window'][1]} (illustration, NOT out-of-sample)")
    ax.title.set_fontsize(9)
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    _save(fig, rec, path)


def risk_contributions(rec, path):
    _style()
    m = rec["metrics"]
    names = list(m["risk_contrib"])
    n = len(m["assets"])
    fig, axs = plt.subplots(1, len(names), figsize=(12, 4.2), sharey=True)
    for ax, k in zip(axs, names):
        ax.barh(range(n), m["risk_contrib"][k], color=PALETTE["blue"])
        ax.axvline(1 / n, color=PALETTE["red"], lw=1)
        ax.set_title(SHORT.get(k, k), fontsize=9)
        ax.set_xlabel("risk contribution")
    axs[0].set_yticks(range(n))
    axs[0].set_yticklabels(m["assets"], fontsize=6)
    fig.suptitle("Fractional risk contributions (LW covariance, last 500 days); red line = 1/N", fontsize=10)
    _save(fig, rec, path)


def hrp_tree(rec, path):
    _style()
    m = rec["metrics"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.5))
    Z = np.array(m["hrp_link"])
    hierarchy.dendrogram(Z, labels=m["assets"], ax=axs[0], color_threshold=0, above_threshold_color=PALETTE["blue"], leaf_rotation=90, leaf_font_size=7)
    axs[0].set_title("HRP: single-linkage dendrogram (correlation distance, last 500 days)")
    axs[0].grid(False)
    order = m["hrp_order"]
    w = np.array(m["weights"]["hrp_lw"])[order]
    axs[1].bar(range(len(w)), w, color=PALETTE["orange"])
    axs[1].axhline(1 / len(w), color=PALETTE["red"], lw=1, label="1/N")
    axs[1].set_xticks(range(len(w)))
    axs[1].set_xticklabels([m["assets"][i] for i in order], rotation=90, fontsize=7)
    axs[1].set_ylabel("HRP weight")
    axs[1].set_title("HRP weights in quasi-diagonal order")
    axs[1].legend()
    _save(fig, rec, path)


def bl_prior_posterior(rec, path):
    _style()
    m = rec["metrics"]
    b = m["bl"]
    n = len(m["assets"])
    x = np.arange(n)
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axs[0].bar(x - 0.27, np.array(b["pi_ann"]) * 100, 0.27, label="prior (equilibrium)", color=PALETTE["gray"])
    axs[0].bar(x, np.array(b["mu_post_ann"]) * 100, 0.27, label="BL posterior", color=PALETTE["blue"])
    axs[0].bar(x + 0.27, np.array(b["mu_sample_ann"]) * 100, 0.27, label="sample mean", color=PALETTE["orange"], alpha=0.7)
    axs[0].set_ylabel("annualised excess return, %")
    axs[0].legend(fontsize=8)
    P = np.array(b["P"])
    axs[0].set_title(f"Black-Litterman: one momentum view (long {int((P > 0).sum())}, short {int((P < 0).sum())} assets, +{b['q_ann'] * 100:.0f}%/yr)")
    axs[1].bar(x - 0.2, b["w_prior"], 0.4, label="prior weights (1/N)", color=PALETTE["gray"])
    axs[1].bar(x + 0.2, b["w_post"], 0.4, label="posterior long-only MV weights", color=PALETTE["blue"])
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(m["assets"], rotation=90, fontsize=7)
    axs[1].legend(fontsize=8)
    axs[1].set_ylabel("weight")
    _save(fig, rec, path)


def _label(n):
    return n


def cumulative(rec, path):
    _style()
    c = rec["metrics"]["curves"]
    d = pd.to_datetime(c["dates"])
    fig, ax = plt.subplots(figsize=(10, 6))
    for n, y in c["log10_wealth"].items():
        if n == "ew":
            ax.plot(d, y, color="black", lw=2.2, label="1/N", zorder=5)
        else:
            ax.plot(d, y, lw=0.8, alpha=0.75, color=PALETTE[COL[zlib.crc32(n.encode()) % len(COL)]])
    ax.set_ylabel("log10 wealth (start = 1), net of 5 bps")
    ax.set_title(f"Cumulative net returns, all {len(c['log10_wealth']) - 1} candidates + 1/N (thick black), {rec['config']['universe']}")
    ax.legend(loc="upper left")
    _save(fig, rec, path)


def sharpe_ci(rec, path):
    _style()
    m = rec["metrics"]
    S = m["strategies"]
    names = sorted(S, key=lambda n: S[n]["stats"]["sharpe"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(names))
    sh = np.array([S[n]["stats"]["sharpe"] for n in names])
    lo = np.array([S[n]["sharpe_boot_ci"][0] for n in names])
    hi = np.array([S[n]["sharpe_boot_ci"][1] for n in names])
    axs[0].errorbar(sh, y, xerr=[sh - lo, hi - sh], fmt="o", color=PALETTE["blue"], capsize=2)
    axs[0].axvline(S["ew"]["stats"]["sharpe"], color="black", lw=1, ls="--", label="1/N")
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([_label(n) for n in names], fontsize=7)
    axs[0].set_xlabel("annualised net Sharpe (5 bps), 95% stationary-bootstrap CI")
    axs[0].legend()
    axs[0].set_title("Sharpe ratios with bootstrap CIs")
    cand = [n for n in names if n != "ew"]
    dsr = np.array([S[n]["dsr_active"]["n"]["dsr"] for n in cand])
    axs[1].barh(range(len(cand)), dsr, color=PALETTE["orange"])
    axs[1].axvline(0.95, color=PALETTE["red"], lw=1, label="0.95")
    axs[1].set_yticks(range(len(cand)))
    axs[1].set_yticklabels([])
    axs[1].set_xlim(0, 1)
    axs[1].set_xlabel("Deflated Sharpe Ratio of the active return over 1/N")
    axs[1].set_title(f"active-return DSR (N={m['n_trials']['candidates']}); PBO={m['pbo_all']['pbo']:.2f}", fontsize=9)
    axs[1].legend(loc="lower right")
    _save(fig, rec, path)


def cost_turnover(rec, path):
    _style()
    m = rec["metrics"]
    S = m["strategies"]
    names = [n for n in m["order"]]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for n in names:
        sh = [S[n]["cost_sensitivity"][k]["sharpe"] for k in ("0", "5", "20")]
        axs[0].plot([0, 5, 20], sh, marker="o", ms=3, lw=0.9, color="black" if n == "ew" else PALETTE[COL[zlib.crc32(n.encode()) % len(COL)]], alpha=1 if n == "ew" else 0.6)
    axs[0].set_xlabel("proportional cost, bps")
    axs[0].set_ylabel("net Sharpe")
    axs[0].set_title("Net Sharpe vs cost (1/N in black)")
    tt = np.array([S[n]["turnover_annual"] for n in names])
    loss = np.array([S[n]["cost_sensitivity"]["0"]["sharpe"] - S[n]["cost_sensitivity"]["20"]["sharpe"] for n in names])
    axs[1].scatter(tt, loss, color=PALETTE["blue"])
    for n, a, b in zip(names, tt, loss):
        if a > np.percentile(tt, 70) or n == "ew":
            axs[1].annotate(_label(n), (a, b), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs[1].set_xlabel("annual turnover (sum |dw|)")
    axs[1].set_ylabel("Sharpe lost from 0 to 20 bps")
    axs[1].set_title("Turnover drives the cost sensitivity")
    _save(fig, rec, path)


def drawdowns(rec, path):
    _style()
    c = rec["metrics"]["curves"]
    d = pd.to_datetime(c["dates"])
    fig, ax = plt.subplots(figsize=(10, 5))
    for n, y in c["max_dd_in_month"].items():
        ax.plot(d, -np.array(y) * 100, lw=2 if n == "ew" else 0.7, alpha=1 if n == "ew" else 0.6,
                color="black" if n == "ew" else PALETTE[COL[zlib.crc32(n.encode()) % len(COL)]])
    ax.set_ylabel("drawdown, % (worst day of each month)")
    ax.set_title(f"Drawdowns of all strategies, net of 5 bps (1/N in black), {rec['config']['universe']}")
    _save(fig, rec, path)


def oracle_ratio(rec, path):
    _style()
    o = rec["metrics"]["oracle_ratio"]
    Ts = sorted(o["by_T"], key=int)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, k in enumerate(o["by_T"][Ts[0]]):
        ax.errorbar([int(t) for t in Ts], [o["by_T"][t][k]["mean"] for t in Ts], yerr=[2 * o["by_T"][t][k]["se"] for t in Ts], marker="o", ms=3, capsize=2,
                    label=k, color=PALETTE[COL[i % len(COL)]], ls="--" if k.endswith("ls") else "-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("estimation window T (N = 25)")
    ax.set_ylabel("realised / oracle variance")
    ax.set_title("Simulation with KNOWN covariance: cost of estimation error")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    _save(fig, rec, path)
