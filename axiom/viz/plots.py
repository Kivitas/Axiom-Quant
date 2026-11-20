"""Figures built ONLY from recorded benchmark JSON (integrity rules R1, R4, R7).

Every figure carries a footer stating the data provenance, the run id and the code version.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.rmt import core as R  # noqa: E402

PALETTE = {
    "ink": "#1b1f24",
    "grid": "#d0d7de",
    "blue": "#0969da",
    "orange": "#d1580c",
    "green": "#1a7f37",
    "purple": "#8250df",
    "red": "#cf222e",
    "gray": "#6e7781",
    "teal": "#0a7d8c",
}


def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "axes.edgecolor": PALETTE["gray"],
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def _footer(fig, rec: dict):
    p = rec["provenance"]
    tag = "SYNTHETIC / simulated data, not market data" if p["synthetic"] else f"real data: {p['source']}"
    fig.text(
        0.01,
        0.005,
        f"{tag}  |  run {rec['run_id']}  |  code {rec['code_version'][:12]}  |  seed {p.get('seed')}",
        fontsize=7,
        color=PALETTE["gray"],
        ha="left",
        va="bottom",
    )


def _save(fig, rec, path):
    _footer(fig, rec)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def mc_convergence(rec, path):
    _style()
    m = rec["metrics"]
    N = np.array(m["N"])
    style = {
        "pseudo_random": ("Pseudo-random MC", PALETTE["gray"], "o", "-"),
        "antithetic": ("Antithetic", PALETTE["purple"], "s", "-"),
        "control_variate": ("Control variate (geometric Asian)", PALETTE["orange"], "^", "-"),
        "sobol_incremental": ("Sobol (Owen-style scrambled), step-wise paths", PALETTE["teal"], "v", "--"),
        "sobol_bridge": ("Sobol + Brownian bridge", PALETTE["blue"], "D", "-"),
        "sobol_bridge_cv": ("Sobol + bridge + control variate", PALETTE["green"], "*", "-"),
    }
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    for k, (lab, c, mk, ls) in style.items():
        ax.loglog(
            N, m["rmse"][k], color=c, marker=mk, ls=ls, lw=1.6, ms=5, label=f"{lab}  (slope {m['loglog_slope'][k]:.2f})"
        )
    ref0 = m["rmse"]["pseudo_random"][0]
    ax.loglog(N, ref0 * (N / N[0]) ** -0.5, color=PALETTE["ink"], lw=0.8, ls=":", label="N$^{-1/2}$ reference")
    ax.loglog(
        N,
        m["rmse"]["sobol_bridge"][0] * (N / N[0]) ** -1.0,
        color=PALETTE["ink"],
        lw=0.8,
        ls="-.",
        label="N$^{-1}$ reference",
    )
    ax.set_xlabel("samples N (equal budget per method)")
    ax.set_ylabel("RMSE vs reference price")
    ax.set_title("Arithmetic Asian call: error decay")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    _save(fig, rec, path)


def malliavin_vs_fd(rec, path):
    _style()
    c = rec["metrics"]["digital_curves"]
    K = np.array(c["strike"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, nm, title in zip(axes, ("delta", "gamma"), ("Delta", "Gamma")):
        ax.plot(K, c[f"analytic_{nm}"], color=PALETTE["ink"], lw=1.4, label="closed form")
        for key, col, lab in (
            ("fd", PALETTE["red"], "finite difference (bump 0.5%)"),
            ("lr", PALETTE["blue"], "Malliavin / likelihood ratio"),
        ):
            mu, se = np.array(c[f"{key}_{nm}_mean"]), np.array(c[f"{key}_{nm}_se"])
            ax.plot(K, mu, color=col, lw=1.1, marker="o", ms=2.5, label=lab)
            ax.fill_between(K, mu - 2 * se, mu + 2 * se, color=col, alpha=0.18, lw=0)
        ax.set_xlabel("strike K")
        ax.set_title(f"Digital call {title} across strikes (band = ±2 s.e.)")
    axes[0].legend(fontsize=8)
    _save(fig, rec, path)


def greeks_bias_variance(rec, path):
    _style()
    r = rec["metrics"]["fd_bump_rmse_atm"]
    h = np.array(r["h_rel"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for i, (ax, nm) in enumerate(zip(axes, ("delta", "gamma", "vega"))):
        ax.loglog(h, r["fd"][nm], color=PALETTE["red"], marker="o", label="finite difference")
        ax.axhline(r["lr"][i], color=PALETTE["blue"], lw=1.6, label="Malliavin / LR")
        ax.set_xlabel("relative bump size")
        ax.set_title(f"{nm.capitalize()}: RMSE at the money")
    axes[0].set_ylabel("RMSE vs closed form")
    axes[0].legend(fontsize=8)
    _save(fig, rec, path)


def barrier_variance(rec, path):
    _style()
    b = rec["metrics"]["barrier_variance_vs_dates"]
    n = np.array(b["n_dates"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, nm in zip(axes, ("delta", "gamma")):
        ax.loglog(n, b[f"lr_std_{nm}"], color=PALETTE["blue"], marker="o", label="Malliavin / LR (first-step weight)")
        ax.loglog(n, b[f"fd_std_{nm}"], color=PALETTE["red"], marker="s", label="finite difference (CRN)")
        ax.set_xlabel("monitoring dates n")
        ax.set_ylabel("per-sample std")
        ax.set_title(f"Up-and-out call {nm}")
    axes[0].legend(fontsize=8)
    _save(fig, rec, path)


def pde_convergence(rec, path):
    _style()
    m = rec["metrics"]
    nx = np.array(m["grid_nx"], dtype=float)
    err = np.array(m["abs_error"])
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(
        1 / nx, err, color=PALETTE["blue"], marker="o", label=f"Crank-Nicolson (slope {m['loglog_slope_vs_h']:.2f})"
    )
    ax.loglog(1 / nx, err[0] * (nx[0] / nx) ** 2, color=PALETTE["ink"], ls=":", lw=0.9, label="h$^2$ reference")
    ax.set_xlabel("grid spacing h (dt ∝ h)")
    ax.set_ylabel("|PDE - Black-Scholes|")
    ax.set_title("PDE convergence at the money")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def rmt_spectrum(rec, path):
    _style()
    m, cfg = rec["metrics"], rec["config"]
    q = cfg["q"]
    lo, hi = m["mp_lambda_minus"], m["mp_lambda_plus"]
    xs = np.linspace(lo, hi, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    ax.hist(
        m["eig_noise"],
        bins=45,
        density=True,
        color=PALETTE["blue"],
        alpha=0.35,
        label="sample eigenvalues (pure noise)",
    )
    ax.plot(xs, R.mp_pdf(xs, q), color=PALETTE["ink"], lw=1.6, label=f"Marchenko-Pastur (q={q:.2f})")
    ax.set_xlabel("eigenvalue")
    ax.set_title("Noise spectrum vs Marchenko-Pastur")
    ax.legend(fontsize=8)
    ax = axes[1]
    bulk = [x for x in m["eig_planted"] if x <= hi * 1.1]
    ax.hist(bulk, bins=45, density=True, color=PALETTE["blue"], alpha=0.35, label="bulk")
    ax.plot(xs, R.mp_pdf(xs, q), color=PALETTE["ink"], lw=1.2)
    outliers = [x for x in m["eig_planted"] if x > hi * 1.1]
    xmax = hi * 1.5
    ax.set_xlim(0, xmax)
    ytop = ax.get_ylim()[1]
    for x in outliers:
        # the outlier is far beyond the plotted range: mark it with an arrow at the edge and state its true value
        ax.annotate(
            f"market mode λ₁ = {x:.1f}\n(off scale; axis truncated at {xmax:.1f})",
            xy=(xmax, ytop * 0.6),
            xytext=(xmax * 0.5, ytop * 0.6),
            color=PALETTE["red"],
            fontsize=8,
            va="center",
            arrowprops=dict(arrowstyle="->", color=PALETTE["red"]),
        )
    ax.set_xlabel("eigenvalue")
    ax.set_title("One planted factor separates from the bulk")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def rough_paths(rec, path):
    _style()
    t = np.array(rec["metrics"]["grid"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    rows = {str(r["H_true"]): r["H_estimated"] for r in rec["metrics"]["hurst_recovery"]}
    for ax, (H, paths) in zip(axes, rec["metrics"]["sample_paths"].items()):
        for p_, c in zip(paths, (PALETTE["blue"], PALETTE["orange"], PALETTE["green"])):
            ax.plot(t, p_, color=c, lw=0.9)
        ax.set_title(f"H = {H}  (recovered {rows[H]:.3f})")
        ax.set_xlabel("t")
    axes[0].set_ylabel("Volterra process W$^H_t$")
    _save(fig, rec, path)
