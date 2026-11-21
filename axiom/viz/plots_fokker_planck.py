"""Figures for the Fokker-Planck module, built ONLY from recorded benchmark JSON (fp_* records)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402


def shock_surface(rec, path):
    """3-D surface of p(x,t) for the (synthetic) shock scenario."""
    _style()
    s, c = rec["metrics"]["snapshots"], rec["config"]
    x, t, p = np.array(s["x"]), np.array(s["t"]), np.array(s["p"])
    X, T = np.meshgrid(x, t)
    fig = plt.figure(figsize=(9.2, 6.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, T, p, cmap="viridis", rstride=1, cstride=2, linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel("state x")
    ax.set_ylabel("time t")
    ax.set_zlabel("density p(x,t)")
    ax.set_title("Synthetic shock scenario: density surface (model analogy, not real rates)", fontsize=10)
    ax.view_init(elev=32, azim=-62)
    ax.grid(False)
    ax.text2D(0.02, 0.92, f"shock at t = {c['t_shock']:g}: tilt h = {c['tilt']:g}, sigma {c['s_pre']:g} -> {c['s_post']:g}",
              transform=ax.transAxes, fontsize=8, color=PALETTE["gray"])
    _save(fig, rec, path)


def shock_heatmap(rec, path):
    """2-D heatmap alternative plus mean, well masses and variance versus time."""
    _style()
    m, c = rec["metrics"], rec["config"]
    s = m["snapshots"]
    x, t, p = np.array(s["x"]), np.array(s["t"]), np.array(s["p"])
    ser = m["series"]["chang_cooper"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    im = ax.pcolormesh(x, t, p, cmap="viridis", shading="auto")
    ax.axhline(c["t_shock"], color=PALETTE["orange"], lw=1.2, ls="--", label="shock time")
    ax.set_xlabel("state x")
    ax.set_ylabel("time t")
    ax.set_title("Density p(x,t)")
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, pad=0.01, label="density")
    ax = axes[1]
    tt = np.array(ser["t"])
    ax.plot(tt, ser["mass_left"], color=PALETTE["blue"], lw=1.8, label="mass in left well (x<0)")
    ax.plot(tt, ser["mass_right"], color=PALETTE["orange"], lw=1.8, label="mass in right well (x>=0)")
    ax.plot(tt, ser["var"], color=PALETTE["green"], lw=1.4, ls="--", label="variance")
    ax.plot(tt, ser["mean"], color=PALETTE["purple"], lw=1.4, ls=":", label="mean")
    ax.axvline(c["t_shock"], color=PALETTE["gray"], lw=1.0, ls="--")
    ax.set_xlabel("time t")
    ax.set_title("Moments and well occupation")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def convergence(rec, path):
    _style()
    m = rec["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    col = {"central": PALETTE["orange"], "chang_cooper": PALETTE["blue"]}
    lab = {"central": "central", "chang_cooper": "Chang-Cooper"}
    for xk, yk, sk, ax, xl in (
        ("h", "l1_error_h", "slope_h", axes[0], "cell width h"),
        ("dt", "l1_error_dt", "slope_dt", axes[1], "time step dt"),
    ):
        for sch in ("central", "chang_cooper"):
            ax.loglog(m[sch][xk], m[sch][yk], "o-", color=col[sch], lw=1.6, ms=5,
                      label=f"{lab[sch]} (fitted slope {m[sch][sk]:.2f})")
        x = np.array(m["chang_cooper"][xk])
        y0 = m["chang_cooper"][yk][-1]
        ax.loglog(x, y0 * (x / x[-1]) ** 2, color=PALETTE["ink"], lw=0.8, ls=":", label="slope 2 reference")
        ax.set_xlabel(xl)
        ax.set_ylabel("L1 error")
        ax.legend(fontsize=8)
    axes[0].set_title("Space: error vs exact OU density")
    axes[1].set_title("Time (CN): error vs fine-dt reference")
    _save(fig, rec, path)


def stationary(rec, path):
    """Double-well stationary density vs exp(-2U/s^2)/Z, and the coarse-grid negativity of the central scheme."""
    _style()
    m = rec["metrics"]
    ev, co = m["evolved"], m["coarse_profile"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(ev["x"], ev["p_exact"], color=PALETTE["ink"], lw=2.2, label=r"exact $\propto \exp(-2U/s^2)$")
    ax.plot(ev["x"], ev["p_fp"], color=PALETTE["blue"], lw=1.2, ls="--", label=f"FP at t = {ev['T']:g} (Chang-Cooper)")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title(f"Double well, s = {ev['s']:g}: stationary density")
    ax.legend(fontsize=8)
    ax = axes[1]
    x = np.array(co["x"])
    ax.plot(x, co["exact"], color=PALETTE["ink"], lw=2.0, label="exact")
    ax.plot(x, co["chang_cooper"], color=PALETTE["blue"], lw=1.3, marker="o", ms=3, label="Chang-Cooper equilibrium")
    ax.plot(x, co["central"], color=PALETTE["orange"], lw=1.3, marker="s", ms=3, label="central equilibrium")
    ax.axhline(0, color=PALETTE["gray"], lw=0.8)
    lim = float(np.max(co["exact"]))
    ax.set_ylim(-0.12 * lim, 1.25 * lim)
    ax.set_xlabel("x")
    ax.set_title(f"Coarse grid (n = {co['n']}, s = {co['s']:g}): discrete zero-flux solution")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def mc_overlay(rec, path):
    _style()
    m, c = rec["metrics"], rec["config"]
    x = np.array(m["bin_centers"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    w = m["bin_width"]
    ax.bar(x, m["mc_density"], width=w * 0.95, color=PALETTE["teal"], alpha=0.45, label=f"Euler-Maruyama histogram ({m['N_paths']:,} paths)")
    ax.errorbar(x, m["mc_density"], yerr=2 * np.array(m["mc_density_se"]), fmt="none", ecolor=PALETTE["teal"], lw=0.8, label="±2 sampling s.e.")
    ax.plot(x, m["fp_density"], color=PALETTE["red"], lw=2.0, label="Fokker-Planck (Chang-Cooper)")
    ax.set_xlabel("state x")
    ax.set_ylabel("density")
    ax.set_title(f"Shock scenario at t = {c['T_mc']:g}: FP vs Monte Carlo")
    ax.legend(fontsize=8)
    ax = axes[1]
    z = (np.array(m["mc_density"]) - np.array(m["fp_density"])) / np.maximum(np.array(m["mc_density_se"]), 1e-12)
    ax.bar(x, z, width=w * 0.95, color=PALETTE["gray"])
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel("state x")
    ax.set_ylabel("(MC - FP) / s.e.  (Poisson, per bin)")
    ax.set_title(f"chi2/dof = {m['chi2_over_dof']:.2f}, p = {m['chi2_pvalue']:.2f}")
    _save(fig, rec, path)


def positivity(rec, path):
    _style()
    rows = rec["metrics"]["rows"]
    pe = np.array([r["max_cell_peclet"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for key, col, mk, lab in (
        ("central_theta0.5", PALETTE["orange"], "o", "central, Crank-Nicolson"),
        ("central_theta1.0", PALETTE["red"], "s", "central, backward Euler"),
        ("chang_cooper_theta0.5", PALETTE["blue"], "^", "Chang-Cooper, Crank-Nicolson"),
        ("chang_cooper_theta1.0", PALETTE["green"], "v", "Chang-Cooper, backward Euler"),
    ):
        mn = np.array([r[key]["min_density"] for r in rows])
        ax.plot(pe, np.maximum(-mn, 1e-30), marker=mk, color=col, lw=1.4, label=lab)
    ax.axvline(2.0, color=PALETTE["gray"], ls=":", lw=1)
    ax.text(2.05, 1e-20, "Pe = 2", color=PALETTE["gray"], fontsize=8)
    ax.text(0.03, 0.06, "Chang-Cooper (both time steppers): no negative density, so nothing is drawn",
            transform=ax.transAxes, fontsize=8, color=PALETTE["blue"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-24, 1e0)
    ax.set_xlabel("max cell Peclet number |mu| h / D")
    ax.set_ylabel("most negative density (magnitude; 1e-30 = none)")
    ax.set_title("Negativity of the density")
    ax.legend(fontsize=8)
    _save(fig, rec, path)
