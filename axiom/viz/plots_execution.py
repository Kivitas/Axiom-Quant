"""Figures for the execution module, built ONLY from recorded benchmark JSON. All data are SIMULATED (synthetic)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

COLS = [PALETTE[k] for k in ("blue", "orange", "green", "purple", "red", "teal")]


def _clean_log(axs):
    from matplotlib.ticker import NullFormatter

    for a in np.atleast_1d(axs):
        a.xaxis.set_minor_formatter(NullFormatter())


def _fin(a):
    return np.array([np.nan if v is None else v for v in a], float)


def ac_trajectories_frontier(rec, path):
    _style()
    m, c = rec["metrics"], rec["config"]
    X = c["params"]["X"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    t = np.array(m["t"])
    ax[0].plot(t, np.array(m["twap"]) / X, "k--", lw=1, label="TWAP (lambda -> 0)")
    order = sorted(m["trajectories"], key=float)
    for i, lam in enumerate(order):
        ax[0].plot(t, np.array(m["trajectories"][lam]) / X, color=COLS[i % 6], label=f"lambda={float(lam):.0e}")
    ax[0].set(xlabel="time", ylabel="holdings x(t) / X", title="Optimal trajectories (exact discrete kappa)")
    ax[0].legend(fontsize=8)
    fr = m["frontier"]
    E, V = np.array(fr["E"]), np.array(fr["V"])
    ax[1].plot(np.sqrt(V), E, color=PALETTE["blue"], label="efficient frontier (closed form)")
    for r in m["rows"]:
        i = order.index(f"{r['lam']:g}")
        ax[1].plot(np.sqrt(r["V"]), r["E"], "o", color=COLS[i % 6], ms=5)
    ax[1].plot(np.sqrt(m["twap_point"][1]), m["twap_point"][0], "ks", label="TWAP")
    ax[1].plot(np.sqrt(m["immediate_point"][1]), m["immediate_point"][0], "k^", label="immediate liquidation")
    ax[1].set(xlabel="std of shortfall", ylabel="expected shortfall", title="Efficient frontier (dots match left colours)")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def ac_mc_distributions(rec, path):
    _style()
    h = rec["metrics"]["hist"]
    fig, axs = plt.subplots(1, len(h), figsize=(3.2 * len(h), 3.4))
    for a, (lam, d) in zip(np.atleast_1d(axs), sorted(h.items(), key=lambda kv: float(kv[0]))):
        e = np.array(d["edges"])
        a.stairs(d["density"], e, color=PALETTE["blue"], fill=True, alpha=0.4, label="Monte Carlo")
        xx = np.linspace(e[0], e[-1], 300)
        a.plot(xx, norm.pdf(xx, d["mean_closed"], d["sd_closed"]), color=PALETTE["red"], label="closed form N(E, Var)")
        a.set(title=f"lambda={float(lam):.0e}", xlabel="shortfall")
        a.set_yticks([])
    np.atleast_1d(axs)[0].legend(fontsize=7)
    _save(fig, rec, path)


def ac_nonlinear(rec, path):
    _style()
    m = rec["metrics"]
    t = np.array(m["t"])
    lams = list(m["linear"].keys())
    fig, axs = plt.subplots(1, len(lams), figsize=(3.6 * len(lams), 3.6), sharey=True)
    X = rec["config"]["params"]["X"]
    for a, lam in zip(axs, sorted(lams, key=float)):
        a.plot(t, np.array(m["linear"][lam]) / X, color=PALETTE["blue"], label="linear (closed form)")
        a.plot(t, np.array(m["trajectories"][f"0.5_{lam}"]) / X, color=PALETTE["orange"], label="beta = 0.5 (numerical)")
        a.plot(t, np.array(m["trajectories"][f"1_{lam}"]) / X, "k:", label="beta = 1 (numerical)")
        a.set(title=f"lambda={float(lam):.0e}", xlabel="time")
    axs[0].set_ylabel("x(t) / X")
    axs[0].legend(fontsize=7)
    _save(fig, rec, path)


def ow_profiles(rec, path):
    _style()
    pr = rec["metrics"]["profiles"]
    fig, axs = plt.subplots(1, len(pr), figsize=(3.6 * len(pr), 3.4), sharey=False)
    for a, (rho, d) in zip(axs, sorted(pr.items(), key=lambda kv: float(kv[0]))):
        n = len(d["closed"])
        i = np.arange(n)
        a.bar(i - 0.2, d["closed"], 0.4, color=PALETTE["blue"], label="closed form")
        a.bar(i + 0.2, d["direct"], 0.4, color=PALETTE["orange"], label="direct optimisation (SLSQP)")
        a.set(title=f"rho = {float(rho):g} (N=20)", xlabel="trade index", ylabel="trade size / X")
    axs[0].legend(fontsize=7)
    _save(fig, rec, path)


def hjb_surfaces(rec, path):
    _style()
    m, c = rec["metrics"], rec["config"]["params"]
    t, q = np.array(m["t"]), np.array(m["q"])
    R, S = np.array(m["reservation_offset"], float), np.array(m["spread"], float)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.1))
    for a, Z, ttl in ((ax[0], R, "quote mid minus price, r(t,q) - s"), (ax[1], S, "optimal spread (blank at inventory limits)")):
        im = a.pcolormesh(q, t, np.ma.masked_invalid(Z), shading="auto", cmap="viridis")
        a.set(xlabel="inventory q", ylabel="t", title=ttl)
        fig.colorbar(im, ax=a)
    sl = np.abs(q) <= 8
    ax[2].plot(q[sl], R[0][sl], color=PALETTE["blue"], label="HJB, t=0")
    ax[2].plot(q[sl], R[0][sl] * 0 - q[sl] * c["gamma"] * c["sigma"] ** 2 * c["T"], "--", color=PALETTE["red"], label="AS approx, t=0")
    ax[2].plot(q[sl], R[len(t) // 2][sl], color=PALETTE["green"], label="HJB, t=T/2")
    ax[2].plot(q[sl], -q[sl] * c["gamma"] * c["sigma"] ** 2 * c["T"] / 2, "--", color=PALETTE["orange"], label="AS approx, t=T/2")
    ax[2].set(xlabel="inventory q", ylabel="r - s", title="Reservation offset: HJB vs AS approx.")
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def hjb_pnl(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    h = m["pnl_hist"]
    e = np.array(h["edges"])
    ax[0].stairs(h["hjb"], e, color=PALETTE["blue"], fill=True, alpha=0.45, label=f"HJB (std {m['hjb']['std_pnl']:.2f})")
    ax[0].stairs(h["naive"], e, color=PALETTE["orange"], fill=True, alpha=0.35, label=f"naive symmetric (std {m['naive']['std_pnl']:.2f})")
    ax[0].set(xlabel="final wealth X_T + q_T S_T", title="PnL distribution (same fill model, same mean half-spread)")
    ax[0].legend(fontsize=8)
    qh = m["qT_hist"]
    ax[1].plot(qh["q"], qh["hjb"], "o-", ms=3, color=PALETTE["blue"], label="HJB")
    ax[1].plot(qh["naive_q"], qh["naive"], "s-", ms=3, color=PALETTE["orange"], label="naive")
    ax[1].set(xlabel="terminal inventory q_T", ylabel="frequency", title="Terminal inventory")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def hjb_convergence(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for sch, col in (("rk4", PALETTE["blue"]), ("euler", PALETTE["orange"])):
        d = [x for x in m["convergence"][sch] if x["err_max"] is not None]
        ax[0].loglog([x["nt"] for x in d], [x["err_max"] for x in d], "o-", color=col, label=sch)
    n = np.array([20, 800.0])
    ax[0].loglog(n, 0.0009 * (20 / n) ** 4, ":", color=PALETTE["gray"], label="slope -4")
    ax[0].loglog(n, 0.07 * (25 / n), "--", color=PALETTE["gray"], label="slope -1")
    ax[0].set(xlabel="time steps", ylabel="max |theta - theta_ref|", title="Time-grid convergence (RK4 unstable at nt<=10: omitted)")
    ax[0].legend(fontsize=8)
    _clean_log(ax[0])
    tr = m["Q_truncation"]
    ref = tr[-1]["theta00"]
    ax[1].semilogy([x["Q"] for x in tr[:-1]], [abs(x["theta00"] - ref) for x in tr[:-1]], "o-", color=PALETTE["green"])
    ax[1].set(xlabel="inventory limit Q", ylabel="|theta(0,0) - theta_Q=25(0,0)|", title="Inventory-grid truncation")
    _save(fig, rec, path)


def mfg_equilibrium(rec, path):
    _style()
    m = rec["metrics"]
    t = np.array(m["t"])
    tf = np.array(m["t_fine"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(tf, m["noFeedback_path"], "k--", label="single trader (b=0, Almgren-Chriss form)")
    for i, (b, d) in enumerate(m["paths"].items()):
        if float(b) == 0:
            continue
        ax[0].plot(t, d["qbar_closed"], color=COLS[i % 6], label=f"b={float(b):g} closed form")
        ax[0].plot(t[::12], np.array(d["qbar_fd"])[::12], "o", color=COLS[i % 6], ms=3)
    ax[0].set(xlabel="time", ylabel="mean inventory", title="Equilibrium mean inventory (dots: finite-difference fixed point)")
    ax[0].legend(fontsize=7)
    cr = m["crowding"]
    ax[1].plot(cr["b"], np.abs(cr["rate0"]), color=PALETTE["blue"], label="|initial mean rate|")
    ax[1].axhline(abs(cr["rate0"][0]), color="k", ls="--", lw=1, label="single trader (b=0)")
    ax[1].set(xlabel="impact coupling b", ylabel="|nubar(0)|", title="Crowding: front-loading grows with coupling")
    ax[1].legend(fontsize=8)
    ax2 = ax[2]
    ax2.plot(cr["b"], cr["gain"], color=PALETTE["green"])
    ax2.set(xlabel="impact coupling b", ylabel="J(equilibrium) - J(no-feedback path)",
            title="Gain from accounting for the crowd")
    _save(fig, rec, path)


def mfg_convergence(rec_conv, rec_eq, path):
    _style()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    for r in rec_eq["metrics"]["rows"]:
        h = np.array(r["history"], float)
        ax[0].semilogy(np.arange(1, len(h) + 1), h, "o-", ms=3, label=f"b={r['b']:g}")
    ax[0].set(xlabel="fixed-point iteration", ylabel="sup |T(nubar) - nubar|", title="Fixed point (omega = 0.7)")
    ax[0].legend(fontsize=7)
    for (b, om), col in zip([(12.0, 1.0), (12.0, 0.7), (12.0, 0.4), (24.0, 0.4)], COLS):
        d = [x for x in rec_conv["metrics"]["damping"] if x["b"] == b and x["omega"] == om][0]
        h = np.array(d["history"], float)
        ax[1].semilogy(np.arange(1, len(h) + 1), np.where(np.isfinite(h), h, np.nan), "-", color=col, label=f"b={b:g}, omega={om}")
    ax[1].set(xlabel="iteration (capped at 60)", title="Damping matters at strong coupling")
    ax[1].legend(fontsize=7)
    g = rec_conv["metrics"]["grid_rows"]
    nq = np.array([x["nq"] for x in g], float)
    ax[2].loglog(nq, [x["qbar_err"] for x in g], "o-", color=PALETTE["blue"], label="mean inventory")
    ax[2].loglog(nq, [x["nubar_err"] for x in g], "s-", color=PALETTE["orange"], label="mean rate")
    ax[2].loglog(nq, g[0]["qbar_err"] * (nq[0] / nq), ":", color=PALETTE["gray"], label="slope -1")
    ax[2].set(xlabel="q-grid cells (nt = 2 nq)", ylabel="max error vs closed form", title="Grid convergence (b = 2)")
    ax[2].legend(fontsize=8)
    _clean_log(ax[2])
    _save(fig, rec_conv, path)


def ac_convergence(rec_val, rec_dp, path):
    _style()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    c = rec_val["metrics"]["N_convergence"]
    N = np.array([x["N"] for x in c], float)
    ax[0].loglog(N, [x["E_rel"] for x in c], "o-", color=PALETTE["blue"], label="expected cost")
    ax[0].loglog(N, [x["V_rel"] for x in c], "s-", color=PALETTE["orange"], label="variance")
    ax[0].loglog(N, c[0]["E_rel"] * N[0] / N, ":", color=PALETTE["gray"], label="slope -1")
    ax[0].set(xlabel="intervals N", ylabel="relative gap discrete vs continuous closed form", title="Discrete -> continuous")
    ax[0].legend(fontsize=8)
    d = rec_dp["metrics"]["rows"]
    ax[1].loglog([x["grid"] for x in d], [x["rel_err"] for x in d], "o-", color=PALETTE["green"], label="DP value")
    ax[1].loglog([x["grid"] for x in d], [x["path_maxdev_rel"] for x in d], "s-", color=PALETTE["purple"], label="DP path (max dev / X)")
    _clean_log(ax)
    ax[1].set(xlabel="holdings grid points", ylabel="relative error vs closed form", title="Tabular DP vs closed form")
    ax[1].legend(fontsize=8)
    _save(fig, rec_val, path)
