"""Figures for the Schrodinger/spectral module, built ONLY from recorded benchmark JSON.

MODEL ANALOGY: spectra of Fokker-Planck/generator operators of synthetic diffusions; not market data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style

C = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"], PALETTE["red"], PALETTE["teal"]]


def _draw_levels(ax, x, V, lam, psi, ylim, nlev, scale, xlim=None, label_fmt="{:.3g}"):
    ax.plot(x, V, color=PALETTE["ink"], lw=1.8, zorder=3)
    for k in range(nlev):
        y = np.full_like(x, lam[k])
        ax.plot(x, y, color=C[k], lw=0.8, ls="--", alpha=0.8)
        ax.plot(x, lam[k] + scale * psi[k], color=C[k], lw=1.5)
        lv = 0.0 if abs(lam[k]) < 1e-8 else lam[k]  # lambda_0 = 0 up to solver rounding
        dy = 0.0 if k != 1 or lam[1] > 0.05 * (ylim[1] - ylim[0]) else 0.04 * (ylim[1] - ylim[0])
        ax.text(1.01, lam[k] + dy, f"$\\lambda_{k}$={label_fmt.format(lv)}", color=C[k], va="center", fontsize=8,
                transform=ax.get_yaxis_transform())
    ax.set_ylim(*ylim)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel("x")
    ax.set_ylabel("V(x) and eigenvalue level $\\lambda_n$")


def levels(ou, tz, wells, path):
    """Classic picture: potential, eigenvalue levels and eigenfunctions drawn at their levels (3 systems)."""
    _style()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    # OU
    so, cfg = ou["metrics"]["snapshot"], ou["config"]
    x, V = np.array(so["x"]), np.array(so["V"])
    lam, psi = np.array(so["eigenvalues"]), np.array(so["psi"])
    top = lam[4] + 0.6 * cfg["kappa"]
    scale = 0.35 * cfg["kappa"] / np.abs(psi[:5]).max()
    sd = so["stationary_sd"]
    _draw_levels(axs[0], x, V, lam, psi, (-0.4 * cfg["kappa"], top), 5, scale, xlim=(-4.2 * sd, 4.2 * sd))
    axs[0].set_title(f"OU / Vasicek: levels n$\\kappa$ ($\\kappa$={cfg['kappa']})", fontsize=10)
    # target zone (Neumann box): V = 0 inside, hard reflecting walls
    st, a = tz["metrics"]["snapshot"], tz["metrics"]["snapshot"]["a"]
    x, lam, psi = np.array(st["x"]), np.array(st["eigenvalues"]), np.array(st["psi"])
    gap = lam[1]
    top = lam[4] + 0.8 * gap
    ax = axs[1]
    _draw_levels(ax, x, np.zeros_like(x), lam, psi, (-0.5 * gap, top), 5, 0.4 * gap / np.abs(psi).max(), xlim=(-1.25 * a, 1.25 * a))
    ax.axvline(-a, color=PALETTE["ink"], lw=2.2)
    ax.axvline(a, color=PALETTE["ink"], lw=2.2)
    ax.set_title("Target zone: reflecting walls at $\\pm$a (Neumann box)", fontsize=10)
    # double well
    sw = wells["metrics"]["snapshot"]
    x, V = np.array(sw["x"]), np.array(sw["V"])
    lam, psi = np.array(sw["eigenvalues"]), np.array(sw["psi"])
    ax = axs[2]
    _draw_levels(ax, x, V, lam, psi, (V.min() - 1.0, lam[3] + 4.0), 4, 0.1 * (lam[3] + 4.0 - V.min()) / np.abs(psi).max(), xlim=(-1.8, 1.8))
    ax.set_title(f"Double well, $\\Delta U$={sw['delta_u']:g}: $\\lambda_1$ << $\\lambda_2$", fontsize=10)
    _save(fig, ou, path)


def convergence(ou, cir, tz, path):
    """Eigenvalue and eigenfunction error against grid spacing, with fitted slopes."""
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axs[0]
    co = ou["metrics"]["convergence"]
    for name, col, mk in (("fd", C[0], "o"), ("susy", C[1], "s")):
        ax.loglog(co[name]["h"], co[name]["eig_rel_err_max"], mk + "-", color=col,
                  label=f"OU, {'plain FD' if name == 'fd' else 'exp.-fitted'}: slope {co[name]['eig_slope']:.2f}")  # fmt: skip
    cm = cir["metrics"]
    ax.loglog(cm["h"], cm["eig_rel_err_max"], "^-", color=C[2], label=f"CIR (finite volume): slope {cm['eig_slope']:.2f}")
    tn = tz["metrics"]["convergence"]["neumann"]
    ax.loglog(tn["h"], tn["eig_rel_err_max"], "v-", color=C[3], label=f"target zone, Neumann: slope {tn['slope']:.2f}")
    h = np.array(co["fd"]["h"])
    ax.loglog(h, 0.2 * h**2 / h[-1] ** 2 * co["fd"]["eig_rel_err_max"][-1], ":", color=PALETTE["gray"], label="$h^2$ reference")
    ax.set_xlabel("grid spacing h")
    ax.set_ylabel("max relative error of $\\lambda_1..\\lambda_4$")
    ax.set_title("Eigenvalue error")
    ax.legend(fontsize=8)
    ax = axs[1]
    for name, col, mk in (("fd", C[0], "o"), ("susy", C[1], "s")):
        ax.loglog(co[name]["h"], co[name]["eigfun_l2_max"], mk + "-", color=col,
                  label=f"OU vs Hermite, {'plain FD' if name == 'fd' else 'exp.-fitted'}: slope {co[name]['eigfun_slope']:.2f}")  # fmt: skip
    ax.loglog(cm["h"], cm["eigfun_l2_max"], "^-", color=C[2], label=f"CIR vs Laguerre: slope {cm['eigfun_slope']:.2f}")
    ax.loglog(h, 0.2 * h**2 / h[-1] ** 2 * co["fd"]["eigfun_l2_max"][-1], ":", color=PALETTE["gray"], label="$h^2$ reference")
    ax.set_xlabel("grid spacing h")
    ax.set_ylabel("max over n=1..4 of $\\|\\psi_n-\\psi_n^{exact}\\|_{L^2}$")
    ax.set_title("Eigenfunction L$^2$ error (unit-normalised)")
    ax.legend(fontsize=8)
    _save(fig, ou, path)


def relaxation(ou, path):
    """Mean and variance from the eigen-expansion vs exact OU formulas; chi distance decays at the gap rate."""
    _style()
    r = ou["metrics"]["relaxation"]
    kappa = ou["config"]["kappa"]
    t = np.array(r["t"])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axs[0]
    ax.plot(t * kappa, r["mean_exact"], "-", color=PALETTE["gray"], lw=3, label="exact $m_0 e^{-\\kappa t}$")
    ax.plot(t * kappa, r["mean"], "o", color=C[0], ms=4, label="eigen-expansion")
    ax.axvline(np.log(2), color=C[1], ls="--", label=f"half-life ln2/$\\kappa$ (numeric {r['half_life_numeric'] * kappa:.5f})")
    ax.set_xlabel("$\\kappa t$")
    ax.set_ylabel("E[x]")
    ax.set_title(f"Mean: max err {r['max_abs_mean_err']:.1e}")
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.plot(t * kappa, r["var_exact"], "-", color=PALETTE["gray"], lw=3, label="exact")
    ax.plot(t * kappa, r["var"], "o", color=C[2], ms=4, label="eigen-expansion")
    ax.set_xlabel("$\\kappa t$")
    ax.set_ylabel("Var[x]")
    ax.set_title(f"Variance: max err {r['max_abs_var_err']:.1e}")
    ax.legend(fontsize=8)
    ax = axs[2]
    chi = np.array(r["chi"])
    ax.semilogy(t * kappa, chi, "o-", color=C[3], ms=3, label="$\\chi(t)=\\|p_t-p_\\infty\\|_{L^2(1/p_\\infty)}$")
    lo, hi = r["chi_fit_window_kappa_t"]
    ax.axvspan(lo, hi, color=PALETTE["grid"], alpha=0.5, label=f"fit window: rate {r['chi_decay_rate'] / kappa:.4f} $\\kappa$")
    i0 = int(np.argmin(np.abs(t * kappa - lo)))
    ax.semilogy(t * kappa, chi[i0] * np.exp(-kappa * (t - t[i0])), "--", color=C[1], label="$e^{-\\lambda_1 t}$, $\\lambda_1=\\kappa$")
    ax.set_ylim(chi[-1] / 10, chi.max() * 3)
    ax.set_xlabel("$\\kappa t$")
    ax.set_title("Distance to equilibrium decays at the gap rate")
    ax.legend(fontsize=8)
    _save(fig, ou, path)


def survival(tz, path):
    """Survival probability in a target zone with absorbing walls: eigen-expansion, exact series, Monte Carlo."""
    _style()
    m = tz["metrics"]
    t = np.array(m["t"])
    lam1 = m["lambda1_dirichlet"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axs[0]
    ax.semilogy(t, m["survival_exact"], "-", color=PALETTE["gray"], lw=4, alpha=0.6, label="exact series")
    ax.semilogy(t, m["survival_expansion"], "-", color=C[0], lw=1.5, label="numerical eigen-expansion")
    keys = sorted(m["mc"], key=lambda k: m["mc"][k]["dt"])
    fine_b = [k for k in keys if m["mc"][k]["bridge"]][0]
    fine_n = [k for k in keys if not m["mc"][k]["bridge"]][0]
    for k, col, mk, lab in ((fine_b, C[2], "o", "MC, bridge kill"), (fine_n, C[1], "s", "MC, naive monitoring")):
        r = m["mc"][k]
        ax.errorbar(t, r["survival"], yerr=2 * np.array(r["se"]), fmt=mk, color=col, ms=4, capsize=2,
                    label=f"{lab} (dt={r['dt']:g}), $\\pm$2 s.e.")  # fmt: skip
    ax.semilogy(t, 4 / np.pi * np.exp(-lam1 * t), "--", color=C[3], label="$(4/\\pi)e^{-\\lambda_1 t}$ asymptote")
    ax.set_xlabel("t")
    ax.set_ylabel("survival probability S(t)")
    ax.set_title(f"Absorbing walls: $\\lambda_1$ = (s$^2$/2)($\\pi$/2a)$^2$ = {lam1:.4f}")
    ax.legend(fontsize=8)
    ax = axs[1]
    for k, col in zip(keys, (C[2], C[0], C[3], C[1], C[4], C[5])):
        r = m["mc"][k]
        lab = f"{'bridge' if r['bridge'] else 'naive'} dt={r['dt']:g}"
        ax.errorbar(t, r["bias"], yerr=np.array(r["se"]), fmt="o-" if r["bridge"] else "s--", ms=3, lw=0.8,
                    color=col, label=lab, capsize=1.5)  # fmt: skip
    ax.axhline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel("t")
    ax.set_ylabel("MC survival minus exact")
    ax.set_title("Discretisation bias: naive monitoring vs bridge correction")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, tz, path)


def gap_vs_barrier(wells, path):
    """Spectral gap of the symmetric double well against barrier height (log scale), with Kramers asymptote and fit."""
    _style()
    d = wells["metrics"]["double_well"]
    rows = d["rows"]
    du = np.array([r["delta_u"] for r in rows])
    lam1 = np.array([r["lam"][1] for r in rows])
    lam2 = np.array([r["lam"][2] for r in rows])
    kr = np.array([r["kramers"] for r in rows])
    fd = np.array([r["fd_lam1"] for r in rows])
    s = wells["config"]["s"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axs[0]
    ax.semilogy(du, lam1, "o-", color=C[0], label="$\\lambda_1$ (exponentially fitted scheme)")
    ax.semilogy(du, lam2, "s-", color=C[2], label="$\\lambda_2$ (intra-well relaxation)")
    ax.semilogy(du, kr, "--", color=C[1], label="Kramers: $(\\sqrt{32}\\,\\Delta U/\\pi)e^{-2\\Delta U/s^2}$")
    pos = fd > 0
    ax.semilogy(du[pos], fd[pos], "x", color=PALETTE["red"], ms=7, label="$\\lambda_1$, plain FD (invalid where $|\\lambda_0|\\gtrsim\\lambda_1$)")
    f = [f for f in d["fits"] if f["dU_min"] == 4.0] or d["fits"][-1:]
    if f:
        f = f[0]
        dd = np.linspace(f["dU_min"], du.max(), 50)
        ax.semilogy(dd, dd * np.exp(f["kramers_form_intercept"] + f["kramers_form_slope"] * dd), ":",
                    color=C[3], lw=2, label=f"fit $\\Delta U \\exp(c - m\\Delta U)$, m={-f['kramers_form_slope']:.3f}$\\pm${f['kramers_form_slope_se']:.3f}")  # fmt: skip
    ax.set_xlabel("barrier height $\\Delta U$ (s = %g)" % s)
    ax.set_ylabel("eigenvalue")
    ax.set_title("Gap closes exponentially with barrier height")
    ax.legend(fontsize=7.5)
    ax = axs[1]
    ax.plot(du, lam1 / kr, "o-", color=C[0], label="$\\lambda_1$ / Kramers")
    ax.axhline(1, color=PALETTE["ink"], lw=0.8)
    ax.set_xlabel("barrier height $\\Delta U$")
    ax.set_ylabel("ratio")
    ax.set_title("Kramers is asymptotic: ratio -> 1 as $\\Delta U/s^2$ grows")
    ax.set_ylim(0.85, 1.05)
    ax.legend(fontsize=8)
    _save(fig, wells, path)
