"""Figures for the statistical-mechanics "market" module, built ONLY from recorded JSON records.

All data are simulated; the lattice is a model analogy, not market evidence (the footer says so).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style

_LCOL = [PALETTE[k] for k in ("blue", "orange", "green", "purple", "teal", "red", "gray")]


def ising_phase_diagram(rec, path):
    """Order parameter |m| (net liquidity imbalance) and energy per spin vs T, with Onsager overlaid."""
    _style()
    m = rec["metrics"]
    T = np.array(m["T"])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax[0].plot(m["T_dense"], m["onsager_m_dense"], color=PALETTE["ink"], lw=1.6, label="Onsager (infinite lattice)")
    for c, (L, d) in zip(_LCOL, m["per_L"].items()):
        ax[0].errorbar(T, d["absm"], yerr=d["absm_err"], fmt="o-", ms=4, lw=0.9, color=c, capsize=2, label=f"L = {L}")
    ax[0].axvline(m["tc"], color=PALETTE["red"], ls="--", lw=1)
    ax[0].text(m["tc"] + 0.04, 0.9, f"Tc = {m['tc']:.4f}", color=PALETTE["red"], fontsize=9)
    ax[0].set(xlabel="temperature T  (macro-uncertainty stand-in)", ylabel="|m|  (net liquidity imbalance)",
              title="Order parameter vs T", xlim=(0.8, 4.05), ylim=(0, 1.03))
    ax[0].legend(loc="center right")
    ax[1].plot(T, m["onsager_e"], color=PALETTE["ink"], lw=1.6, label="Onsager (infinite lattice)")
    for c, (L, d) in zip(_LCOL, m["per_L"].items()):
        ax[1].errorbar(T, d["e"], yerr=d["e_err"], fmt="o", ms=4, color=c, capsize=2, label=f"L = {L}")
    ax[1].axvline(m["tc"], color=PALETTE["red"], ls="--", lw=1)
    ax[1].set(xlabel="temperature T", ylabel="energy per spin", title="Energy per spin vs T")
    ax[1].legend(loc="lower right")
    _save(fig, rec, path)


def ising_binder(rec, path):
    """Binder cumulant curves U_L(T) near Tc and the pairwise crossings."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for c, L in zip(_LCOL, m["Ls"]):
        d = m["data"][str(L)]
        ax[0].errorbar(d["T"], d["binder"], yerr=d["binder_err"], fmt="o-", ms=3, lw=0.8, color=c, capsize=1.5, label=f"L = {L}")
    tc = m["exact"]["tc"]
    ax[0].axvline(tc, color=PALETTE["red"], ls="--", lw=1, label="Onsager Tc")
    est = m["tc_estimate"]
    if np.isfinite(est.get("Tc", np.nan)):
        ax[0].axvspan(est["Tc"] - est["total_err"], est["Tc"] + est["total_err"], color=PALETTE["blue"], alpha=0.15,
                      label="crossing estimate ± err")
    ax[0].set(xlabel="T", ylabel="Binder cumulant  U = 1 - <m^4>/(3<m^2>^2)", title="Binder cumulants (2-D Ising)",
              xlim=(tc - 0.1, tc + 0.1))
    ax[0].legend(fontsize=7, ncol=2)
    cr = [c for c in m["binder_crossings"] if np.isfinite(c["Tc"])]
    lab = [f"{c['L1']},{c['L2']}" for c in cr]
    ax[1].errorbar(range(len(cr)), [c["Tc"] for c in cr], yerr=[c["err"] for c in cr], fmt="o", color=PALETTE["blue"], capsize=3)
    ax[1].axhline(tc, color=PALETTE["red"], ls="--", lw=1, label="Onsager Tc")
    ax[1].set_xticks(range(len(cr)), lab, fontsize=8)
    ax[1].set(xlabel="size pair (L1, L2)", ylabel="crossing T", title="Pairwise crossings (stat. error only)")
    ax[1].legend()
    _save(fig, rec, path)


def ising_collapse(rec, path):
    """Finite-size-scaling collapse of |m| and chi, using the exact exponents."""
    _style()
    m = rec["metrics"]
    bn, one_nu = m["collapse"]["beta_over_nu"], m["collapse"]["one_over_nu"]
    tc = m["exact"]["tc"]
    gn = m["exact"]["gamma_over_nu"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    for c, L in zip(_LCOL, m["Ls"]):
        d = m["data"][str(L)]
        T = np.array(d["T"])
        x = (T - tc) * L**one_nu
        ax[0].errorbar(x, np.array(d["absm"]) * L**bn, yerr=np.array(d["absm_err"]) * L**bn, fmt="o-", ms=3, lw=0.7, color=c, label=f"L = {L}")
        ax[1].errorbar(x, np.array(d["chi"]) * L**-gn, yerr=np.array(d["chi_err"]) * L**-gn, fmt="o-", ms=3, lw=0.7, color=c)
        ax[2].errorbar(x, d["binder"], yerr=d["binder_err"], fmt="o-", ms=3, lw=0.7, color=c)
    ax[0].set(xlabel="(T - Tc) L^(1/nu), nu = 1", ylabel="|m| L^(beta/nu), beta/nu = 1/8", title="Magnetisation collapse")
    ax[1].set(xlabel="(T - Tc) L^(1/nu)", ylabel="chi L^(-gamma/nu), gamma/nu = 7/4", title="Susceptibility collapse")
    ax[2].set(xlabel="(T - Tc) L^(1/nu)", ylabel="U", title="Binder cumulant collapse")
    ax[0].legend(fontsize=7)
    _save(fig, rec, path)


def ising_fss(rec, path):
    """Log-log FSS of chi_max, chi(Tc), |m|(Tc) with fitted slopes vs exact exponents."""
    _style()
    m = rec["metrics"]
    Ls = np.array(m["Ls"], float)
    i0 = m["i0"]
    ex = m["exact"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    chimax = np.array([m["chi_peak"][str(int(L))]["chi"] for L in Ls])
    chimax_e = np.array([m["chi_peak"][str(int(L))]["err"] for L in Ls])
    chitc = np.array([m["data"][str(int(L))]["chi"][i0] for L in Ls])
    chitc_e = np.array([m["data"][str(int(L))]["chi_err"][i0] for L in Ls])
    ax[0].errorbar(Ls, chimax, yerr=chimax_e, fmt="o", color=PALETTE["blue"], label="chi_max")
    ax[0].errorbar(Ls, chitc, yerr=chitc_e, fmt="s", color=PALETTE["orange"], label="chi(Tc)")
    f = m["fit_all_L"]
    xx = np.linspace(Ls.min(), Ls.max(), 50)
    for key, col, lab in (("chi_max", PALETTE["blue"], "fit chi_max"), ("chi_at_tc", PALETTE["orange"], "fit chi(Tc)")):
        ax[0].plot(xx, np.exp(f[key]["intercept"]) * xx ** f[key]["slope"], color=col, lw=1,
                   label=f"{lab}: {f[key]['slope']:.3f}±{f[key]['slope_err']:.3f}")
    ax[0].plot(xx, chimax[0] * (xx / Ls[0]) ** ex["gamma_over_nu"], "k--", lw=0.9, label=f"exact slope {ex['gamma_over_nu']}")
    ax[0].set(xscale="log", yscale="log", xlabel="L", ylabel="susceptibility", title="chi ~ L^(gamma/nu)")
    ax[0].legend(fontsize=7)
    am = np.array([m["data"][str(int(L))]["absm"][i0] for L in Ls])
    ae = np.array([m["data"][str(int(L))]["absm_err"][i0] for L in Ls])
    ax[1].errorbar(Ls, am, yerr=ae, fmt="o", color=PALETTE["green"], label="|m|(Tc)")
    fm = f["absm_at_tc"]
    ax[1].plot(xx, np.exp(fm["intercept"]) * xx ** fm["slope"], color=PALETTE["green"], lw=1,
               label=f"fit: slope {fm['slope']:.3f}±{fm['slope_err']:.3f}")
    ax[1].plot(xx, am[0] * (xx / Ls[0]) ** -ex["beta_over_nu"], "k--", lw=0.9, label=f"exact slope -{ex['beta_over_nu']}")
    ax[1].set(xscale="log", yscale="log", xlabel="L", ylabel="|m| at Tc", title="|m| ~ L^(-beta/nu)")
    ax[1].legend(fontsize=7)
    _save(fig, rec, path)


def ising_autocorr(rec, path):
    """Autocorrelation time of |m| at Tc: Metropolis vs Swendsen-Wang."""
    _style()
    a = rec["metrics"]["algos"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for algo, col, lab in (("metropolis", PALETTE["orange"], "single-spin Metropolis"), ("sw", PALETTE["blue"], "Swendsen-Wang")):
        rows = a[algo]["rows"]
        L = np.array([r["L"] for r in rows])
        ax[0].errorbar(L, [r["tau_absm"] for r in rows], yerr=[r["tau_absm_err"] for r in rows], fmt="o-", color=col,
                       label=f"{lab}: z = {a[algo]['z_fit']:.2f}±{a[algo]['z_fit_err']:.2f}")
        ax[1].plot(L, [r["sec_per_indep_sample"] for r in rows], "o-", color=col, label=lab)
    ax[0].set(xscale="log", yscale="log", xlabel="L", ylabel="tau_int of |m|  (sweeps)", title="Critical slowing down at Tc")
    ax[0].legend(fontsize=8)
    ax[1].set(xscale="log", yscale="log", xlabel="L", ylabel="wall-clock s per independent sample", title="Cost per independent sample")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def ising_hysteresis(rec, path):
    """Hysteresis loops m(h) below, at and above Tc: abrupt switching vs smooth response."""
    _style()
    m = rec["metrics"]
    names = [("below_Tc", PALETTE["blue"]), ("at_Tc", PALETTE["orange"]), ("above_Tc", PALETTE["green"])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for a, (n, c) in zip(ax, names):
        lp = m["loops"][n]
        h, mm = np.array(lp["h"]), np.array(lp["m"])
        for r in range(1, mm.shape[1]):
            a.plot(h, mm[:, r], color=c, lw=0.6, alpha=0.3)
        a.plot(h, mm[:, 0], color=c, lw=1.6)
        jmp = np.mean(lp["abruptness"])
        a.set(xlabel="field h  (news / order-flow imbalance)",
              title=f"T = {lp['T']:.3f}  ({n.replace('_', ' ')})\nlargest dh=0.05 window holds {100 * jmp:.0f}% of the m swing")
    ax[0].set_ylabel("m  (net liquidity imbalance)")
    _save(fig, rec, path)


def ising_quench(rec, path):
    """|m|(t) and signed m(t) after a sudden quench of T across Tc."""
    _style()
    cs = rec["metrics"]["cases"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    titles = {"cool_h0": "cool 4.0 -> 1.5, h = 0", "cool_h_small": "cool 4.0 -> 1.5, small field h = 0.02", "heat_h0": "heat 1.5 -> 4.0, h = 0"}
    for a, (k, c) in zip(ax, cs.items()):
        t, m = np.array(c["t"]), np.array(c["m"])
        for r in range(m.shape[1]):
            a.plot(t, m[:, r], lw=0.9, color=_LCOL[r % len(_LCOL)], alpha=0.85)
        a.plot(t, np.abs(m).mean(1), color=PALETTE["ink"], lw=2)
        a.axvline(0, color=PALETTE["red"], ls="--", lw=1)
        a.set(xlabel="sweeps after quench (Metropolis); black = mean |m|", title=titles.get(k, k))
    ax[0].set_ylabel("m")
    _save(fig, rec, path)


def potts_binder(rec, path):
    """q = 3 Potts Binder cumulants and crossing vs the exact Tc."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    tc = m["tc_exact"]
    for c, L in zip(_LCOL, m["Ls"]):
        d = m["data"][str(L)]
        ax[0].errorbar(d["T"], d["binder"], yerr=d["binder_err"], fmt="o-", ms=3, lw=0.8, color=c, capsize=1.5, label=f"L = {L}")
    ax[0].axvline(tc, color=PALETTE["red"], ls="--", lw=1, label="exact Tc")
    ax[0].set(xlabel="T", ylabel="Binder cumulant (Potts order parameter)", title="q = 3 Potts: Binder cumulants")
    ax[0].legend(fontsize=7)
    cr = [c for c in m["binder_crossings"] if np.isfinite(c["Tc"])]
    ax[1].errorbar(range(len(cr)), [c["Tc"] for c in cr], yerr=[c["err"] for c in cr], fmt="o", color=PALETTE["blue"], capsize=3)
    ax[1].axhline(tc, color=PALETTE["red"], ls="--", lw=1, label="exact Tc")
    ax[1].set_xticks(range(len(cr)), [f"{c['L1']},{c['L2']}" for c in cr], fontsize=8)
    ax[1].set(xlabel="size pair", ylabel="crossing T", title="Pairwise crossings")
    ax[1].legend()
    _save(fig, rec, path)
