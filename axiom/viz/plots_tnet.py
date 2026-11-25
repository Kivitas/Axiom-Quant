"""Figures for the tnet module.  Built ONLY from recorded benchmark JSON (p7tnet_*)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

COLS = [PALETTE[k] for k in ("blue", "orange", "green", "purple", "red", "teal", "gray")]


def compress_figure(rec, path):
    """TT-SVD: error vs bond dimension, mid-bond singular spectra, and QTT rank vs resolution."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for i, c in enumerate(m["cases"]):
        lab = c["kind"] + (f" (rho={c['rho']})" if c["rho"] is not None and c["kind"] == "gauss" else "")
        rs = [r["max_rank"] for r in c["curve"]]
        ax[0].plot(rs, [max(r["rel_err"], 1e-16) for r in c["curve"]], marker="o", ms=4, color=COLS[i % 7], label=lab)
        sp = np.array(c["spectrum_mid_bond"])
        ax[1].semilogy(np.arange(1, len(sp) + 1), np.maximum(sp, 1e-17), color=COLS[i % 7], label=lab)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("maximum TT bond dimension r")
    ax[0].set_ylabel("relative Frobenius error")
    ax[0].set_title(f"TT-SVD error vs rank ({m['d']}-d grid, n={m['n']})", fontsize=10)
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("index j of singular value of the middle unfolding")
    ax[1].set_ylabel("sigma_j / sigma_1 (entanglement spectrum)")
    ax[1].set_title("Middle-bond spectra: fast decay = compressible", fontsize=10)
    ax[1].set_ylim(1e-16, 2)
    fns = sorted({q["function"] for q in m["qtt"]})
    for i, fn in enumerate(fns):
        rows = sorted((q for q in m["qtt"] if q["function"] == fn), key=lambda q: q["L"])
        ax[2].plot([q["L"] for q in rows], [q["max_rank"] for q in rows], marker="o", ms=4, color=COLS[i % 7], label=fn)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("L (grid has 2^L points)")
    ax[2].set_ylabel("max QTT rank at eps = 1e-8")
    ax[2].set_title("Quantised TT of 1-d functions", fontsize=10)
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def pde_scaling_figure(rec, path):
    """Curse of dimensionality: memory, wall time and rank of the TT solver vs the dense full-grid solver."""
    _style()
    m = rec["metrics"]
    S = m["scaling"]
    d = [s["d"] for s in S]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
    ax[0].semilogy(d, [s["dense_size"] * 8 / 1e6 for s in S], marker="s", color=PALETTE["red"], label=f"dense array n^d (n={m['n']}), one copy")
    ax[0].semilogy(d, [s["tt_nparams_final"] * 8 / 1e6 for s in S], marker="o", color=PALETTE["blue"], label="TT at final time")
    ax[0].semilogy(d, [s["init_nparams"] * 8 / 1e6 for s in S], marker="^", ls="--", color=PALETTE["teal"], label="TT of the payoff (TT-cross)")
    ax[0].set_xlabel("dimension d (assets)")
    ax[0].set_ylabel("memory of the state (MB)")
    ax[0].set_title("Memory", fontsize=10)
    ax[0].legend(fontsize=7)
    fd = [s for s in S if "full_seconds" in s]
    ax[1].semilogy([s["d"] for s in fd], [s["full_seconds"] for s in fd], marker="s", color=PALETTE["red"], label="dense full-grid RK4")
    ax[1].semilogy(d, [s["tt_seconds"] for s in S], marker="o", color=PALETTE["blue"], label="TT RK4 (with rounding)")
    ax[1].semilogy(d, [s["cross_seconds"] for s in S], marker="^", ls="--", color=PALETTE["teal"], label="TT-cross of the payoff")
    ax[1].set_xlabel("dimension d (assets)")
    ax[1].set_ylabel("wall time for the whole solve (s)")
    ax[1].set_title("Time (1 thread): the dense solver wins at these sizes", fontsize=10)
    ax[1].legend(fontsize=7)
    for s in S:
        ax[2].plot(np.arange(len(s["rank_history"])), s["rank_history"], marker=".", color=COLS[(s["d"] - 2) % 7], label=f"d={s['d']}")
    ax[2].set_xlabel("RK4 step")
    ax[2].set_ylabel("max TT bond dimension")
    ax[2].set_title("Rank during the solve (kink smooths out)", fontsize=10)
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def pde_accuracy_figure(rec, path):
    """Price error vs grid size n (dense, vs closed form) and vs TT rank cap (vs dense on the same grid and vs closed form)."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for i, d in enumerate(sorted({r["d"] for r in m["acc_n"]})):
        rows = [r for r in m["acc_n"] if r["d"] == d]
        ax[0].loglog([r["n"] for r in rows], [abs(r["price_full"] - r["price_exact"]) for r in rows], marker="o", color=COLS[i], label=f"d={d}")
    n = np.array(sorted({r["n"] for r in m["acc_n"]}), float)
    ax[0].loglog(n, 0.5 * np.abs(m["acc_n"][0]["price_full"] - m["acc_n"][0]["price_exact"]) * (n[0] / n) ** 2, ls=":", color=PALETTE["gray"],
                 label="slope -2 (reference)")
    ax[0].set_xlabel("grid points per axis n")
    ax[0].set_ylabel("|dense PDE price - closed form|")
    ax[0].set_title("Discretisation error of the dense solver", fontsize=10)
    ax[0].legend(fontsize=7)
    ra = m["rank_acc"]
    rows = ra["rows"]
    rs = [r["max_rank"] for r in rows]
    ax[1].semilogy(rs, [max(abs(r["price_tt"] - ra["price_full"]), 1e-16) for r in rows], marker="o", color=PALETTE["blue"], label="|TT - dense| (same grid)")
    ax[1].semilogy(rs, [abs(r["price_tt"] - ra["price_exact"]) for r in rows], marker="s", color=PALETTE["orange"], label="|TT - closed form|")
    ax[1].axhline(abs(ra["price_full"] - ra["price_exact"]), color=PALETTE["gray"], ls=":", label="dense-grid discretisation error")
    ax[1].set_xlabel("hard cap on TT bond dimension r")
    ax[1].set_ylabel("absolute price error")
    ax[1].set_title(f"Accuracy vs rank (d={ra['d']}, n={ra['n']})", fontsize=10)
    ax[1].legend(fontsize=7)
    S = m["scaling"]
    d = [s["d"] for s in S]
    ax[2].semilogy(d, [abs(s["price_tt"] - s["price_exact"]) for s in S], marker="o", color=PALETTE["blue"], label="|TT - closed form|")
    fd = [s for s in S if "price_full" in s]
    ax[2].semilogy([s["d"] for s in fd], [max(abs(s["price_tt"] - s["price_full"]), 1e-16) for s in fd], marker="^", color=PALETTE["green"],
                   label="|TT - dense| (same grid)")
    ax[2].semilogy([s["d"] for s in fd], [abs(s["price_full"] - s["price_exact"]) for s in fd], marker="s", ls="--", color=PALETTE["red"],
                   label="|dense - closed form|")
    ax[2].set_xlabel("dimension d")
    ax[2].set_ylabel("absolute price error")
    ax[2].set_title(f"Error vs d at fixed n={m['n']}", fontsize=10)
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def pde_rank_figure(rec, path):
    """Rank of payoff and of the solution vs payoff type and correlation; rank history during the solve."""
    _style()
    m = rec["metrics"]
    rows3 = [r for r in m["rows"] if r["d"] == 3]
    kinds = sorted({r["payoff"] for r in rows3})
    rhos = sorted({r["rho"] for r in rows3})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, k in enumerate(kinds):
        rr = sorted((r for r in rows3 if r["payoff"] == k), key=lambda r: r["rho"])
        x = np.arange(len(rr))
        ax[0].plot(x, [r["init_max_rank"] for r in rr], marker="o", color=COLS[i], label=f"{k}: payoff (t=0)")
        ax[0].plot(x, [r["final_field_max_rank"] for r in rr], marker="s", ls="--", color=COLS[i], label=f"{k}: solution (t=T)")
    ax[0].set_xticks(range(len(rhos)))
    ax[0].set_xticklabels([str(r) for r in rhos])
    ax[0].set_xlabel("equicorrelation rho")
    ax[0].set_ylabel("max bond dimension at eps = 1e-6")
    ax[0].set_title(f"d=3, n={m['n']}: rank of the payoff and of the solution", fontsize=10)
    ax[0].set_ylim(6, 24)
    ax[0].legend(fontsize=6.5, ncol=2, loc="upper center")
    ax[0].axhline(rows3[0]["dense_max_possible_rank"], color=PALETTE["gray"], ls=":")
    ax[0].text(0, rows3[0]["dense_max_possible_rank"], " largest possible rank", va="bottom", fontsize=7, color=PALETTE["gray"])
    for i, k in enumerate(kinds):
        for j, rho in enumerate(rhos):
            r = next(q for q in rows3 if q["payoff"] == k and q["rho"] == rho)
            ax[1].plot(r["rank_history"], color=COLS[i], alpha=0.35 + 0.65 * j / max(len(rhos) - 1, 1), lw=1.3,
                       label=f"{k}" if j == len(rhos) - 1 else None)
    ax[1].set_xlabel("RK4 step")
    ax[1].set_ylabel("max bond dimension (TT solver, eps=1e-6)")
    ax[1].set_title("Rank during the solve (darker = higher rho)", fontsize=10)
    ax[1].legend(fontsize=7)
    r4 = [r for r in m["rows"] if r["d"] == 4]
    allr = rows3 + r4
    lab = [f"d{r['d']} {r['payoff'][:4]} {r['rho']}" for r in allr]
    ax[2].barh(range(len(allr)), [abs(r["price_tt"] - r["reference"]) for r in allr], color=PALETTE["blue"], alpha=0.8, label="|TT - reference|")
    ax[2].barh(range(len(allr)), [r["reference_se"] for r in allr], color=PALETTE["orange"], height=0.3, label="reference std. error (QMC; 0 = closed form)")
    ax[2].set_xscale("log")
    ax[2].set_yticks(range(len(allr)))
    ax[2].set_yticklabels(lab, fontsize=6)
    ax[2].set_xlabel("absolute price difference")
    ax[2].set_title("Price error vs reference (discretisation-dominated)", fontsize=10)
    ax[2].legend(fontsize=6.5, loc="lower right")
    _save(fig, rec, path)


def cross_figure(rec, path):
    """RMSE (QMC, 8 randomisations) or |error| (TT-cross stages) vs number of function evaluations; one panel per integrand."""
    _style()
    m = rec["metrics"]
    cs = m["cases"]
    ncol = 4
    nrow = int(np.ceil(len(cs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.3 * nrow), squeeze=False)
    for a, c in zip(axs.ravel(), cs):
        ref = c["ref"]
        ev = [q["evals"] for q in c["qmc"]]
        rmse = [float(np.sqrt(np.mean((np.array(q["values"]) - ref) ** 2))) for q in c["qmc"]]
        floor = max(c["ref_se"], 1e-16)
        a.loglog(ev, np.maximum(rmse, 1e-16), marker="o", ms=3, color=PALETTE["orange"], label="Sobol QMC (RMSE, 8 rand.)")
        h = c["cross_history"]
        a.loglog([x["evals"] for x in h], np.maximum([abs(x["integral"] - ref) for x in h], 1e-16), marker="s", ms=3, color=PALETTE["blue"],
                 label="TT-cross (|error| per rank stage)")
        if "dense_grid_integral" in c:
            a.axhline(abs(c["dense_grid_integral"] - ref), color=PALETTE["gray"], ls=":", label="dense-grid quadrature error")
        if c["ref_se"] > 0:
            a.axhline(floor, color=PALETTE["red"], ls="--", lw=0.8, label="reference std. error")
        a.set_title(f"d={c['d']} {c['payoff']} rho={c['rho']}", fontsize=9)
        a.set_xlabel("function evaluations")
        a.set_ylabel("absolute error")
    axs.ravel()[0].legend(fontsize=6)
    for a in axs.ravel()[len(cs):]:
        a.axis("off")
    _save(fig, rec, path)


def dmrg_figure(rec, path):
    """DMRG energy error vs bond dimension (gapped and critical) and half-chain entropy vs ln N."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for i, h in enumerate(sorted({r["h"] for r in m["chi_scan"]})):
        rows = [r for r in m["chi_scan"] if r["h"] == h]
        ax[0].semilogy([r["chi"] for r in rows], [max(r["err"], 1e-16) for r in rows], marker="o", color=COLS[i], label=f"h/J = {h}")
    n = m["chi_scan"][0]["n"]
    ax[0].set_xlabel("bond dimension chi")
    ax[0].set_ylabel("E_DMRG - E_exact (free fermions)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_title(f"Open chain N={n}: energy error (>= 0: variational)", fontsize=10)
    ax[0].legend(fontsize=8)
    for i, h in enumerate(sorted({r["h"] for r in m["entropy_vs_n"]})):
        rows = [r for r in m["entropy_vs_n"] if r["h"] == h]
        ax[1].plot([r["n"] for r in rows], [r["S_half"] for r in rows], marker="o", color=COLS[i], label=f"h/J = {h}")
    f = m["critical_entropy_fit"]
    nn = np.array(sorted({r["n"] for r in m["entropy_vs_n"]}), float)
    ax[1].plot(nn, f["slope_per_ln_N"] * np.log(nn) + f["intercept"], ls=":", color=PALETTE["gray"],
               label=f"fit at h=J: {f['slope_per_ln_N']:.3f} ln N + {f['intercept']:.2f}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("chain length N")
    ax[1].set_ylabel("half-chain entanglement entropy (nats)")
    ax[1].set_title("Area law (gapped) vs log growth (critical)", fontsize=10)
    ax[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.88))
    ax[1].text(0.02, 0.02, "h/J=0.5 large N: DMRG lands in a symmetry-broken state\n(S -> 0, energy still exact): not an area-law value", transform=ax[1].transAxes,
               fontsize=6.5, color=PALETTE["red"])
    v = m["vs_ed"]
    x = np.arange(len(v))
    ax[2].bar(x - 0.2, [max(abs(r["E_dmrg"] - r["E_ed"]), 1e-17) for r in v], 0.4, color=PALETTE["blue"], label="|DMRG - ED|")
    ax[2].bar(x + 0.2, [max(abs(r["E_free_fermion"] - r["E_ed"]), 1e-17) for r in v], 0.4, color=PALETTE["green"], label="|free fermion - ED|")
    ax[2].set_yscale("log")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"h/J={r['h']}" for r in v])
    ax[2].set_ylabel("ground-state energy difference")
    ax[2].set_title(f"Validation vs exact diagonalisation (N={v[0]['n']})", fontsize=10)
    ax[2].legend(fontsize=8)
    _save(fig, rec, path)
