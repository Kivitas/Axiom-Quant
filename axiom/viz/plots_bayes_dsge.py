"""Figures for the HMC/NUTS validation and the DSGE estimation. Built ONLY from recorded benchmark JSON."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from axiom.viz.plots import PALETTE, _save, _style

VARS = ["output gap x (%)", "inflation (ann. pp)", "policy rate (ann. pp)"]
SHOCKS = ["demand shock", "cost-push shock", "monetary shock"]
PRETTY = {
    "sigma": r"$\sigma$", "kappa": r"$\kappa$", "phi_pi": r"$\phi_\pi$", "phi_x": r"$\phi_x$", "rho_i": r"$\rho_i$",
    "rho_d": r"$\rho_d$", "rho_s": r"$\rho_s$", "rho_m": r"$\rho_m$", "sd_d": r"$sd_d$", "sd_s": r"$sd_s$",
    "sd_m": r"$sd_m$", "gamma": r"$\gamma$", "pi_a": r"$\pi_a$", "r_a": r"$r_a$",
}  # fmt: skip


def leapfrog_scaling(rec, path):
    _style()
    m, c = rec["metrics"], rec["config"]
    eps = np.array(c["eps"])
    err = np.array(m["max_energy_error"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    ax[0].loglog(eps, err, "o-", color=PALETTE["blue"], label="max |H - H0| along trajectory")
    ax[0].loglog(eps, err[0] * (eps / eps[0]) ** 2, "--", color=PALETTE["gray"], label=r"$\propto \epsilon^2$")
    ax[0].set_xlabel(r"step size $\epsilon$ (trajectory length fixed at 2)")
    ax[0].set_ylabel("energy error")
    ax[0].set_title(f"Leapfrog energy error: log-log slope {m['loglog_slope']:.2f}")
    ax[0].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[1].xaxis.set_minor_formatter(plt.NullFormatter())
    ax[0].legend()
    a = m["accept_vs_eps"]
    ax[1].semilogx(a["eps"], a["accept"], "s-", color=PALETTE["orange"])
    ax[1].set_xlabel(r"step size $\epsilon$ (fixed length 2, 10-d standard normal)")
    ax[1].set_ylabel("mean Metropolis acceptance")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title(f"Acceptance -> 1 as eps -> 0; reversibility error {m['reversibility_max_error']:.1e}")
    _save(fig, rec, path)


def nuts_vs_rwm_trace(rec, path):
    _style()
    r = rec["metrics"]["corr_gauss_d20"]
    sd0 = 1.0
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, sharey=True)
    tn, tr = np.array(r["trace"]["nuts_dense"]), np.array(r["trace"]["rwm"])
    ax[0].plot(tn, color=PALETTE["blue"], lw=0.9)
    ax[0].set_title(f"NUTS (dense), first 300 draws of x[0], 20-d Gaussian rho=0.95; min bulk ESS {r['nuts_dense']['ess_bulk_min']:.0f}", fontsize=9)
    ax[1].plot(tr, color=PALETTE["orange"], lw=0.9)
    ax[1].set_title(f"Adaptive RWM, 300 thinned draws; min bulk ESS {r['rwm']['ess_bulk_min']:.0f} of {r['rwm']['n_draws']}", fontsize=9)
    ax[1].set_xlabel("plotted draw index")
    for a in ax:
        a.axhline(0, color=PALETTE["gray"], lw=0.6)
        a.set_ylabel("x[0]")
    del sd0
    _save(fig, rec, path)


def ess_comparison(rec, path):
    _style()
    m = rec["metrics"]
    rows = [
        ("normal_d10", "nuts", "NUTS-diag", "N(0,I) d=10"),
        ("normal_d100", "nuts", "NUTS-diag", "N(0,I) d=100"),
        ("corr_gauss_d20", "nuts", "NUTS-diag", "corr. Gauss d=20 (diag)"),
        ("corr_gauss_d20", "nuts_dense", "NUTS-dense", "corr. Gauss d=20 (dense)"),
        ("banana", "nuts", "NUTS-diag", "banana"),
        ("logistic_d6", "nuts", "NUTS-diag", "logistic reg. d=6"),
        ("conjugate_hier", "nuts", "NUTS-diag", "hier. normal d=9"),
    ]
    labels, nu_s, rw_s, nu_e, rw_e = [], [], [], [], []
    for key, sk, _, lab in rows:
        nu = m[key][sk]
        rw = m[key]["rwm"]
        labels.append(lab)
        nu_s.append(nu["ess_per_second"])
        rw_s.append(rw["ess_per_second"])
        nu_e.append(nu["ess_per_eval"])
        rw_e.append(rw["ess_per_eval"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=False)
    for a, (u, v), ttl in zip(ax, ((nu_s, rw_s), (nu_e, rw_e)), ("min bulk ESS per second (Python loops, one core)", "min bulk ESS per target evaluation"), strict=True):
        a.bar(x - 0.2, u, 0.4, color=PALETTE["blue"], label="NUTS (per gradient)")
        a.bar(x + 0.2, v, 0.4, color=PALETTE["orange"], label="adaptive RWM (per log-density eval)")
        a.set_yscale("log")
        a.set_xticks(x)
        a.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        a.set_title(ttl)
    ax[0].legend(fontsize=8)
    _save(fig, rec, path)


def banana_funnel(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    b = m["banana"]
    ax[0].scatter(*np.array(b["samples_rwm"]).T, s=3, color=PALETTE["orange"], alpha=0.4, label="RWM")
    ax[0].scatter(*np.array(b["samples_nuts"]).T, s=3, color=PALETTE["blue"], alpha=0.4, label="NUTS")
    ax[0].set_title("Banana (b=0.03): NUTS vs RWM draws")
    ax[0].set_xlabel("x1")
    ax[0].set_ylabel("x2")
    ax[0].legend(markerscale=4)
    f = m["funnel_d10"]
    for a, key, ttl in ((ax[1], "nuts_centered", "Funnel, centered"), (ax[2], "nuts", "Funnel, non-centered")):
        d = f[key]
        s = np.array(d["samples"])
        if key == "nuts":  # map back to the funnel coordinates for display
            s = np.column_stack([s[:, 0], np.exp(s[:, 0] / 2) * s[:, 1]])
        a.scatter(s[:, 1], s[:, 0], s=3, color=PALETTE["blue"], alpha=0.4, label="draws")
        if d["div_points"]:
            dv = np.array(d["div_points"])
            a.scatter(dv[:, 1], dv[:, 0], s=14, color=PALETTE["red"], marker="x", label=f"divergent ({d['n_div']})")
        a.set_xlim(-8, 8)
        a.set_ylim(-9, 9)
        a.set_xlabel("x1")
        a.set_ylabel("v")
        a.set_title(f"{ttl}\n{d['pct_div']:.1f}% div., var(v)={d['v_var']:.1f} (exact 9)", fontsize=9)
        a.legend(markerscale=2, fontsize=8)
    _save(fig, rec, path)


def energy_plot(rec, path):
    _style()
    f = rec["metrics"]["funnel_d10"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, key, ttl in ((ax[0], "nuts_centered", "centered funnel"), (ax[1], "nuts", "non-centered funnel")):
        es = f[key]["energy_stats"]
        bins = np.array(es["bins"])
        mid = 0.5 * (bins[1:] + bins[:-1])
        a.step(mid, es["marginal"], where="mid", color=PALETTE["blue"], label=r"marginal energy $\pi_E$")
        a.step(mid, es["transition"], where="mid", color=PALETTE["orange"], label=r"energy transition $\pi_{\Delta E}$")
        a.set_title(f"Energy plot, {ttl}: E-BFMI = {es['ebfmi']:.2f}")
        a.set_xlabel("centered energy")
        a.legend(fontsize=8)
    _save(fig, rec, path)


def sbc_hist(rec, path, params=None, ncols=3):
    _style()
    m = rec["metrics"]
    L, nb = rec["config"]["L"], rec["config"]["n_bins"]
    per = m["per_param"]
    names = params or list(per.keys())
    names = [k for k in names if k in per]
    n = len(names)
    nrow = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrow, ncols, figsize=(3.6 * ncols, 2.6 * nrow), squeeze=False)
    for a in axs.ravel():
        a.set_visible(False)
    for a, k in zip(axs.ravel(), names, strict=False):
        a.set_visible(True)
        r = np.array(per[k]["ranks"])
        nb_k = nb if len(r) >= 40 else 4
        h = np.bincount(r // ((L + 1) // nb_k), minlength=nb_k)
        a.bar(np.arange(nb_k), h, color=PALETTE["blue"], alpha=0.8)
        e = len(r) / nb_k
        a.axhline(e, color=PALETTE["gray"], ls="--", lw=1)
        sd = np.sqrt(len(r) * (1 / nb_k) * (1 - 1 / nb_k))
        a.fill_between([-0.5, nb_k - 0.5], e - 1.96 * sd, e + 1.96 * sd, color=PALETTE["gray"], alpha=0.2)
        a.set_title(f"{PRETTY.get(k, k)} (N={len(r)})")
        a.set_xticks([])
    fig.suptitle("SBC rank histograms (grey band: pointwise 95% under uniformity)", fontsize=10)
    _save(fig, rec, path)


def sbc_pooled(rec, path):
    """DSGE SBC: pooled rank histogram and per-parameter coverage."""
    _style()
    m = rec["metrics"]
    nb = rec["config"]["n_bins"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = np.array(m["pooled"]["hist"])
    e = h.sum() / nb
    ax[0].bar(np.arange(nb), h, color=PALETTE["blue"], alpha=0.8)
    ax[0].axhline(e, color=PALETTE["gray"], ls="--")
    sd = np.sqrt(h.sum() * (1 / nb) * (1 - 1 / nb))
    ax[0].fill_between([-0.5, nb - 0.5], e - 1.96 * sd, e + 1.96 * sd, color=PALETTE["gray"], alpha=0.2)
    ax[0].set_title(f"Pooled ranks, {len(m['per_param'])} params x {m['n_ok']} datasets (chi2 p={m['pooled']['p_value']:.2f})", fontsize=9)
    ax[0].set_xlabel("rank bin")
    names = list(m["per_param"])
    c90 = [m["per_param"][k]["cover90"] for k in names]
    c50 = [m["per_param"][k]["cover50"] for k in names]
    x = np.arange(len(names))
    ax[1].plot(x, c90, "o", color=PALETTE["blue"], label="central 90% interval")
    ax[1].plot(x, c50, "s", color=PALETTE["orange"], label="central 50% interval")
    ax[1].axhline(0.9, color=PALETTE["blue"], ls=":")
    ax[1].axhline(0.5, color=PALETTE["orange"], ls=":")
    n = m["n_ok"]
    for p, col in ((0.9, PALETTE["blue"]), (0.5, PALETTE["orange"])):
        se = np.sqrt(p * (1 - p) / max(n, 1))
        ax[1].fill_between([-0.5, len(names) - 0.5], p - 1.96 * se, p + 1.96 * se, color=col, alpha=0.12)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([PRETTY.get(k, k) for k in names], rotation=45)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("empirical coverage")
    ax[1].set_title(f"Coverage of true parameter (N={n} datasets;\nbands = binomial 95%)", fontsize=9)
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def determinacy_region(rec, path):
    _style()
    c, m = rec["config"], rec["metrics"]
    pp, px = np.array(c["phi_pi_grid"]), np.array(c["phi_x_grid"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    cmap = ListedColormap([PALETTE["gray"], PALETTE["green"], PALETTE["red"]])
    for a, key in zip(ax, m["determinacy_grids"], strict=True):
        g = m["determinacy_grids"][key]
        a.pcolormesh(pp, px, np.array(g["qz_code"]), cmap=cmap, vmin=0, vmax=2, shading="nearest", alpha=0.75)
        a.plot(m["taylor_boundary_phi_pi"], px, "k--", lw=1.4)
        a.set_xlabel(r"$\phi_\pi$")
        a.set_title(f"{key}, kappa={c['kappa_grid']}: QZ mismatches vs analytic = {g['mismatches_vs_analytic']}")
    ax[0].set_ylabel(r"$\phi_x$")
    ax[1].legend(
        handles=[Patch(color=PALETTE["green"], label="determinate (QZ)"), Patch(color=PALETTE["red"], label="indeterminate (QZ)"),
                 Patch(color=PALETTE["gray"], label="no stable solution"), plt.Line2D([], [], color="k", ls="--", label=r"$\kappa(\phi_\pi-1)+(1-\beta)\phi_x=0$")],
        fontsize=8, loc="upper right",
    )  # fmt: skip
    _save(fig, rec, path)


def irf_bands(rec, path):
    _style()
    m = rec["metrics"]
    b = np.array(m["irf_bands"])  # (5, H, 3, 3): q05, q16, q50, q84, q95
    H = b.shape[1]
    h = np.arange(H)
    fig, axs = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for v in range(3):
        for s in range(3):
            a = axs[v, s]
            a.fill_between(h, b[0, :, v, s], b[4, :, v, s], color=PALETTE["blue"], alpha=0.18, label="90% band")
            a.fill_between(h, b[1, :, v, s], b[3, :, v, s], color=PALETTE["blue"], alpha=0.35, label="68% band")
            a.plot(h, b[2, :, v, s], color=PALETTE["blue"], lw=1.6, label="posterior median")
            a.axhline(0, color=PALETTE["gray"], lw=0.7)
            if v == 0:
                a.set_title(SHOCKS[s] + " (+1 sd)")
            if s == 0:
                a.set_ylabel(VARS[v])
            if v == 2:
                a.set_xlabel("quarters after shock")
    axs[0, 0].legend(fontsize=7)
    _save(fig, rec, path)


def _prior_pdf(row, x):
    k, m, s = row["prior_kind"], row["prior_mean"], row["prior_sd"]
    shift = 1.0 if row["prior_transform"] == "shift1" else 0.0
    if k == "gamma":
        return stats.gamma.pdf(x - shift, (m / s) ** 2, scale=s**2 / m)
    if k == "beta":
        nu = m * (1 - m) / s**2 - 1
        return stats.beta.pdf(x, m * nu, (1 - m) * nu)
    return stats.norm.pdf(x, m, s)


def prior_vs_posterior(rec, path, truth=None):
    _style()
    m = rec["metrics"]
    names = list(rec["config"]["names"])  # JSON sorts dict keys; draw columns follow this order
    draws = np.array(m["posterior_draws"])
    fig, axs = plt.subplots(3, 5, figsize=(14, 7.2))
    for a in axs.ravel():
        a.set_visible(False)
    for j, (a, k) in enumerate(zip(axs.ravel(), names, strict=False)):
        a.set_visible(True)
        r = m["params"][k]
        x = draws[:, j]
        lo = min(x.min(), r["prior_q05"])
        hi = max(x.max(), r["prior_q95"])
        pad = 0.15 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 400)
        if r["prior_transform"] in ("pos", "shift1"):
            grid = grid[grid > (1.0 if r["prior_transform"] == "shift1" else 0.0)]
        if r["prior_transform"] == "unit":
            grid = grid[(grid > 0) & (grid < 1)]
        a.plot(grid, _prior_pdf(r, grid), color=PALETTE["gray"], lw=1.4, label="prior")
        a.hist(x, bins=30, density=True, color=PALETTE["blue"], alpha=0.55, label="posterior")
        if truth is not None or "truth" in r:
            a.axvline(r["truth"], color=PALETTE["red"], lw=1.4, label="truth")
        a.set_title(f"{PRETTY.get(k, k)}  contraction {r['contraction']:.2f}" + ("  [prior-driven/conflict]" if r["weakly_identified"] else ""), fontsize=9)
        a.set_yticks([])
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower right", ncol=3, fontsize=9)
    _save(fig, rec, path)


def recovery_plot(rec, path):
    _style()
    m = rec["metrics"]
    names = list(rec["config"]["names"])
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, k in enumerate(names):
        r = m["params"][k]
        s = r["prior_sd_mc"]
        mu = r["prior_mean"] if r["prior_transform"] != "shift1" else r["prior_mean"] + 1
        # standardise by prior sd so parameters share an axis
        z = lambda v, mu=mu, s=s: (v - mu) / s  # noqa: E731
        ax.plot([i, i], [z(r["q05"]), z(r["q95"])], color=PALETTE["blue"], lw=5, alpha=0.5)
        ax.plot(i, z(r["post_mean"]), "o", color=PALETTE["blue"])
        ax.plot(i, z(r["truth"]), "D", color=PALETTE["red"], ms=6)
        ax.plot([i - 0.3, i + 0.3], [z(r["prior_q05"])] * 2, color=PALETTE["gray"], lw=1)
        ax.plot([i - 0.3, i + 0.3], [z(r["prior_q95"])] * 2, color=PALETTE["gray"], lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([PRETTY.get(k, k) for k in names])
    ax.set_ylabel("(value - prior mean) / prior sd")
    ax.set_title(f"Recovery on simulated data (T={rec['config']['T']}): 90% posterior intervals (blue), truth (red),\nprior 5-95% ticks (grey); truth inside 90% interval: {m['truth_in_90_count']}/{m['n_params']}", fontsize=9)
    _save(fig, rec, path)


def ppc_plot(rec, path):
    _style()
    ppc = rec["metrics"]["ppc"]
    keys = list(ppc)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, k in enumerate(keys):
        r = ppc[k]
        rng = r["rep_q95"] - r["rep_q05"]
        mid = 0.5 * (r["rep_q95"] + r["rep_q05"])
        scale = max(rng / 2, 1e-9)
        ax.plot([i, i], [(r["rep_q05"] - mid) / scale, (r["rep_q95"] - mid) / scale], color=PALETTE["blue"], lw=6, alpha=0.4)
        out = r["p_two_sided"] < 0.1
        ax.plot(i, (r["observed"] - mid) / scale, "D", color=PALETTE["red"] if out else PALETTE["ink"], ms=6)
    ax.axhline(0, color=PALETTE["gray"], lw=0.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("statistic, centred at the replicate 5-95% midpoint,\nscaled by its half-width")
    ax.set_title("Posterior predictive check: model-implied 5-95% range (blue) vs observed (diamond; red = two-sided p<0.1)")
    _save(fig, rec, path)


def real_data_plot(rec, path):
    _style()
    m = rec["metrics"]
    y = np.array(m["data"])
    mask = np.array(m["mask"])
    t = np.array(m["dates"], dtype="datetime64[D]")
    fig, ax = plt.subplots(3, 1, figsize=(9.5, 6), sharex=True)
    lab = ["GDP growth (% per quarter)", "CPI inflation (ann. %)", "federal funds rate (% p.a.)"]
    for k in range(3):
        ax[k].plot(t, y[:, k], color=PALETTE["blue"], lw=1.2)
        miss = mask[:, k] == 0
        if miss.any():
            ax[k].plot(t[miss], y[miss, k], "x", color=PALETTE["red"], ms=4, label="masked (not used in the likelihood)")
            ax[k].legend(fontsize=8)
        ax[k].set_ylabel(lab[k])
    _save(fig, rec, path)
