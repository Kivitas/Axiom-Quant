"""Figures for gaugeqft.  Built ONLY from recorded benchmark JSON (p7gq_*)."""

from __future__ import annotations

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

CCY = {"JPY": PALETTE["blue"], "GBP": PALETTE["orange"], "CHF": PALETTE["green"], "CAD": PALETTE["purple"]}


def holonomy_sim(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    labels = ["pure gauge\nmax|H|"] + [f"inject {tuple(i['triangle'])}\nmax |H - predicted|" for i in m["injected"]]
    vals = [m["pure_gauge_max_abs_H"]] + [i["max_abs_error_all_triangles_vs_prediction"] for i in m["injected"]]
    ax[0].bar(range(len(vals)), vals, color=PALETTE["teal"])
    ax[0].axhline(np.finfo(float).eps, color=PALETTE["red"], ls="--", lw=1, label="float64 eps")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-18, 1e-10)
    ax[0].set_xticks(range(len(vals)), labels, fontsize=7)
    ax[0].set_ylabel("absolute error (log-rate units)")
    ax[0].set_title(f"Exact no-arbitrage and curvature recovery\n(kappa = {m['injected'][0]['kappa']:g} = 20 bp, n = {m['n_currencies']})", fontsize=10)
    ax[0].legend(fontsize=8)
    s = np.array([r["sigma_edge"] for r in m["noise"]])
    sd = np.array([r["std_H"] for r in m["noise"]])
    se = np.array([r["se_of_std"] for r in m["noise"]])
    ax[1].errorbar(s, sd, yerr=3 * se, fmt="o", color=PALETTE["blue"], label="measured std(H) (+-3 s.e.)")
    ax[1].plot(s, np.sqrt(3) * s, color=PALETTE["orange"], lw=1.2, label=r"prediction $\sqrt{3}\,\sigma$")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("per-edge log-quote noise sigma")
    ax[1].set_ylabel("std of triangle holonomy")
    ax[1].set_title("Quote noise makes spurious holonomy", fontsize=10)
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def fx_residuals(rec, path):
    _style()
    r = rec["metrics"]["ecb_vs_fred"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    for x in ("JPY", "GBP"):
        d = np.array(r[x]["series_dates"], dtype="datetime64[D]")
        ax[0].plot(d, r[x]["series_bp"], lw=0.4, color=CCY[x], alpha=0.8, label=f"EUR-USD-{x}")
    ax[0].axhline(0, color=PALETTE["ink"], lw=0.6)
    ax[0].set_ylabel("holonomy residual (bp of log-rate)")
    ax[0].set_title("FRED-derived EUR/X cross vs ECB EUR/X reference, daily", fontsize=10)
    ax[0].legend(fontsize=8, loc="upper right")
    xs = list(r)
    rms = [r[x]["rms_bp"] for x in xs]
    rnd = [r[x]["rounding_only_rms_bp"] for x in xs]
    w = 0.38
    ax[1].bar(np.arange(len(xs)) - w / 2, rms, w, color=PALETTE["blue"], label="observed rms residual")
    ax[1].bar(np.arange(len(xs)) + w / 2, rnd, w, color=PALETTE["gray"], label="rounding-only prediction")
    ax[1].set_xticks(range(len(xs)), xs)
    ax[1].set_ylabel("rms (bp)")
    ratio = [r[x]["rms_over_rounding"] for x in xs]
    ax[1].set_title(f"Residual is {min(ratio):.0f}-{max(ratio):.0f}x the rounding scale", fontsize=10)
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def fx_timing(rec, path):
    _style()
    r = rec["metrics"]["ecb_vs_fred"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for x, v in r.items():
        py = [p for p in v["per_year"] if p["rms_ecb_daily_ret_bp"]]
        ax[0].scatter([p["rms_ecb_daily_ret_bp"] for p in py], [p["rms_resid_bp"] for p in py], s=16, color=CCY[x],
                      label=f"{x} (corr {v['corr_yearly_rms_resid_vs_vol']:.2f})")
    lim = ax[0].get_xlim()
    xx = np.linspace(0, lim[1], 20)
    ax[0].plot(xx, np.sqrt(3.75 / 24) * xx, color=PALETTE["gray"], ls="--", lw=1, label=r"uniform-variance guess $\sqrt{3.75/24}$ (assumption)")
    ax[0].set_xlabel("yearly rms of ECB close-to-close EUR/X return (bp)")
    ax[0].set_ylabel("yearly rms residual (bp)")
    ax[0].set_title("Residual scales with volatility (one point per year)", fontsize=10)
    ax[0].legend(fontsize=7)
    xs = list(r)
    w = 0.38
    ax[1].bar(np.arange(len(xs)) - w / 2, [r[x]["corr_resid_next_ecb_return"] for x in xs], w, color=PALETTE["blue"],
              label="corr(resid_t, ECB return t -> t+1)")
    ax[1].bar(np.arange(len(xs)) + w / 2, [r[x]["corr_resid_prev_ecb_return"] for x in xs], w, color=PALETTE["gray"],
              label="corr(resid_t, ECB return t-1 -> t)")
    ax[1].axhline(rec["metrics"]["timing_model_expected_corr_next"], color=PALETTE["orange"], ls="--", lw=1, label="uniform-variance guess 0.395")
    ax[1].set_xticks(range(len(xs)), xs)
    ax[1].set_title("Timing signature: residual leads the next fixing", fontsize=10)
    ax[1].set_ylim(-0.1, 0.95)
    ax[1].legend(fontsize=7, loc="upper right")
    _save(fig, rec, path)


def qft_series(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    c = np.abs(np.array(m["coef_x2_float"]))
    k = np.arange(len(c))
    ax[0].semilogy(k, c, "o-", ms=3, color=PALETTE["blue"], label=r"$|c_k|$ of $\langle x^2\rangle/G_0$")
    ax[0].set_xlabel("order k in g")
    ax[0].set_title(f"Coefficients grow factorially (|c_k+1/c_k| slope {m['abs_ratio_slope_per_order']:.2f}/order)", fontsize=9)
    ax[0].legend(fontsize=8)
    for row, col in zip([r for r in m["rows"] if r["g"] in (0.01, 0.05, 0.1, 0.3)], [PALETTE["green"], PALETTE["blue"], PALETTE["orange"], PALETTE["red"]]):
        e = np.maximum(np.array(row["abs_err"]), 1e-17)
        ax[1].semilogy(np.arange(len(e)), e, "o-", ms=3, color=col, label=f"g = {row['g']:g}")
    ax[1].set_ylim(1e-12, 1e30)
    ax[1].set_xlabel("truncation order K")
    ax[1].set_ylabel("|partial sum - exact|")
    ax[1].set_title("Asymptotic series: error falls, then diverges", fontsize=9)
    ax[1].legend(fontsize=8)
    g = np.array([r["g"] for r in m["rows"]])
    ax[2].loglog(g, [max(r["min_err"], 1e-17) for r in m["rows"]], "o-", color=PALETTE["orange"], label="best truncation (optimal order)")
    ax[2].loglog(g, [max(r["pade_abs_err"]["6/6"], 1e-17) for r in m["rows"]], "s-", color=PALETTE["green"], label="Pade [6/6]")
    ax[2].loglog(g, [max(r["pade_abs_err"]["10/10"], 1e-17) for r in m["rows"]], "^-", color=PALETTE["purple"], label="Pade [10/10]")
    ax[2].set_xlabel("coupling g = lam G0 / m")
    ax[2].set_ylabel("absolute error")
    ax[2].set_title("Best possible truncation vs Pade resummation", fontsize=9)
    ax[2].legend(fontsize=8)
    _save(fig, rec, path)


def qft_loop(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    D = np.array([r["D"] for r in m["scan"]])
    ax[0].loglog(D, [r["err_tree"] for r in m["scan"]], "o-", color=PALETTE["blue"], label=f"tree (slope {m['slope_tree_err']:.2f})")
    ax[0].loglog(D, [r["err_one_loop"] for r in m["scan"]], "s-", color=PALETTE["orange"], label=f"tree + one loop (slope {m['slope_one_loop_err']:.2f}, fit excludes smallest D)")
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("noise strength D (the 'hbar')")
    ax[0].set_ylabel("|exact - approximation|")
    ax[0].set_title(f"Loop expansion converges as D -> 0\n(m={m['m']:g}, lam={m['lam']:g}, h={m['h']:g})", fontsize=10)
    ax[0].legend(fontsize=7)
    b = m["breakdown"]["rows"]
    mm = np.array([r["m"] for r in b])
    ax[1].plot(mm, [r["exact"] for r in b], "k-o", ms=4, label="exact")
    ax[1].plot(mm, [r["tree"] for r in b], "o-", ms=4, color=PALETTE["blue"], label="tree")
    ax[1].plot(mm, [r["one_loop"] for r in b], "s-", ms=4, color=PALETTE["orange"], label="tree + one loop")
    ax[1].set_xscale("symlog", linthresh=0.01)
    ax[1].set_xlabel("mean-reversion rate m  (V'' at the tree saddle -> small)")
    ax[1].set_ylabel("mean impact <x>")
    ax[1].set_title(f"Breakdown as m -> 0 (D={m['breakdown']['D']}, h={m['breakdown']['h']})", fontsize=10)
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def qft_dynamic(rec, path):
    _style()
    m = rec["metrics"]
    s = m["show"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax[0].plot(s["t"], s["exact"], "k-", lw=1.6, label="exact (spectral)")
    ax[0].plot(s["t"], s["zeroth"], color=PALETTE["gray"], ls=":", label="tree: OU propagator")
    ax[0].plot(s["t"], s["first_order"], color=PALETTE["orange"], ls="--", label="first order (tadpole)")
    ax[0].errorbar(s["mc_t"], s["mc"], yerr=np.array(s["mc_se"]), fmt="o", ms=3, color=PALETTE["blue"],
                   label=f"Monte Carlo ({s['mc_paths']} paths, +-1 s.e.)")
    ax[0].set_xlabel("lag t")
    ax[0].set_ylabel("C(t) = <x(0) x(t)>")
    ax[0].set_title(f"Autocovariance at lam = {s['lam']:g} (m = D = 1)", fontsize=10)
    ax[0].legend(fontsize=8)
    lam = np.array([r["lam"] for r in m["scan"]])
    ax[1].loglog(lam, [r["max_err_zeroth"] for r in m["scan"]], "o-", color=PALETTE["gray"], label="tree (slope ~1)")
    ax[1].loglog(lam, [r["max_err_first"] for r in m["scan"]], "s-", color=PALETTE["orange"], label="first order (slope ~2 at small lam)")
    ax[1].set_xlabel("coupling lam")
    ax[1].set_ylabel("max over t of |C_exact - C_approx|")
    ax[1].set_title("Order-by-order check", fontsize=10)
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)
