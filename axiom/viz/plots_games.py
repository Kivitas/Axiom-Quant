"""Figures for the games module.  Built ONLY from recorded benchmark JSON (p7games_*).  All data are simulated."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

P = PALETTE


def replicator(rec, path):
    """Hawk-Dove convergence to the ESS V/C, RPS closed orbit (+ conserved product), Nash cross-check counts."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    hd = m["replicator"]["hawk_dove"]
    cols = [P["blue"], P["orange"], P["green"], P["purple"]]
    for c, r in zip(cols, hd["runs"], strict=False):
        ax[0].plot(r["t"], r["x_hawk"], color=c, lw=1.5, label=f"x0 = {r['x0']}")
    ax[0].axhline(hd["ess"], color=P["red"], ls="--", lw=1, label=f"ESS V/C = {hd['ess']:.3f}")
    ax[0].set_xlim(0, 20)
    ax[0].set_xlabel("time")
    ax[0].set_ylabel("share of Hawks")
    ax[0].set_title("Hawk-Dove: replicator flow")
    ax[0].legend(fontsize=7)
    rps = m["replicator"]["rps"]
    X = np.array(rps["x"])
    ax[1].plot(X[:, 0], X[:, 1], color=P["teal"], lw=1.0)
    ax[1].plot([1 / 3], [1 / 3], "o", color=P["red"], label="Nash (1/3,1/3,1/3)")
    ax[1].set_xlabel("x_rock")
    ax[1].set_ylabel("x_paper")
    ax[1].set_title(f"RPS: closed orbit; max |x1x2x3 - const| = {rps['product_max_dev']:.1e}", fontsize=9)
    ax[1].legend(fontsize=7)
    rows = m["named"]
    names = [r["game"].replace("_", "\n") for r in rows]
    x = np.arange(len(rows))
    ax[2].bar(x - 0.2, [r["se_found"] / r["n_known"] for r in rows], 0.38, color=P["blue"], label="support enumeration")
    ax[2].bar(x + 0.2, [r["lh_distinct_found"] / r["n_known"] for r in rows], 0.38, color=P["orange"], label="Lemke-Howson (all labels)")
    for xi, r in zip(x, rows, strict=False):
        ax[2].text(xi, 1.03, f"{r['se_found']}/{r['n_known']}", ha="center", fontsize=7)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(names, fontsize=6)
    ax[2].set_ylim(0, 1.35)
    ax[2].set_ylabel("fraction of hand-derived equilibria found")
    rd = m["random"]
    ax[2].set_title(f"Nash: LH vs SE, {rd['lh_runs']} random-game runs, {rd['lh_not_in_se_or_not_nash']} mismatches", fontsize=8)
    ax[2].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.93))
    _save(fig, rec, path)


def kyle(rec, path):
    _style()
    k = rec["metrics"]["kyle"]
    cf, s = k["closed_form"], k["sim"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    v, y = np.array(k["scatter"]["v"]), np.array(k["scatter"]["y"])
    ax[0].scatter(y, v, s=4, alpha=0.35, color=P["gray"])
    yy = np.linspace(y.min(), y.max(), 50)
    ax[0].plot(yy, cf["lam"] * yy, color=P["red"], lw=2, label=f"closed form E[v-p0|y] = lam y, lam = {cf['lam']:.3f}")
    ax[0].plot(yy, s["lam_hat"] * yy, color=P["blue"], lw=1.2, ls="--", label=f"OLS on {k['n']:,} auctions: {s['lam_hat']:.4f}")
    ax[0].set_xlabel("order flow y = x + u")
    ax[0].set_ylabel("v - p0")
    ax[0].set_title("Kyle: price-impact slope (1500 of the draws shown)", fontsize=9)
    ax[0].legend(fontsize=7)
    bg, pg = np.array(s["beta_grid"]), np.array(s["profit_grid"])
    ax[1].plot(bg, pg, color=P["blue"], lw=1.5, label="simulated informed profit")
    ax[1].axvline(cf["beta"], color=P["red"], ls="--", label=f"closed-form beta = {cf['beta']:.3f}")
    ax[1].axvline(s["beta_best_response"], color=P["green"], ls=":", label=f"grid argmax = {s['beta_best_response']:.3f}")
    ax[1].set_xlabel("informed trading intensity beta (market maker's lam fixed)")
    ax[1].set_ylabel("mean profit")
    ax[1].set_title("Informed best response", fontsize=9)
    ax[1].legend(fontsize=7)
    g = k["grid"]
    ax[2].errorbar([r["lam"] for r in g], [r["lam_hat"] for r in g], yerr=[2 * r["lam_se"] for r in g], fmt="o", color=P["blue"], ms=4, label="+-2 s.e.")
    lim = [0, max(r["lam"] for r in g) * 1.05]
    ax[2].plot(lim, lim, color=P["red"], lw=1)
    ax[2].set_xlabel("closed-form lam = sqrt(S0)/(2 su)")
    ax[2].set_ylabel("measured lam (OLS)")
    ax[2].set_title(f"{len(g)} random (S0, su) settings", fontsize=9)
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def glosten_milgrom(rec, path):
    _style()
    g = rec["metrics"]["gm"]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    t = np.arange(len(g["sequence"]["belief_path_high"]))
    ax[0].plot(t, g["sequence"]["belief_path_high"], color=P["green"], label="true value = high")
    ax[0].plot(t, g["sequence"]["belief_path_low"], color=P["red"], label="true value = low")
    ax[0].set_xlabel("trades")
    ax[0].set_ylabel("mean posterior P(V = high)")
    ax[0].set_title(f"Learning from order flow (mu = {g['mu']}, prior {g['theta0']})", fontsize=9)
    ax[0].legend(fontsize=7)
    cs = g["cases"]
    lab = [f"th={c['theta']}\nmu={c['mu']}" for c in cs]
    x = np.arange(len(cs))
    ax[1].bar(x, [c["ask"] - g["v_low"] for c in cs], 0.5, bottom=g["v_low"], color=P["orange"], alpha=0.8, label="ask - V_low")
    ax[1].bar(x, [c["bid"] - g["v_low"] for c in cs], 0.5, bottom=g["v_low"], color=P["blue"], alpha=0.8, label="bid - V_low")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(lab, fontsize=7)
    ax[1].set_ylim(g["v_low"], g["v_high"])
    ax[1].set_ylabel("quote")
    ax[1].set_title("Bayes quotes (first trade)", fontsize=9)
    ax[1].legend(fontsize=7, loc="upper left")
    xx = np.arange(2 * len(cs))
    vals = [v for c in cs for v in (c["mm_profit_on_buys"], c["mm_profit_on_sells"])]
    errs = [2 * v for c in cs for v in (c["mm_profit_on_buys_se"], c["mm_profit_on_sells_se"])]
    ax[2].errorbar(xx, vals, yerr=errs, fmt="o", color=P["purple"], ms=4)
    ax[2].axhline(0, color=P["red"], lw=1)
    ax[2].set_xticks(xx)
    ax[2].set_xticklabels([f"{c['theta']}/{c['mu']}\n{s}" for c in cs for s in ("buy", "sell")], fontsize=6)
    ax[2].set_ylabel("market-maker profit per unit (+-2 s.e.)")
    ax[2].set_title("Zero expected profit, simulated", fontsize=9)
    _save(fig, rec, path)


def auctions(rec, path):
    _style()
    a = rec["metrics"]["auctions"]
    rows = a["rows"]
    n = np.array([r["n_bidders"] for r in rows])
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    nn = np.linspace(2, max(n), 100)
    ax[0].plot(nn, (nn - 1) / (nn + 1), color=P["gray"], lw=1.5, label="(n-1)/(n+1) (risk-neutral, all formats)")
    for kind, c, mk in (("second", P["blue"], "o"), ("first", P["orange"], "s"), ("all_pay", P["green"], "^")):
        ax[0].errorbar(n, [r[kind]["mean"] for r in rows], yerr=[2 * r[kind]["se"] for r in rows], fmt=mk, color=c, ms=5, label=f"{kind} (simulated)")
    ax[0].set_xlabel("bidders n")
    ax[0].set_ylabel("expected revenue")
    ax[0].set_title("Revenue equivalence (risk neutral)", fontsize=9)
    ax[0].legend(fontsize=7)
    sp = np.array([r["second"]["mean"] for r in rows])
    fp = np.array([r["first_rho_0.5"]["mean"] for r in rows])
    ax[1].plot(n, sp, "o-", color=P["blue"], label="second price")
    ax[1].plot(n, fp, "s-", color=P["orange"], label="first price, CRRA rho = 0.5")
    ax[1].plot(n, [r["first_rho_0.5"]["closed_form"] for r in rows], "k:", lw=1, label="closed form (first, rho=0.5)")
    ax[1].set_xlabel("bidders n")
    ax[1].set_ylabel("expected revenue")
    ax[1].set_title("Equivalence fails under risk aversion", fontsize=9)
    ax[1].legend(fontsize=7)
    br = a["best_response"]
    labels = ["first price\nrho=1", "first price\nrho=0.5", "second price"]
    eq = [br["first_price"]["equilibrium_bid"], br["first_price_rho_0.5"]["equilibrium_bid"], 0.8]
    am = [br["first_price"]["argmax_bid"], br["first_price_rho_0.5"]["argmax_bid"], br["second_price"]["argmax_bid"]]
    x = np.arange(3)
    ax[2].bar(x - 0.2, eq, 0.38, color=P["gray"], label="equilibrium bid")
    ax[2].bar(x + 0.2, am, 0.38, color=P["teal"], label="simulated best response")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(labels, fontsize=8)
    ax[2].set_ylabel("bid of a bidder with value 0.8 (n = 4)")
    ax[2].set_title("Best-response check by simulation", fontsize=9)
    ax[2].legend(fontsize=7)
    _save(fig, rec, path)


def abm(rec, path):
    _style()
    cfgs = rec["metrics"]["configs"]
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 7.0))
    cols = [P["gray"], P["blue"], P["orange"]]
    for c, col in zip(cfgs, cols, strict=False):
        sp = c["sample_path"]
        t = np.arange(len(sp["mid"])) * sp["step"]
        ax[0, 0].plot(t, np.array(sp["mid"]) - sp["mid"][0], color=col, lw=0.9, label=f"mid, {c['label']}")
    ax[0, 0].plot(t, np.array(cfgs[0]["sample_path"]["fund"]) - cfgs[0]["sample_path"]["fund"][0], color=P["red"], lw=1.2, ls="--", label="fundamental (same seed)")
    ax[0, 0].set_xlabel("event")
    ax[0, 0].set_ylabel("ticks from start")
    ax[0, 0].set_title("Mid-quote vs fundamental (seed 0)", fontsize=9)
    ax[0, 0].legend(fontsize=6)
    lags = np.arange(1, len(cfgs[0]["stats"]["acf_ret"]) + 1)
    w = 0.27
    for i, (c, col) in enumerate(zip(cfgs, cols, strict=False)):
        ax[0, 1].bar(lags + (i - 1) * w, c["stats"]["acf_ret"], w, yerr=2 * np.array(c["stats"]["acf_ret_se"]), color=col, label=c["label"])
        ax[0, 2].bar(lags + (i - 1) * w, c["stats"]["acf_abs_ret"], w, yerr=2 * np.array(c["stats"]["acf_abs_ret_se"]), color=col, label=c["label"])
    ax[0, 1].set_title("ACF of block returns (mean over seeds, +-2 s.e. across seeds)", fontsize=8)
    ax[0, 2].set_title("ACF of |block returns|", fontsize=9)
    for a_ in (ax[0, 1], ax[0, 2]):
        a_.set_xlabel("lag (blocks of 50 events)")
        a_.axhline(0, color=P["ink"], lw=0.6)
    ax[0, 1].legend(fontsize=7)
    labs = [c["label"] for c in cfgs]
    x = np.arange(len(cfgs))
    for a_, key, ttl in ((ax[1, 0], "rmse_mid_vs_fund", "RMSE(mid - fundamental), ticks"), (ax[1, 1], "excess_kurtosis", "excess kurtosis of block returns"),
                         (ax[1, 2], "corr_dmid_dfund_blocks", "corr of block changes in mid and fundamental")):
        a_.bar(x, [c["stats"][key][0] for c in cfgs], 0.55, yerr=[2 * c["stats"][key][1] for c in cfgs], color=cols)
        a_.set_xticks(x)
        a_.set_xticklabels(labs, fontsize=7)
        a_.set_title(ttl, fontsize=9)
    ax[1, 1].axhline(0, color=P["ink"], lw=0.6)
    _save(fig, rec, path)


def ewl(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(12.8, 4.0))
    th, ph = np.array(m["heatmap"]["theta"]), np.array(m["heatmap"]["phi"])
    for key, a_ in (("pi/2", ax[0]),):
        Z = np.array(m["heatmap"]["payoff"][key])
        im = a_.imshow(Z, origin="lower", aspect="auto", extent=[ph[0], ph[-1], th[0], th[-1]], cmap="viridis", vmin=0, vmax=5)
        a_.plot([np.pi / 2], [0], "o", color="white", mec="k", ms=8)
        a_.annotate("Q", (np.pi / 2, 0), (np.pi / 2 - 0.3, 0.45), color="white", fontsize=9, fontweight="bold")
        a_.set_xlabel("phi_A")
        a_.set_ylabel("theta_A")
        a_.set_title("Alice's payoff vs Bob = Q, gamma = pi/2", fontsize=9)
        fig.colorbar(im, ax=a_, fraction=0.046)
    g = np.array(m["gamma"])
    ax[1].plot(g, m["qq_payoff_vs_gamma"], color=P["blue"], lw=2, label="payoff of Q x Q")
    ax[1].plot(g, m["best_deviation_vs_q"], color=P["orange"], lw=2, label="best deviation vs Q (grid)")
    ax[1].axvline(m["gamma_threshold_numeric"], color=P["red"], ls="--", label=f"threshold {m['gamma_threshold_numeric']:.4f}\n= arcsin sqrt(2/5) = {m['gamma_threshold_formula_arcsin_sqrt_2_over_5']:.4f}")
    ax[1].set_xlabel("entanglement gamma")
    ax[1].set_ylabel("payoff")
    ax[1].set_title("Q x Q is a Nash equilibrium iff deviation <= 3", fontsize=9)
    ax[1].legend(fontsize=7)
    tab = m["payoff_table"]
    labels = ["CC", "CD", "DC", "DD", "QQ", "DQ", "QC"]
    x = np.arange(len(labels))
    ax[2].bar(x - 0.2, [tab["0"][k][0] for k in labels], 0.38, color=P["gray"], label="Alice, gamma = 0")
    ax[2].bar(x + 0.2, [tab["pi/2"][k][0] for k in labels], 0.38, color=P["teal"], label="Alice, gamma = pi/2")
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(labels)
    ax[2].set_ylabel("Alice's payoff (first letter = Alice)")
    ax[2].set_title(f"Payoffs; gamma=0 reproduces the classical PD\n(max err {m['classical_limit_max_err']:.1e}); SU(2) best reply to Q = {m['su2_best_payoff_vs_Q']:.2f}", fontsize=8)
    ax[2].set_ylim(0, 6.3)
    ax[2].legend(fontsize=7, loc="upper center", ncol=2)
    _save(fig, rec, path)


def cognition(rec, path):
    _style()
    m = rec["metrics"]
    sel = m["selection"]
    gens = list(dict.fromkeys(r["generator"] for r in sel))
    models = m["models"]
    mcol = {"noorder": P["gray"], "quantum": P["purple"], "anchor": P["orange"]}
    ncol = 4
    nblk = int(np.ceil(len(gens) / ncol))
    fig, ax = plt.subplots(2 * nblk, ncol, figsize=(12.5, 3.3 * nblk * 2 / 1.6), squeeze=False)
    for a_ in ax.ravel():
        a_.set_visible(False)
    for j, gname in enumerate(gens):
        blk, c = divmod(j, ncol)
        ab, aq = ax[2 * blk, c], ax[2 * blk + 1, c]
        ab.set_visible(True)
        aq.set_visible(True)
        rows = sorted((r for r in sel if r["generator"] == gname), key=lambda r: r["N_per_cell"])
        x = np.arange(len(rows))
        bottom = np.zeros(len(rows))
        for mod in models:
            h = np.array([r["bic_choice"][mod] / r["reps"] for r in rows])
            ab.bar(x, h, 0.7, bottom=bottom, color=mcol[mod], label=mod)
            bottom += h
        ab.set_xticks(x)
        ab.set_xticklabels([r["N_per_cell"] for r in rows], fontsize=7)
        ab.set_title(gname.replace("_", " "), fontsize=9)
        ab.set_ylim(0, 1)
        aq.plot(x, [r["qq_pooled_z_reject_frac"] for r in rows], "o-", color=P["blue"], label="pooled QQ z-test")
        aq.plot(x, [r["qq_chi2_reject_frac"] for r in rows], "s--", color=P["teal"], label="per-pair chi2 QQ test")
        aq.axhline(0.05, color=P["red"], lw=0.8, ls=":")
        aq.set_xticks(x)
        aq.set_xticklabels([r["N_per_cell"] for r in rows], fontsize=7)
        aq.set_xlabel("respondents per cell", fontsize=8)
        aq.set_ylim(0, 1.05)
        aq.set_title(f"order-effect TV ~ {np.mean([r['mean_order_effect_tv'] for r in rows]):.3f}", fontsize=8)
        if c == 0:
            ab.set_ylabel("share BIC picks", fontsize=8)
            aq.set_ylabel("QQ reject rate (5%)", fontsize=8)
    h1, l1 = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="center", ncol=1, fontsize=9, bbox_to_anchor=(0.875, 0.30))
    _save(fig, rec, path)
