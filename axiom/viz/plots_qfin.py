"""Figures for the qfin module.  Built ONLY from recorded benchmark JSON (p7qfin_*).  All data are SIMULATED (classical statevector / MC)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402


def qae_validation(rec, path):
    """Loading, discretisation bias vs closed-form BS, and the exact QPE output distribution."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ld = m["loading_n6"]
    S, p, f = np.array(ld["S"]), np.array(ld["p"]), np.array(ld["f"])
    ax[0].bar(S, p, width=(S[1] - S[0]) * 0.8, color=PALETTE["blue"], alpha=0.7, label="p_i (discretised lognormal)")
    ax[0].set_xlabel("terminal price S_i (64-point grid, n = 6)")
    ax[0].set_ylabel("probability")
    a2 = ax[0].twinx()
    a2.plot(S, f, color=PALETTE["orange"], lw=1.8, label="payoff f_i = (S_i-K)+/c in [0,1]")
    a2.set_ylabel("normalised payoff")
    a2.grid(False)
    a2.spines["right"].set_visible(True)
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    ax[0].set_title("Loaded state: p_i and payoff rotation")
    for w, c in zip((3.0, 4.0, 5.0), (PALETTE["gray"], PALETTE["blue"], PALETTE["green"]), strict=True):
        rows = [r for r in m["bias_table"] if r["width"] == w]
        ax[1].semilogy([r["n"] for r in rows], [max(r["rel_err"], 1e-6) for r in rows], marker="o", color=c, label=f"grid = mean +- {w:g} sd")
    ax[1].set_xlabel("qubits n for the distribution (2^n grid points)")
    ax[1].set_ylabel("|discrete price - Black-Scholes| / BS")
    ax[1].set_title("Discretisation bias floor (classical, exact)")
    ax[1].legend(fontsize=8)
    sh = m["show"]
    a_hat, P = np.array(sh["a_hat"]), np.array(sh["P"])
    order = np.argsort(a_hat)
    ax[2].vlines(a_hat[order], 0, P[order], color=PALETTE["purple"], lw=1.2)
    ax[2].axvline(sh["a_exact"], color=PALETTE["red"], ls="--", lw=1.2, label=f"exact a = {sh['a_exact']:.4f}")
    ax[2].set_xlim(0, min(1.0, 3 * sh["a_exact"] + 0.15))
    ax[2].set_xlabel("estimate a_hat = sin^2(pi y / M)")
    ax[2].set_ylabel("probability")
    ax[2].set_title(f"Canonical QAE output distribution (m = {sh['m']}, exact)")
    ax[2].legend(fontsize=8)
    _save(fig, rec, path)


def qae_scaling(rec, path):
    """Error vs oracle queries (A applications) for QAE, QPE-free ML-AE and Monte Carlo, plus resource counts."""
    _style()
    m = rec["metrics"]
    fit = m["fit"]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    c, ml, mc = m["canonical"], m["mlae"], m["mc"]
    qa = [r for r in c if r["m"] >= 3]
    x = [r["a_applications"] for r in qa]
    ax[0].loglog(x, [r["median_abs"] for r in qa], "o-", color=PALETTE["blue"], label=f"canonical QAE, median |err|  (slope {fit['qae_median_abs_vs_a_apps']:.2f})")
    ax[0].loglog(x, [r["q90_abs"] for r in qa], "s--", color=PALETTE["teal"], label=f"canonical QAE, 90th pct |err|  (slope {fit['qae_q90_vs_a_apps']:.2f})")
    ax[0].loglog(x, [r["rmse"] for r in qa], "^:", color=PALETTE["purple"], label=f"canonical QAE, RMSE (tail-dominated; slope {fit['qae_rmse_vs_a_apps']:.2f})")
    ax[0].loglog([r["a_applications"] for r in ml], [r["rmse"] for r in ml], "D-", color=PALETTE["green"],
                 label=f"ML-AE, QPE-free, RMSE (slope L>=2: {fit['mlae_rmse_vs_a_apps']:.2f})")
    ax[0].loglog([r["n"] for r in mc], [r["rmse"] for r in mc], "v-", color=PALETTE["gray"], label=f"Monte Carlo, RMSE  (slope {fit['mc_rmse_vs_n']:.2f})")
    x0 = np.array([x[0], max(r["n"] for r in mc)], float)
    ax[0].loglog(x0, qa[0]["median_abs"] * (x0 / x[0]) ** -1.0, color=PALETTE["ink"], lw=0.8, ls=":", label="slope -1 / -1/2 references")
    ax[0].loglog(x0, mc[0]["rmse"] * (x0 / mc[0]["n"]) ** -0.5, color=PALETTE["ink"], lw=0.8, ls=":")
    ax[0].axhline(m["bias_floor_a_mean"], color=PALETTE["red"], ls="--", lw=1.2, label="discretisation bias floor vs closed-form BS (a-units)")
    ax[0].set_xlabel("oracle queries: applications of A (each Grover call = 2)")
    ax[0].set_ylabel("error in amplitude a (normalised payoff units)")
    ax[0].set_title(f"Error vs queries (n = {m['n']} qubits, 3 strikes pooled); query complexity only")
    ax[0].legend(fontsize=7, loc="lower left")
    res = m["resources"]
    nn = [r["n"] for r in res]
    ax[1].semilogy(nn, [r["cx_A"] for r in res], "o-", color=PALETTE["orange"], label="CNOT per A (loading + payoff)")
    ax[1].semilogy(nn, [r["cx_Q"] for r in res], "s-", color=PALETTE["blue"], label="CNOT per Grover operator Q (excl. MCZ)")
    ax[1].semilogy(nn, [r["depth_proxy_total"] for r in res], "^-", color=PALETTE["red"], label=f"total depth proxy, canonical QAE m = {res[0]['m']}")
    ax[1].set_xlabel("distribution qubits n")
    ax[1].set_ylabel("gate count / depth proxy")
    ax[1].set_title("Resource FORMULAS (generic loading; UNVERIFIED as hardware numbers)", fontsize=9)
    ax[1].legend(fontsize=7)
    _save(fig, rec, path)


def qubo_methods(rec, path):
    """Success probability of each method vs problem size, mean over instances (error bars: min/max over instances)."""
    _style()
    m = rec["metrics"]
    rows = m["rows"]
    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    series = [("greedy_ok", "greedy forward (deterministic)", PALETTE["gray"], "o"), ("greedy_swap_ok", "greedy + 1-swap (deterministic)", PALETTE["teal"], "s"),
              ("milp_ok", "MILP (exact, McCormick)", PALETTE["green"], "D"), ("sa_penalty_success", "SA on penalty QUBO (per chain)", PALETTE["orange"], "^"),
              ("sa_swap_success", "SA, swap moves in feasible set (per chain)", PALETTE["blue"], "v"), ("sqa_success", "path-integral SQA (per chain)", PALETTE["purple"], "P")]
    for key, lab, col, mk in series:
        mean = [np.mean([float(i[key]) for i in r["instances"]]) for r in rows]
        lo = [np.min([float(i[key]) for i in r["instances"]]) for r in rows]
        hi = [np.max([float(i[key]) for i in r["instances"]]) for r in rows]
        ax[0].errorbar(ns, mean, yerr=[np.array(mean) - lo, np.array(hi) - mean], marker=mk, color=col, capsize=2, lw=1.4, label=lab)
    ax[0].plot(ns, [np.mean([i["uniform_success_feasible"] for i in r["instances"]]) for r in rows], "k:", label="uniform draw from feasible set")
    ax[0].set_ylim(-0.03, 1.05)
    ax[0].set_xticks(ns)
    ax[0].set_xlabel("assets n (K = n/2)")
    ax[0].set_ylabel("P(exact optimum found)")
    ax[0].set_title("Classical solvers: success vs n (bars: min/max)")
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    for key, lab, col in (("sa_penalty_gap_mean", "SA penalty", PALETTE["orange"]), ("sa_swap_gap_mean", "SA swap", PALETTE["blue"]),
                          ("sqa_gap_mean", "SQA", PALETTE["purple"]), ("greedy_gap", "greedy", PALETTE["gray"]), ("greedy_swap_gap", "greedy+swap", PALETTE["teal"])):
        ax[1].semilogy(ns, [max(np.mean([i[key] / i["feasible_range"] for i in r["instances"]]), 1e-6) for r in rows], "o-", color=col, label=lab)
    ax[1].set_xticks(ns)
    ax[1].set_xlabel("assets n")
    ax[1].set_ylabel("mean gap / feasible range (floor 1e-6)")
    ax[1].set_title("Solution quality gap (0 = optimal)")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def qaoa_scaling(rec, path):
    """QAOA vs p and n, XY-mixer variant, penalty sweep, gradient variance."""
    _style()
    m = rec["metrics"]
    rows = m["rows"]
    ns = sorted({r["n"] for r in rows})
    cols = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
    for k, n in enumerate(ns):
        rr = [r for r in rows if r["n"] == n]
        ps = [q["p"] for q in rr[0]["qaoa"]]
        pm = [np.mean([r["qaoa"][i]["p_opt"] for r in rr]) for i in range(len(ps))]
        px = [np.mean([r["qaoa_xy"][i]["p_opt"] for r in rr]) for i in range(len(ps))]
        ax[0, 0].semilogy(ps, pm, "o-", color=cols[k], label=f"penalty QAOA, n = {n}")
        ax[0, 0].semilogy(ps, px, "s--", color=cols[k], alpha=0.8, label=f"XY-mixer QAOA, n = {n}")
        ax[0, 0].axhline(np.mean([r["uniform_p_opt_feasible"] for r in rr]), color=cols[k], ls=":", lw=1)
    ax[0, 0].set_xlabel("QAOA depth p")
    ax[0, 0].set_ylabel("P(exact optimum) in the final state (mean over instances)")
    ax[0, 0].set_xticks(sorted({q["p"] for q in rows[0]["qaoa"]}))
    ax[0, 0].set_title("Success probability vs p (dotted: uniform draw from feasible set)")
    ax[0, 0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for k, n in enumerate(ns):
        rr = [r for r in rows if r["n"] == n]
        ps = [q["p"] for q in rr[0]["qaoa"]]
        ax[0, 1].plot(ps, [np.mean([r["qaoa"][i]["ar"] for r in rr]) for i in range(len(ps))], "o-", color=cols[k], label=f"AR over ALL 2^n states, n = {n}")
        ax[0, 1].plot(ps, [np.mean([r["qaoa"][i]["mean_feasible_ar"] for r in rr]) for i in range(len(ps))], "s--", color=cols[k], label=f"AR within feasible states, n = {n}")
    ax[0, 1].set_ylim(0.4, 1.01)
    ax[0, 1].set_xlabel("QAOA depth p")
    ax[0, 1].set_ylabel("approximation ratio (1 = optimal)")
    ax[0, 1].set_xticks(ps)
    ax[0, 1].set_title("Penalty QAOA: AR over the whole space flatters; feasible-restricted AR is the honest one")
    ax[0, 1].title.set_fontsize(8.5)
    ax[0, 1].legend(fontsize=7, loc="center", bbox_to_anchor=(0.5, 0.5), ncol=2)
    sw = m["penalty_sweep"]
    ax[1, 0].loglog([s["mult"] for s in sw], [s["mean_p_opt"] for s in sw], "o-", color=PALETTE["blue"], label="P(optimum)")
    ax[1, 0].loglog([s["mult"] for s in sw], [s["mean_p_feas"] for s in sw], "s-", color=PALETTE["orange"], label="P(feasible)")
    ax[1, 0].set_xlabel(f"penalty multiple of the exactness bound (n = {sw[0]['n']}, p = {sw[0]['p']})")
    ax[1, 0].set_ylabel("probability in the QAOA final state")
    ax[1, 0].set_title("Penalty strength sweep")
    ax[1, 0].legend(fontsize=8)
    gv = m["grad_var"]
    ax[1, 1].semilogy([g["n"] for g in gv], [g["var_grad_gamma1"] for g in gv], "o-", color=PALETTE["purple"])
    ax[1, 1].set_xlabel("qubits n")
    ax[1, 1].set_ylabel("Var[ d<C>/d gamma_1 ] over random angles")
    ax[1, 1].set_title(f"Gradient variance (p = 3); log-slope {m['grad_var_log_slope_per_qubit']:.2f} per qubit")
    _save(fig, rec, path)
