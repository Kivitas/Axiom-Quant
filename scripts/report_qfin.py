"""Report section for the qfin module (QAE call pricing, QUBO portfolio / QAOA).  Every number is read from recorded JSON runs (all SIMULATED)."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_qfin as pq


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    val, sc, qb, qa = (load_run(n) for n in ("p7qfin_qae_validation", "p7qfin_qae_scaling", "p7qfin_qubo_baselines", "p7qfin_qaoa"))
    pq.qae_validation(val, fig_dir / "qfin_qae_validation.png")
    pq.qae_scaling(sc, fig_dir / "qfin_qae_scaling.png")
    pq.qubo_methods(qb, fig_dir / "qfin_qubo_methods.png")
    pq.qaoa_scaling(qa, fig_dir / "qfin_qaoa_scaling.png")

    L: list[str] = []
    w = L.append
    w("## Quantum finance (simulated): amplitude estimation for call pricing and QUBO portfolio selection\n")
    w("> Everything here is a CLASSICAL SIMULATION (numpy statevectors, path-integral Monte Carlo) on SIMULATED data. No quantum hardware, no noise model, "
      "no wall-clock claim. Quantum-vs-classical comparisons are in oracle-query counts only. Records: "
      + ", ".join(f"`{r['name']}` `{r['run_id']}`" for r in (val, sc, qb, qa)) + ".\n")

    # ---------------------------------------------------------------- QAE validation
    vm = val["metrics"]
    w("### 1. Amplitude estimation of a European call (lognormal loading)\n")
    w(f"Black-Scholes parameters {vm['params']}; closed-form price {vm['bs_price']:.6f}. State preparation loads a discretised lognormal on n qubits and "
      "rotates an ancilla by the normalised payoff; the price is e^{-rT} c a, with a the ancilla-1 probability. Grover operator Q = (2|psi><psi| - I) S_chi.\n")
    w("![QAE validation](figures/qfin_qae_validation.png)\n")
    w("**Oracle checks (exact, small n):**\n")
    w("| n | norm err | A unitary err | Q (dense -A S0 A^T Schi) vs reflection | P_good(Q^k) vs sin^2((2k+1) theta), k<=12 | eigenphases +-2 theta found |\n|---|---|---|---|---|---|")
    for c in vm["checks"]:
        w(f"| {c['n']} | {c['norm_err']:.1e} | {c['A_unitary_err']:.1e} | {c['Q_matrix_vs_reflection_err']:.1e} | {c['good_prob_vs_sin2_err']:.1e} | {c['eigenphases_pm_2theta_found']} |")
    w("\n**Discretisation bias vs closed form** (classical, exact; this is a floor on the total error whatever the amplitude estimator does):\n")
    w("| grid half-width (sd) | n | discrete price | |error| | relative |\n|---|---|---|---|---|")
    for r in vm["bias_table"]:
        if r["n"] in (3, 6, 8, 10):
            w(f"| {r['width']:g} | {r['n']} | {r['price_disc']:.5f} | {r['abs_err']:.4f} | {r['rel_err']:.2%} |")
    w("\n**Canonical QAE (QPE with m evaluation qubits), exact output distribution, n = 6:**\n")
    w("| m | Grover calls M-1 | median abs err (a) | 90th pct | RMSE | P(|err| <= 2 pi sqrt(a(1-a))/M + pi^2/M^2) | modal price |\n|---|---|---|---|---|---|---|")
    for c in vm["canonical"]:
        w(f"| {c['m']} | {c['M'] - 1} | {c['median_abs']:.2e} | {c['q90_abs']:.2e} | {c['rmse']:.2e} | {c['p_within_bound']:.3f} | {c['mode_price']:.4f} |")
    w(f"\nThe Brassard et al. guarantee is probability >= 8/pi^2 = {vm['threshold']:.4f}; the smallest value observed is {vm['min_bound_prob']:.4f} "
      "(the bound is a mathematical result, here verified numerically; its citation is UNVERIFIED from memory).\n")

    # ---------------------------------------------------------------- QAE scaling
    sm = sc["metrics"]
    f = sm["fit"]
    w("#### Error vs number of oracle calls\n")
    w(f"n = {sm['n']} distribution qubits, strikes {sm['strikes']} pooled, ML-AE with {sc['config']['mlae_n_shot']} shots per Grover power (k = 0,1,2,4,...), "
      "Monte Carlo samples the same discrete distribution. The x-axis counts applications of the oracle A (a Grover call costs 2; a Monte Carlo sample costs 1).\n")
    w("![QAE scaling](figures/qfin_qae_scaling.png)\n")
    w("| estimator | measured log-log slope of error vs queries |\n|---|---|")
    for k, lab in (("qae_median_abs_vs_a_apps", "canonical QAE, median |error|"), ("qae_q90_vs_a_apps", "canonical QAE, 90th percentile"),
                   ("qae_mean_abs_vs_a_apps", "canonical QAE, mean |error|"), ("qae_rmse_vs_a_apps", "canonical QAE, RMSE (heavy QPE tails)"),
                   ("mlae_rmse_vs_a_apps", "ML-AE (QPE-free), RMSE, L >= 2"), ("mc_rmse_vs_n", "Monte Carlo, RMSE")):
        w(f"| {lab} | {f[k]:.2f} |")
    w(f"\nIdeal exponents are -1 (QAE) and -1/2 (Monte Carlo). The canonical-QAE RMSE decays more slowly than the quantile errors because the QPE output has "
      f"1/k^2 tails; the quantile errors are the meaningful accuracy measure. Discretisation bias floor in amplitude units (mean over strikes): {sm['bias_floor_a_mean']:.2e}; "
      "estimation errors below it buy nothing against the closed-form price.\n")
    w("Queries needed for a target amplitude error, from the fitted power laws (extrapolated beyond the measured range "
      f"{sm['measured_range_a_apps'][0]}-{sm['measured_range_a_apps'][1]} queries for QAE; treat as indicative only):\n")
    w("| target error (a) | QAE (median) | ML-AE | Monte Carlo |\n|---|---|---|---|")
    for r in sm["queries_needed"]:
        w(f"| {r['eps_a']:.0e} | {r['qae_median']:.3g} | {r['mlae']:.3g} | {r['mc']:.3g} |")
    r0 = sm["resources"][min(len(sm["resources"]) - 1, 3)]
    w(f"\n**Resources (formulas, not transpiled; UNVERIFIED as hardware numbers).** Generic loading of 2^n points costs about 2^(n+1) CNOT per A "
      f"(n = {r0['n']}: {r0['cx_A']} CNOT per A, {r0['cx_Q']} per Q plus a multi-controlled Z, {r0['total_qubits']} qubits at m = {r0['m']}, depth proxy "
      f"{r0['depth_proxy_total']:.2e}). The loading cost grows as 2^n, i.e. with grid resolution, which eats the query saving at fixed accuracy; "
      "structured/approximate loadings and the payoff comparator can be cheaper (literature claims not checked here).\n")
    w("**What the speedup is, and is not.** The scaling gain (error ~ 1/queries vs 1/sqrt(samples)) is in oracle-query complexity only. It ignores the cost of "
      "state preparation and loading, gate noise (errors accumulate with Grover depth, and the deepest circuits are exactly the ones that give the gain), and error "
      "correction overhead. It says nothing about wall-clock time, and no classical simulation here can show it. A single-asset European call is also solved "
      "exactly by Black-Scholes at zero cost; the only use case is a payoff with no closed form, where classical QMC/variance reduction is the real competitor "
      "(Phase 1 shows QMC rates better than 1/2 on smooth payoffs).\n")

    # ---------------------------------------------------------------- QUBO
    bm = qb["metrics"]
    w("### 2. Cardinality-constrained portfolio selection as a QUBO\n")
    w("Simulated universe with factor-model covariance and drawn expected returns (known by construction, not market data). Equal-weight portfolios of exactly K = n/2 assets, "
      "objective lam w'Sigma w - mu'w, penalty P(sum x - K)^2 with P = 1.05 * max_i B_i, where B_i bounds the change of the objective from flipping asset i; "
      "this makes every QUBO minimiser feasible (proved in the module docstring, verified by brute force on every instance below: "
      f"{all(i['qubo_opt_is_feasible_opt'] for r in bm['rows'] for i in r['instances'])}). Exact optimum by enumeration (n <= 20 supported) and by an exact MILP "
      "(McCormick linearisation, scipy/HiGHS), which agreed on "
      f"{sum(i['milp_ok'] for r in bm['rows'] for i in r['instances'])}/{sum(len(r['instances']) for r in bm['rows'])} instances. "
      f"Family: {bm['family']}.\n")
    w("![QUBO methods](figures/qfin_qubo_methods.png)\n")
    w("| n | instances | greedy optimal | greedy+swap optimal | MILP time (s) | SA penalty success/chain | SA swap success/chain | SQA success/chain | uniform-feasible |\n|---|---|---|---|---|---|---|---|---|")
    for r in bm["rows"]:
        I = r["instances"]  # noqa: E741

        def mean(k, I=I):  # noqa: E741
            return np.mean([float(i[k]) for i in I])

        w(f"| {r['n']} | {len(I)} | {mean('greedy_ok'):.2f} | {mean('greedy_swap_ok'):.2f} | {mean('milp_seconds'):.3f} | {mean('sa_penalty_success'):.2f} | "
          f"{mean('sa_swap_success'):.2f} | {mean('sqa_success'):.2f} | {mean('uniform_success_feasible'):.1e} |")
    c1, c2, c3 = bm["sa_penalty_cfg"], bm["sa_swap_cfg"], bm["sqa_cfg"]
    w(f"\nBudgets per chain (flip attempts): penalty SA {c1['sweeps']} sweeps x n; swap SA {c2['sweeps']} sweeps x n; SQA {c3['sweeps']} sweeps x n x {c3['replicas']} replicas. "
      "The comparison is by method, not by equal compute; SQA's per-chain cost is larger by the replica count. At these sizes the exact MILP and exhaustive enumeration "
      "are essentially instantaneous, so they (together with the swap annealer and greedy+swap) are the strongest classical baselines, and nothing quantum-inspired is needed.\n")

    # ---------------------------------------------------------------- QAOA
    am = qa["metrics"]
    rows = am["rows"]
    pmax = max(q["p"] for q in rows[0]["qaoa"])
    ns = sorted({r["n"] for r in rows})
    w("#### QAOA (statevector) and a constraint-preserving variant\n")
    w(f"QAOA depth p = 1..{pmax}, cost standardised, {am['cfg']['restarts_random']} random restarts plus an INTERP start, COBYLA (maxiter {am['cfg']['maxiter_cobyla']}); "
      "the reported run is the lowest-energy restart. Also reported: an XY-mixer QAOA that starts in the Dicke state and conserves Hamming weight (no penalty). "
      "Approximation ratio AR = (E_worst - <E>)/(E_worst - E_opt).\n")
    w("![QAOA scaling](figures/qfin_qaoa_scaling.png)\n")
    w("| n | p | P(opt), penalty QAOA | P(feasible) | AR all states | AR feasible only | mass in best 1% of feasible | best-of-1000-shots gap (rel.) | uniform P(opt) over feasible | uniform AR feasible | uniform best-of-1000 gap (rel.) | P(opt), XY-QAOA | objective evals |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in ns:
        rr = [r for r in rows if r["n"] == n]
        for i in range(pmax):
            def m(k, rr=rr, i=i):
                vals = [r["qaoa"][i][k] for r in rr if r["qaoa"][i][k] is not None]
                return float(np.mean(vals)) if vals else None
            w(f"| {n} | {i + 1} | {m('p_opt'):.2e} | {m('p_feas'):.2f} | {m('ar'):.3f} | {m('mean_feasible_ar'):.3f} | {m('mass_top1pct_feasible'):.3f} | "
              f"{_f(m('best_of_1000_shots_gap_rel'), 2)} | {np.mean([r['uniform_p_opt_feasible'] for r in rr]):.1e} | "
              f"{np.mean([r['uniform_feasible_ar'] for r in rr]):.3f} | {np.mean([r['uniform_best_of_1000_gap_rel'] for r in rr]):.2g} | "
              f"{np.mean([r['qaoa_xy'][i]['p_opt'] for r in rr]):.2e} | {int(m('evals'))} |")
    top = [(np.mean([r["qaoa"][-1]["p_opt"] for r in rows if r["n"] == n]), np.mean([r["uniform_p_opt_feasible"] for r in rows if r["n"] == n]),
            np.mean([r["qaoa_xy"][-1]["p_opt"] for r in rows if r["n"] == n])) for n in ns]
    w("\n**Penalty sweep** (n = {n}, p = {p}): ".format(**am["penalty_sweep"][0]) + "; ".join(
        f"x{s['mult']:g}: P(opt) {s['mean_p_opt']:.1e}, P(feasible) {s['mean_p_feas']:.2f}" for s in am["penalty_sweep"]) + ".\n")
    w("**Gradient variance** of <C> w.r.t. gamma_1 at random angles (p = 3): " + ", ".join(f"n = {g['n']}: {g['var_grad_gamma1']:.2e}" for g in am["grad_var"])
      + f"; fitted log-slope {am['grad_var_log_slope_per_qubit']:.2f} per qubit over n = {am['grad_var'][0]['n']}-{am['grad_var'][-1]['n']}. "
      + ("The variance does not shrink with n here, so no barren plateau is observed in this range and the poor success is NOT explained by vanishing gradients "
         "(a range this small cannot rule one out at larger n). " if am['grad_var_log_slope_per_qubit'] >= 0 else
         "The variance shrinks with n (barren-plateau-like), over a range too small to extrapolate. ") + "\n")
    non_mono = sum(1 for r in rows for k in ("qaoa", "qaoa_xy") if any(r[k][i + 1]["p_opt"] < r[k][i]["p_opt"] for i in range(len(r[k]) - 1)))
    w(f"P(opt) fell when p increased in {non_mono} of {2 * len(rows)} (instance, variant) runs, although a deeper QAOA can in principle reproduce a shallower one: "
      "this is the optimiser (capped COBYLA budget, non-convex landscape, selection by energy rather than by P(opt)), not the ansatz.\n")

    w("#### Where it does not work, and limits\n")
    w("Measured at the deepest p tested: " + "; ".join(
        f"n = {n}: penalty-QAOA P(opt) {t[0]:.1e} vs {t[1]:.1e} for a uniform draw from the feasible set (x{t[0] / t[1]:.2g}), XY-QAOA {t[2]:.1e} (x{t[2] / t[1]:.2g})"
        for n, t in zip(ns, top, strict=True)) + ". "
      "Penalty-encoded QAOA does not find the optimum with useful probability: the whole-space approximation ratio is inflated by the huge penalty energies of infeasible states "
      "(compare the 'AR all states' and 'AR feasible only' columns), and sampling-based selection must discard infeasible shots. Success probability is read from the "
      "exact statevector; on a device it would have to be estimated from shots, and the angle optimisation itself costs the evaluations listed (each one is many shots on hardware). "
      "The penalty multiple trades constraint satisfaction against landscape ruggedness (sweep above). Whether p-scaling eventually helps cannot be read from p <= "
      f"{pmax} at n <= {max(ns)}: these instances are tiny (exact enumeration and the MILP always succeed; swap-SA succeeds per chain at the rates in the table above; best-of-1000 shots covers a large part of the whole feasible space, so compare that column with its uniform-sampling baseline), and a handful of instances with few restarts and a capped COBYLA budget "
      "is not a convergence study. No quantum advantage is shown or implied. "
      "Penalty-SA success per chain falls with n while the swap annealer (which respects the constraint) does not; this is consistent with the penalty barrier (a single flip leaves "
      "the feasible set at cost ~P, so cold chains freeze), a mechanism I did not isolate separately beyond a few informal temperature trials.\n")
    w("UNVERIFIED (not checked here): literature gate counts/depths for loading, QAOA performance claims on larger instances, and any hardware-noise tolerance statements.\n")
    return L
