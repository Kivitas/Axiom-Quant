"""Phase 7 / qfin: quantum amplitude estimation for call pricing and QUBO / QAOA portfolio selection, all CLASSICALLY SIMULATED.

Records (all synthetic=True; statevector / path-integral simulations on simulated data, NO quantum hardware, NO wall-clock quantum claims):
  p7qfin_qae_validation - oracle checks (norm, Grover = 2-D rotation, dense-A cross-check, eigenphases), discretisation bias vs closed-form
                          Black-Scholes, canonical QAE output distribution vs the Brassard et al. bound.
  p7qfin_qae_scaling    - estimation error vs oracle queries: canonical QAE, QPE-free maximum-likelihood AE, plain Monte Carlo; fitted exponents;
                          resource counts.  Query complexity ONLY (ignores state-preparation cost, noise, loading cost).
  p7qfin_qubo_baselines - cardinality-constrained portfolio QUBO: exact brute force + MILP, greedy, greedy+swap, penalty-SA, swap-SA, path-integral SQA.
  p7qfin_qaoa           - QAOA p=1..4 (statevector, scipy optimiser, restarts), constraint-preserving XY-QAOA, penalty sweep, gradient variance.
Usage: PYTHONPATH=. python benchmarks/phase7_qfin.py [--quick]
"""

from __future__ import annotations

import argparse
import time
from math import comb, exp

import numpy as np

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.quantum import qfin as Q
from axiom.quantum import qfin_qubo as U

PROV = dict(synthetic=True, source="AXIOM simulators (numpy/scipy statevector + path-integral MC); no market data, no quantum hardware")
WIDTH = 4.0


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# ====================================================================================================== QAE
def qae_validation(quick: bool, t0: float) -> dict:
    p = Q.BSParams()
    bs = Q.bs_call(p)
    # --- oracle checks at small n
    checks = []
    for n in (2, 3, 4):
        L = Q.load_call(p, n, WIDTH)
        A = Q.dense_A(L.psi)
        e0 = np.zeros(L.psi.size)
        e0[0] = 1.0
        S0 = np.eye(L.psi.size) - 2 * np.outer(e0, e0)
        Schi = np.diag(np.where(np.arange(L.psi.size) % 2 == 1, -1.0, 1.0))
        Qd = -A @ S0 @ A.T @ Schi
        v = np.random.default_rng(n).normal(size=L.psi.size)
        ph = np.angle(np.linalg.eigvals(Qd))
        th = L.theta
        sub = sorted(ph[np.abs(np.abs(ph) - 2 * th) < 1e-8])
        pk = Q.good_prob_sequence(L, 12)
        checks.append({"n": n, "norm_err": abs(np.linalg.norm(L.psi) - 1), "A_first_col_err": float(np.abs(A[:, 0] - L.psi).max()),
                       "A_unitary_err": float(np.abs(A.T @ A - np.eye(A.shape[0])).max()),
                       "Q_matrix_vs_reflection_err": float(np.abs(Qd @ v - Q.grover(L.psi, v)).max()),
                       "good_prob_vs_sin2_err": float(np.abs(pk - np.sin((2 * np.arange(13) + 1) * th) ** 2).max()),
                       "a_exact": L.a_exact, "a_from_psi": float(np.sum(L.psi[1::2] ** 2)),
                       "eigenphases_pm_2theta_found": len(sub) == 2, "theta": th})
    _t("oracle checks", t0)
    # --- discretisation bias vs closed form
    bias = []
    for w in (3.0, 4.0, 5.0):
        for n in range(3, 11):
            L = Q.load_call(p, n, w)
            bias.append({"width": w, "n": n, "price_disc": L.discrete_price, "bs": bs, "abs_err": abs(L.discrete_price - bs),
                         "rel_err": abs(L.discrete_price - bs) / bs, "a_exact": L.a_exact, "scale": L.scale})
    # --- canonical QAE distribution vs bound
    n = 6
    L = Q.load_call(p, n, WIDTH)
    ms = list(range(2, 8 if quick else 10))
    canon = []
    for m in ms:
        a_hat, P = Q.qae_distribution(L, m)
        st = Q.qae_error_stats(a_hat, P, L.a_exact)
        y = int(np.argmax(P))
        canon.append({"m": m, "M": 2**m, **st, "mode_y": y, "mode_a_hat": float(a_hat[y]), "mode_price": L.price_from_a(float(a_hat[y])),
                      "P_sum_err": abs(float(P.sum()) - 1)})
    m_show = 6
    a_hat, P = Q.qae_distribution(L, m_show)
    _t("canonical QAE", t0)
    return {"bs_price": bs, "params": p.__dict__, "checks": checks, "bias_table": bias, "canonical": canon,
            "show": {"m": m_show, "a_hat": a_hat, "P": P, "a_exact": L.a_exact, "n": n},
            "loading_n6": {"S": L.S, "p": L.p, "f": L.f, "price_disc": L.discrete_price, "scale": L.scale},
            "min_bound_prob": min(c["p_within_bound"] for c in canon), "threshold": 8 / np.pi**2}


def qae_scaling(quick: bool, t0: float) -> dict:
    n = 6 if quick else 7
    base = Q.BSParams()
    strikes = [90.0, 100.0, 110.0]
    loads = [Q.load_call(Q.BSParams(S0=base.S0, K=k, r=base.r, sigma=base.sigma, T=base.T), n, WIDTH) for k in strikes]
    rng = np.random.default_rng(20261125)
    ms = list(range(2, 8 if quick else 10))
    # canonical QAE: error averaged over strikes (median/q90/mean-abs/RMSE), under the exact output distribution
    canon = []
    for m in ms:
        sts = []
        for L in loads:
            a_hat, P = Q.qae_distribution(L, m)
            sts.append(Q.qae_error_stats(a_hat, P, L.a_exact))
        M = 2**m
        canon.append({"m": m, "grover_calls": M - 1, "a_applications": 2 * (M - 1) + 1,
                      **{k: float(np.mean([s[k] for s in sts])) for k in ("median_abs", "q90_abs", "mean_abs", "rmse")}})
    _t("canonical sweep", t0)
    # MLAE
    n_shot = 32
    Ls = list(range(0, 7 if quick else 9))
    reps = 40 if quick else 100
    ml = []
    pks = [Q.good_prob_sequence(L, 2 ** (max(Ls) - 1) if max(Ls) > 0 else 0) for L in loads]
    for Lv in Ls:
        rs = [Q.mlae_run(L, Lv, n_shot, rng, reps, pk=pk) for L, pk in zip(loads, pks, strict=True)]
        ml.append({"L": Lv, "n_shot": n_shot, "grover_calls": rs[0]["grover_calls"], "a_applications": rs[0]["a_applications"],
                   "rmse": float(np.sqrt(np.mean([r["rmse"] ** 2 for r in rs]))), "bias": float(np.mean([r["bias"] for r in rs])),
                   "reps_per_strike": reps})
    _t("MLAE sweep", t0)
    # Monte Carlo (same discrete expectation)
    mc_n = [int(x) for x in np.unique(np.round(np.geomspace(32, 40000 if not quick else 8000, 9)))]
    mc = []
    for N in mc_n:
        rs = [Q.mc_run(L, N, rng, 300 if not quick else 100) for L in loads]
        mc.append({"n": N, "rmse": float(np.sqrt(np.mean([r["rmse"] ** 2 for r in rs]))),
                   "rmse_theory": float(np.sqrt(np.mean([Q.mc_theory_rmse(L, N) ** 2 for L in loads])))})
    _t("MC sweep", t0)
    # fits
    qa = [c for c in canon if c["m"] >= 3]
    fit = {
        "qae_median_abs_vs_a_apps": Q.loglog_slope([c["a_applications"] for c in qa], [c["median_abs"] for c in qa]),
        "qae_q90_vs_a_apps": Q.loglog_slope([c["a_applications"] for c in qa], [c["q90_abs"] for c in qa]),
        "qae_mean_abs_vs_a_apps": Q.loglog_slope([c["a_applications"] for c in qa], [c["mean_abs"] for c in qa]),
        "qae_rmse_vs_a_apps": Q.loglog_slope([c["a_applications"] for c in qa], [c["rmse"] for c in qa]),
        "mlae_rmse_vs_a_apps": Q.loglog_slope([c["a_applications"] for c in ml if c["L"] >= 2], [c["rmse"] for c in ml if c["L"] >= 2]),
        "mc_rmse_vs_n": Q.loglog_slope([c["n"] for c in mc], [c["rmse"] for c in mc]),
    }
    # discretisation floor in a-units: |a_disc - a_BS| where a_BS = e^{rT} BS / c
    floors = [abs(L.discrete_price - Q.bs_call(Q.BSParams(S0=base.S0, K=k, r=base.r, sigma=base.sigma, T=base.T))) / (exp(-base.r * base.T) * L.scale)
              for L, k in zip(loads, strikes, strict=True)]
    # queries to reach a target accuracy, from the fitted power laws (extrapolation outside the measured range is flagged)
    A_qae = np.polyfit(np.log([c["a_applications"] for c in qa]), np.log([c["median_abs"] for c in qa]), 1)
    A_ml = np.polyfit(np.log([c["a_applications"] for c in ml if c["L"] >= 2]), np.log([c["rmse"] for c in ml if c["L"] >= 2]), 1)
    A_mc = np.polyfit(np.log([c["n"] for c in mc]), np.log([c["rmse"] for c in mc]), 1)
    targets = [1e-2, 1e-3, 1e-4, 1e-5]
    need = [{"eps_a": e, "qae_median": float(np.exp((np.log(e) - A_qae[1]) / A_qae[0])), "mlae": float(np.exp((np.log(e) - A_ml[1]) / A_ml[0])),
             "mc": float(np.exp((np.log(e) - A_mc[1]) / A_mc[0]))} for e in targets]
    res = [Q.resource_counts(k, m=ms[-1]) for k in range(3, 11)]
    return {"n": n, "strikes": strikes, "canonical": canon, "mlae": ml, "mc": mc, "fit": fit, "bias_floor_a_units": floors,
            "bias_floor_a_mean": float(np.mean(floors)), "queries_needed": need, "resources": res,
            "resource_note": "formulas (uniformly-controlled-rotation loading), not transpiled; MCZ left undecomposed; UNVERIFIED as hardware numbers",
            "a_exact": [L.a_exact for L in loads], "measured_range_a_apps": [qa[0]["a_applications"], qa[-1]["a_applications"]]}


# ====================================================================================================== QUBO
def _instances(n: int, K: int, seeds, hard: bool = True):
    return [U.make_portfolio(n, K, s, loading_mean=0.0 if hard else 0.10) for s in seeds]


def qubo_baselines(quick: bool, t0: float) -> dict:
    ns = [8, 10, 12] if quick else [8, 10, 12, 14, 16]
    n_inst = 3 if quick else 8
    rows = []
    rng = np.random.default_rng(777)
    for n in ns:
        K = n // 2
        per = []
        for inst in _instances(n, K, range(1000 + n * 100, 1000 + n * 100 + n_inst)):
            q = U.to_qubo(inst)
            bf = U.brute_force(q)
            Eopt, Efmax = bf["E_feas"], bf["E_feas_max"]
            tol = 1e-9
            t = time.time()
            ml = U.milp_exact(inst)
            t_milp = time.time() - t
            xg, fg = U.greedy_forward(inst)
            xs, fs = U.greedy_swap(inst)
            sa = U.simulated_annealing(q, 100, 50, rng)
            sw = U.simulated_annealing_swap(q, 30, 50, rng)
            sq = U.sqa(q, 40, 8, rng)
            per.append({
                "seed": inst.seed, "E_opt": Eopt, "qubo_opt_is_feasible_opt": bool(bf["i_qubo"] == bf["i_feas"]), "n_opt": bf["n_opt"],
                "feasible_range": Efmax - Eopt, "penalty": q.P, "B_max": q.B_max,
                "milp_obj": ml["obj"], "milp_ok": bool(ml["obj"] is not None and abs(ml["obj"] - Eopt) < 1e-9), "milp_seconds": t_milp,
                "greedy_gap": fg - Eopt, "greedy_ok": bool(abs(fg - Eopt) < tol),
                "greedy_swap_gap": fs - Eopt, "greedy_swap_ok": bool(abs(fs - Eopt) < tol),
                "sa_penalty_success": float(np.mean(sa["best"] <= Eopt + tol)), "sa_penalty_gap_mean": float(np.mean(sa["best"] - Eopt)),
                "sa_penalty_flips": sa["flips_per_chain"],
                "sa_swap_success": float(np.mean(sw["best"] <= Eopt + tol)), "sa_swap_gap_mean": float(np.mean(sw["best"] - Eopt)),
                "sa_swap_flips": sw["flips_per_chain"],
                "sqa_success": float(np.mean(sq["best"] <= Eopt + tol)), "sqa_gap_mean": float(np.mean(sq["best"] - Eopt)),
                "sqa_flips": sq["flips_per_chain"],
                "uniform_success_all": bf["n_opt"] / 2**n, "uniform_success_feasible": bf["n_opt"] / comb(n, K)})
        rows.append({"n": n, "K": K, "instances": per})
        _t(f"baselines n={n}", t0)
    return {"rows": rows, "family": "factor-model covariance, loading_mean=0 (harder: greedy fails on a sizeable fraction)",
            "sa_penalty_cfg": {"sweeps": 100, "restarts": 50, "T0/B_max": 1.0, "T1/B_max": 0.01},
            "sa_swap_cfg": {"sweeps": 30, "restarts": 50}, "sqa_cfg": {"sweeps": 40, "restarts": 8, "replicas": 16, "beta": 20.0}}


def qaoa_experiments(quick: bool, t0: float) -> dict:
    ns = [8, 10] if quick else [8, 10, 12]
    n_inst = 2 if quick else 3
    restarts = 3 if quick else 4
    maxiter = 80 if quick else 120
    pmax = 3 if quick else 4
    rng = np.random.default_rng(4242)
    out_rows = []
    for n in ns:
        K = n // 2
        pc = U.popcount_table(n)
        feas = pc == K
        pairs = U.ring_pairs(n)
        for inst in _instances(n, K, range(2000 + n * 10, 2000 + n * 10 + n_inst)):
            q = U.to_qubo(inst)
            bf = U.brute_force(q)
            E = bf["E"]
            opt = E <= bf["E_qubo"] + 1e-12
            Ef = np.sort(E[feas])
            cut1 = Ef[max(int(0.01 * Ef.size) - 1, 0)]
            prev = None
            runs = []
            Nf = Ef.size
            i_ = np.arange(Nf)
            # exact expected best-of-1000 (with replacement) FEASIBLE energy for uniform sampling of the feasible set: baseline for the shot metric
            e_min_unif = float(np.sum(Ef * ((1 - i_ / Nf) ** 1000 - (1 - (i_ + 1) / Nf) ** 1000)))
            uni_ar = float((Ef[-1] - Ef.mean()) / (Ef[-1] - Ef[0]))
            for p in range(1, pmax + 1):
                r = U.qaoa_optimize(E, n, p, restarts, rng, bf["E_qubo"], bf["E_max"], opt, feas, prev, maxiter)
                prev = np.concatenate([r.gammas, r.betas])
                pf = r.prob
                shots = U.qaoa_best_sampled(E, n, prev, p, 1000, rng, feas)
                runs.append({"p": p, "ar": r.ar, "p_opt": r.p_opt, "p_feas": r.p_feas, "energy": r.energy, "evals": r.evals,
                             "restart_energies": r.restart_energies, "restart_p_opt": r.restart_p_opt,
                             "mass_top1pct_feasible": float(pf[feas & (E <= cut1)].sum() / max(pf[feas].sum(), 1e-300)),
                             "mean_feasible_ar": float((bf["E_feas_max"] - (pf[feas] @ E[feas]) / pf[feas].sum()) / (bf["E_feas_max"] - bf["E_feas"])),
                             "best_of_1000_shots_gap": shots - bf["E_feas"] if np.isfinite(shots) else None,
                             "best_of_1000_shots_gap_rel": (shots - bf["E_feas"]) / (bf["E_feas_max"] - bf["E_feas"]) if np.isfinite(shots) else None})
            # constraint-preserving XY-QAOA (objective only, no penalty)
            Eobj = E - (q.P * (pc - K) ** 2)  # equals f on feasible states (penalty term removed)
            xy_runs = []
            prev = None
            for p in range(1, pmax + 1):
                r = U.qaoa_optimize(Eobj, n, p, restarts, rng, float(Eobj[feas].min()), float(Eobj[feas].max()), opt & feas, feas, prev, maxiter,
                                    xy_K=K, pairs_cache=pairs)
                prev = np.concatenate([r.gammas, r.betas])
                xy_runs.append({"p": p, "ar": r.ar, "p_opt": r.p_opt, "energy": r.energy, "evals": r.evals, "restart_p_opt": r.restart_p_opt})
            out_rows.append({"n": n, "K": K, "seed": inst.seed, "E_opt": bf["E_feas"], "n_feasible": int(feas.sum()),
                             "uniform_p_opt_all": bf["n_opt"] / 2**n, "uniform_p_opt_feasible": bf["n_opt"] / int(feas.sum()), "uniform_feasible_ar": uni_ar,
                             "uniform_best_of_1000_gap_rel": (e_min_unif - Ef[0]) / (Ef[-1] - Ef[0]),
                             "qaoa": runs, "qaoa_xy": xy_runs})
            _t(f"qaoa n={n} seed={inst.seed}", t0)
    # penalty sweep at fixed n, p
    n, p = 10, 3
    pc = U.popcount_table(n)
    feas = pc == n // 2
    mults = [1.05, 2.0, 4.0, 8.0, 16.0]
    sweep = []
    for m in mults:
        rs = []
        for inst in _instances(n, n // 2, range(3000, 3000 + (2 if quick else 3))):
            q = U.to_qubo(inst, m)
            bf = U.brute_force(q)
            opt = bf["E"] <= bf["E_qubo"] + 1e-12
            r = U.qaoa_optimize(bf["E"], n, p, restarts, rng, bf["E_qubo"], bf["E_max"], opt, feas, None, maxiter)
            rs.append({"p_opt": r.p_opt, "p_feas": r.p_feas, "ar": r.ar})
        sweep.append({"mult": m, "n": n, "p": p, "mean_p_opt": float(np.mean([x["p_opt"] for x in rs])), "mean_p_feas": float(np.mean([x["p_feas"] for x in rs])),
                      "mean_ar": float(np.mean([x["ar"] for x in rs])), "n_inst": len(rs)})
        _t(f"penalty x{m}", t0)
    # gradient variance vs n
    gv = []
    for n in ([6, 8, 10] if quick else [6, 8, 10, 12, 14]):
        inst = U.make_portfolio(n, n // 2, 5000 + n, loading_mean=0.0)
        q = U.to_qubo(inst)
        E = U.all_energies(q)
        gv.append({"n": n, "p": 3, "samples": 20 if quick else 40, "var_grad_gamma1": U.gradient_variance(E, n, 3, 20 if quick else 40, rng)})
    sl = float(np.polyfit([g["n"] for g in gv], np.log([g["var_grad_gamma1"] for g in gv]), 1)[0])
    return {"rows": out_rows, "penalty_sweep": sweep, "grad_var": gv, "grad_var_log_slope_per_qubit": sl,
            "cfg": {"restarts_random": restarts, "interp_start": True, "maxiter_cobyla": maxiter, "pmax": pmax, "shots_best_of": 1000}}


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    v = qae_validation(quick, t0)
    recs.append(record_run("p7qfin_qae_validation", {"quick": quick, "width": WIDTH, "n_show": 6, "bs_params": v["params"]}, v,
                           Provenance(**PROV, seed=0, note="exact oracle checks, discretisation bias vs closed-form BS, canonical QAE exact output distribution")))
    s = qae_scaling(quick, t0)
    recs.append(record_run("p7qfin_qae_scaling", {"quick": quick, "width": WIDTH, "n": s["n"], "strikes": s["strikes"], "seed": 20261125, "mlae_n_shot": 32},
                           s, Provenance(**PROV, seed=20261125,
                                         note="query complexity only; ignores state-preparation/loading cost, noise; formulas for gate counts are UNVERIFIED as hardware numbers")))
    b = qubo_baselines(quick, t0)
    recs.append(record_run("p7qfin_qubo_baselines", {"quick": quick, "seed": 777, "ns": [r["n"] for r in b["rows"]]}, b,
                           Provenance(**PROV, seed=777, note="simulated factor-model portfolios with known covariance; exact optimum by enumeration and MILP")))
    qa = qaoa_experiments(quick, t0)
    recs.append(record_run("p7qfin_qaoa", {"quick": quick, "seed": 4242, **qa["cfg"]}, qa,
                           Provenance(**PROV, seed=4242, note="QAOA statevector simulation; results are for tiny n and do not extrapolate")))
    _t("done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print([r["name"] for r in run(a.quick)])
