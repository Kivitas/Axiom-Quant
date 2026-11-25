"""Phase 7 / tnet: tensor-train (MPS) methods in numpy, verified against exact answers.  CLASSICALLY simulated; synthetic=True throughout.

Records (all synthetic=True: simulated lognormal assets / a spin chain; nothing here is market data and no quantum hardware is used):
  p7tnet_compress   - TT-SVD of functions on 4-d grids (error vs bond dimension, singular spectra, a random-tensor control) and QTT ranks of 1-d functions
  p7tnet_pde        - multi-asset Black-Scholes in the moving frame: TT solver vs dense full-grid solver vs closed form (d = 2..6), accuracy vs rank
  p7tnet_pde_rank   - where the ranks blow up: payoff type x correlation (d = 3, 4)
  p7tnet_cross      - TT-cross integration of basket payoffs vs scrambled-Sobol QMC at equal numbers of function evaluations
  p7tnet_dmrg       - DMRG for the open transverse-field Ising chain vs exact diagonalisation and the free-fermion energy
Usage: PYTHONPATH=. python benchmarks/phase7_tnet.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.mc.qmc import sobol_owen
from axiom.quantum import tnet as T
from axiom.quantum import tnet_mps as M
from axiom.quantum import tnet_pde as P

PROV = dict(synthetic=True, source="AXIOM simulators (numpy/scipy); classical tensor-network arithmetic, no market data, no quantum hardware", seed=0)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# ================================================================================================ 1. compression
def _grid_fn(kind: str, n: int, d: int, rho: float = 0.5) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, n)
    X = np.stack(np.meshgrid(*[x] * d, indexing="ij"), -1).reshape(-1, d)
    if kind == "gauss":
        S = P.make_corr(d, rho)
        v = np.exp(-0.5 * np.einsum("mi,ij,mj->m", X, np.linalg.inv(S), X) / 0.35**2)
    elif kind == "geo_call":
        v = np.maximum(np.exp(0.5 * X.sum(1) / d * 2) - 1.0, 0.0)
    elif kind == "max_call":
        v = np.maximum(np.exp(X).max(1) - 1.0, 0.0)
    elif kind == "random":
        v = np.random.default_rng(0).standard_normal(len(X))
    else:
        raise ValueError(kind)
    return v.reshape((n,) * d)


def compress(quick: bool) -> dict:
    n, d = (10, 4) if quick else (24, 4)
    cases = [("gauss", 0.0), ("gauss", 0.5), ("gauss", 0.9), ("geo_call", None), ("max_call", None), ("random", None)]
    ranks_cap = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    rows = []
    for kind, rho in cases:
        A = _grid_fn(kind, n, d, rho if rho is not None else 0.5)
        nrm = np.linalg.norm(A)
        _, full = T.tt_svd(A)
        sp = full["spectra"][d // 2 - 1]
        curve = []
        for r in ranks_cap:
            c, info = T.tt_svd(A, max_rank=r)
            err = float(np.linalg.norm(T.tt_full(c) - A) / nrm)
            curve.append({"max_rank": r, "rel_err": err, "err_bound": info["err_bound"], "nparams": T.tt_nparams(c)})
        eps_rows = []
        for eps in (1e-2, 1e-4, 1e-8):
            c, info = T.tt_svd(A, eps=eps)
            eps_rows.append({"eps": eps, "ranks": T.tt_ranks(c), "nparams": T.tt_nparams(c), "rel_err": float(np.linalg.norm(T.tt_full(c) - A) / nrm)})
        rows.append({"kind": kind, "rho": rho, "dense_size": int(A.size), "spectrum_mid_bond": (sp / sp[0]).tolist()[:60], "curve": curve,
                     "eps_rows": eps_rows})
    qtt = []
    Ls = (8, 10, 12) if quick else (8, 10, 12, 14, 16, 18, 20)
    for L in Ls:
        x = (np.arange(2**L) + 0.5) / 2**L
        fns = {"gaussian (smooth)": np.exp(-((x - 0.5) ** 2) / (2 * 0.1**2)),
               "call kink max(x-0.37,0)": np.maximum(x - 0.37, 0.0),
               "digital jump 1[x>0.37]": (x > 0.37).astype(float),
               "oscillation sin(2 pi 40 x)": np.sin(2 * np.pi * 40 * x),
               "white noise": np.random.default_rng(L).standard_normal(2**L)}
        for name, v in fns.items():
            c, info = T.qtt_from_vector(v, eps=1e-8)
            qtt.append({"L": L, "function": name, "max_rank": int(max(T.tt_ranks(c))), "nparams": T.tt_nparams(c), "dense_size": 2**L,
                        "rel_err": float(np.linalg.norm(T.tt_full(c).reshape(-1) - v) / np.linalg.norm(v)) if L <= 16 else None})
    return {"n": n, "d": d, "cases": rows, "qtt": qtt}


# ================================================================================================ 2. PDE scaling / accuracy
def _solve_pair(p: P.Problem, n: int, eps: float, run_full: bool, cross_tol: float = 1e-6, width: float = 5.0) -> dict:
    x, h = P.grid(p, n, width)
    ns = P.stable_steps(p.C, h, p.T)
    out = {"d": p.d, "n": n, "steps": ns, "h": h, "full_array_bytes": int(n**p.d * 8), "dense_size": int(n**p.d)}
    t = time.perf_counter()
    c0, inf = P.tt_initial(p, x, tol=cross_tol, max_rank=60)
    out.update(cross_seconds=time.perf_counter() - t, cross_evals=inf["evals"], cross_test_err=inf["test_err"], init_ranks=T.tt_ranks(c0),
               init_nparams=T.tt_nparams(c0))
    g, info = P.solve_tt(c0, p.C, h, p.T, ns, eps=eps)
    out.update(tt_seconds=info["seconds"], rank_history=info["rank_history"], max_rank_seen=info["max_rank_seen"], ranks_final=info["ranks_final"],
               tt_nparams_final=T.tt_nparams(g), price_tt=P.price_from_tt(g, p, x))
    if p.payoff in ("geo_call", "geo_put"):
        out["price_exact"] = P.geometric_call_exact(p)
    if run_full:
        t = time.perf_counter()
        v = P.solve_full(P.initial_full(p, x), p.C, h, p.T, ns)
        out.update(full_seconds=time.perf_counter() - t, price_full=P.price_from_full(v, p))
    return out


def pde(quick: bool) -> dict:
    sig, rho, n, eps = 0.3, 0.3, (13 if quick else 17), 1e-6
    ds = (2, 3, 4) if quick else (2, 3, 4, 5, 6)
    scaling = []
    for d in ds:
        p = P.Problem(d, [sig] * d, P.make_corr(d, rho), payoff="geo_call")
        # d = 6 uses a looser eps (the TT solve is already the slowest item; documented in the report)
        scaling.append(_solve_pair(p, n, 1e-5 if d == 6 else eps, run_full=d <= 5))
    # accuracy vs n (full grid, d = 2, 3): discretisation error against the closed form
    acc_n = []
    for d in (2, 3):
        p = P.Problem(d, [sig] * d, P.make_corr(d, rho), payoff="geo_call")
        for nn in ((9, 17, 33) if quick else (9, 17, 33, 65)):
            x, h = P.grid(p, nn, 5.0)
            ns = P.stable_steps(p.C, h, p.T)
            val = P.price_from_full(P.solve_full(P.initial_full(p, x), p.C, h, p.T, ns), p)
            acc_n.append({"d": d, "n": nn, "price_full": val, "price_exact": P.geometric_call_exact(p), "steps": ns})
    # accuracy vs rank (d = 3, n = 33): TT solver with a hard rank cap, vs the dense solve on the SAME grid and vs the closed form
    p = P.Problem(3, [sig] * 3, P.make_corr(3, rho), payoff="geo_call")
    nn = 17 if quick else 33
    x, h = P.grid(p, nn, 5.0)
    ns = P.stable_steps(p.C, h, p.T)
    v0 = P.initial_full(p, x)
    full = P.price_from_full(P.solve_full(v0, p.C, h, p.T, ns), p)
    c0, _ = T.tt_svd(v0, eps=1e-10)
    rank_acc = []
    for r in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        g, info = P.solve_tt(c0, p.C, h, p.T, ns, eps=1e-10, max_rank=r)
        rank_acc.append({"max_rank": r, "price_tt": P.price_from_tt(g, p, x), "nparams": T.tt_nparams(g), "seconds": info["seconds"]})
    # TT-cross false convergence: stopping at the first stage whose random-test error is below tol (patience=1) vs two consecutive stages (default)
    pf = P.Problem(3, [sig] * 3, P.make_corr(3, rho), payoff="geo_call")
    xf, _ = P.grid(pf, 17, 5.0)
    v0f = P.initial_full(pf, xf)
    false_conv = []
    for seed in range(6):
        row = {"seed": seed}
        for pat in (1, 2):
            c0f, inf = T.tt_cross(lambda idx: pf.pay(xf[idx] + pf.mu * pf.T), (17,) * 3, tol=1e-6, max_rank=60, seed=seed, patience=pat)
            row[f"patience{pat}"] = {"test_err": inf["test_err"], "evals": inf["evals"], "ranks": T.tt_ranks(c0f),
                                     "true_rel_err": float(np.linalg.norm(T.tt_full(c0f) - v0f) / np.linalg.norm(v0f))}
        false_conv.append(row)
    return {"sigma": sig, "rho": rho, "n": n, "eps": eps, "scaling": scaling, "acc_n": acc_n, "cross_false_convergence": false_conv,
            "rank_acc": {"d": 3, "n": nn, "price_full": full, "price_exact": P.geometric_call_exact(p), "initial_ranks_eps1e-10": T.tt_ranks(c0),
                         "rows": rank_acc}}


# ================================================================================================ 3. rank blow-up
def pde_rank(quick: bool) -> dict:
    sig, n = 0.3, (11 if quick else 17)
    rows = []
    kinds = ("geo_call", "max_call") if quick else ("geo_call", "arith_call", "max_call", "min_call")
    rhos = (0.0, 0.9) if quick else (0.0, 0.5, 0.9, 0.99)
    configs = [(3, k, r) for k in kinds for r in rhos]
    if not quick:
        configs += [(4, k, r) for k in ("geo_call", "max_call") for r in (0.0, 0.9)]
    for d, kind, rho in configs:
        p = P.Problem(d, [sig] * d, P.make_corr(d, rho), payoff=kind)
        x, h = P.grid(p, n, 5.0)
        ns = P.stable_steps(p.C, h, p.T)
        v0 = P.initial_full(p, x)
        c_init, _ = T.tt_svd(v0, eps=1e-6)
        row = {"d": d, "payoff": kind, "rho": rho, "n": n, "init_ranks_eps1e-6": T.tt_ranks(c_init), "init_max_rank": int(max(T.tt_ranks(c_init)))}
        v = P.solve_full(v0, p.C, h, p.T, ns)
        row["price_full"] = P.price_from_full(v, p)
        cT, _ = T.tt_svd(v, eps=1e-6)
        row["final_field_ranks_eps1e-6"] = T.tt_ranks(cT)
        row["final_field_max_rank"] = int(max(T.tt_ranks(cT)))
        g, info = P.solve_tt(c_init, p.C, h, p.T, ns, eps=1e-6)
        row.update(price_tt=P.price_from_tt(g, p, x), rank_history=info["rank_history"], max_rank_seen=info["max_rank_seen"], tt_seconds=info["seconds"],
                   dense_max_possible_rank=int(max(min(n ** (k + 1), n ** (d - k - 1)) for k in range(d - 1))))
        if kind in ("geo_call", "geo_put"):
            row["reference"], row["reference_se"] = P.geometric_call_exact(p), 0.0
        else:
            mc, se, ne = P.qmc_price(p, m=15 if quick else 18, n_rep=8, seed=5)
            row["reference"], row["reference_se"], row["reference_evals"] = mc, se, ne
        rows.append(row)
    # strongly correlated max/min payoffs: is the PDE-vs-QMC gap a discretisation effect?  dense solver, d = 2, rho = 0.9, refine n
    refine = []
    for kind in ("max_call", "min_call"):
        p = P.Problem(2, [sig] * 2, P.make_corr(2, 0.9), payoff=kind)
        mc, se, _ = P.qmc_price(p, m=16, n_rep=8, seed=9)
        for nn in ((17, 33, 65) if quick else (17, 33, 65, 129, 257)):
            x, h = P.grid(p, nn, 5.0)
            val = P.price_from_full(P.solve_full(P.initial_full(p, x), p.C, h, p.T, P.stable_steps(p.C, h, p.T)), p)
            refine.append({"payoff": kind, "rho": 0.9, "d": 2, "n": nn, "price_full": val, "reference": mc, "reference_se": se})
    return {"sigma": sig, "n": n, "rows": rows, "corr_refine": refine}


# ================================================================================================ 4. TT-cross integration vs QMC
def _qmc_curve(payoff, d, mu_T, Lc, sqT, r, ms, n_rep, seed):
    out = []
    for m in ms:
        vals = []
        for rep in range(n_rep):
            z = norm.ppf(sobol_owen(m, d, seed=seed * 1000 + rep))
            vals.append(np.exp(-r) * payoff(mu_T + sqT * (z @ Lc.T)).mean())
        out.append({"evals": int(2**m), "values": [float(v) for v in vals]})
    return out


def cross_bench(quick: bool) -> dict:
    sig, r, Tm, K = 0.3, 0.03, 1.0, 1.0
    ng, zmax = (25 if quick else 33), 5.5
    zg = np.linspace(-zmax, zmax, ng)
    hz = zg[1] - zg[0]
    w1 = np.exp(-0.5 * zg**2) / np.sqrt(2 * np.pi) * hz  # trapezoid weights of the N(0,1) density
    cases = []
    dims = (4,) if quick else (4, 6)
    spec = []
    for d in dims:
        spec += [(d, "gauss_corr", 0.5), (d, "geo_call", 0.5), (d, "arith_call", 0.5), (d, "max_call", 0.5)]
    if not quick:
        spec += [(4, "geo_call", 0.0), (4, "geo_call", 0.9), (4, "gauss_corr", 0.9)]
    for d, kind, rho in spec:
        t_case = time.perf_counter()
        corr = P.make_corr(d, rho)
        if kind == "gauss_corr":
            Q = 0.5 * np.eye(d) + 0.4 * rho * np.ones((d, d))
            exact = float(np.linalg.det(np.eye(d) + Q) ** -0.5)
            f = (lambda zg_, Q_: (lambda idx: np.exp(-0.5 * np.einsum("mi,ij,mj->m", zg_[idx], Q_, zg_[idx]))))(zg, Q)
            ref, ref_se, ref_note = exact, 0.0, "exact det(I+Q)^(-1/2)"
        else:
            prob = P.Problem(d, [sig] * d, corr, r=r, T=Tm, K=K, payoff=kind)
            Lc = np.linalg.cholesky(prob.C)
            sqT = np.sqrt(Tm)
            mu_T = prob.mu * Tm

            f = (lambda pr, Lc_, mu_, sq_: (lambda idx: np.exp(-pr.r * pr.T) * pr.pay(mu_ + sq_ * (zg[idx] @ Lc_.T))))(prob, Lc, mu_T, sqT)
            if kind == "geo_call":
                ref, ref_se, ref_note = P.geometric_call_exact(prob), 0.0, "exact (1-d Black-Scholes on the geometric mean)"
            else:
                ref, ref_se, _ = P.qmc_price(prob, m=17 if quick else 19, n_rep=8, seed=77)
                ref_note = "QMC reference (2^19 x 8 randomisations); std. error shown, not exact"

        def cb(cores, d=d):
            return {"integral": T.tt_integrate(cores, [w1] * d)}

        t = time.perf_counter()
        cores, info = T.tt_cross(f, (ng,) * d, tol=1e-9, max_rank=24 if quick else 48, probs=[w1] * d, seed=1, callback=cb, round_eps=1e-9)
        cross_seconds = time.perf_counter() - t
        hist = info["history"]
        # QMC baseline at matched budgets
        if kind == "gauss_corr":
            def payq(z_, Q=Q):
                return np.exp(-0.5 * np.einsum("mi,ij,mj->m", z_, Q, z_))

            qmc = []
            for m in range(8, 15 if quick else 21):
                vals = [float(payq(norm.ppf(sobol_owen(m, d, seed=rep))).mean()) for rep in range(8)]
                qmc.append({"evals": int(2**m), "values": vals})
        else:
            qmc = _qmc_curve(prob.pay, d, mu_T, Lc, sqT, prob.r * prob.T, range(8, 15 if quick else 21), 8, 3)
        rec = {"d": d, "payoff": kind, "rho": rho, "ng": ng, "ref": ref, "ref_se": ref_se, "ref_note": ref_note,
               "cross_history": hist, "cross_evals": info["evals"], "cross_seconds": cross_seconds, "cross_ranks": info["ranks"],
               "cross_integral": hist[-1]["integral"], "cross_nparams": T.tt_nparams(cores), "dense_size": int(ng**d), "qmc": qmc,
               "case_seconds": time.perf_counter() - t_case}
        if kind != "gauss_corr" and d == 4 and not quick:
            # the quadrature (trapezoid grid) error floor: dense tensor-grid sum with the same nodes (1.2M evaluations)
            idx = np.stack(np.meshgrid(*[np.arange(ng)] * d, indexing="ij"), -1).reshape(-1, d)
            vals = f(idx)
            wprod = np.ones(len(idx))
            for j in range(d):
                wprod *= w1[idx[:, j]]
            rec["dense_grid_integral"] = float((vals * wprod).sum())
        cases.append(rec)
    return {"sigma": sig, "r": r, "T": Tm, "K": K, "ng": ng, "zmax": zmax, "cases": cases}


# ================================================================================================ 5. DMRG
def dmrg_bench(quick: bool) -> dict:
    J = 1.0
    out = {"J": J}
    # (a) small chain vs exact diagonalisation
    n_ed = 10 if quick else 14
    rows = []
    for h in (0.5, 1.0, 1.5):
        t = time.perf_counter()
        e_ed = M.exact_energy_ed(n_ed, J, h)
        t_ed = time.perf_counter() - t
        t = time.perf_counter()
        r = M.dmrg(n_ed, J, h, chi=24)
        t_d = time.perf_counter() - t
        rows.append({"h": h, "n": n_ed, "E_ed": e_ed, "E_free_fermion": M.exact_energy_free_fermion(n_ed, J, h), "E_dmrg": r["E"],
                     "E_mps_recomputed": M.mps_energy(r["mps"], J, h), "S_half_dmrg": r["entropy"][n_ed // 2 - 1],
                     "S_half_ed": M.exact_entropy_ed(n_ed, J, h, n_ed // 2), "seconds_ed": t_ed, "seconds_dmrg": t_d, "sweeps": r["n_sweeps"]})
    out["vs_ed"] = rows
    # (b) energy error vs chi for a longer chain, gapped and critical
    n = 24 if quick else 40
    chis = (2, 4, 8) if quick else (2, 4, 8, 16)
    chi_rows = []
    for h in (0.5, 1.0, 2.0):
        ef = M.exact_energy_free_fermion(n, J, h)
        for chi in chis:
            t = time.perf_counter()
            r = M.dmrg(n, J, h, chi=chi, n_sweeps=8)
            chi_rows.append({"h": h, "n": n, "chi": chi, "E_exact": ef, "E_dmrg": r["E"], "err": r["E"] - ef, "S_max": float(max(r["entropy"])),
                             "trunc_max": float(max(r["trunc_weight"])), "seconds": time.perf_counter() - t, "sweeps": r["n_sweeps"]})
    out["chi_scan"] = chi_rows
    # (c) half-chain entropy vs N at criticality and off criticality
    Ns = (8, 12, 16) if quick else (8, 12, 16, 24, 32)
    ent = []
    for h in (0.5, 1.0, 2.0):
        for nn in Ns:
            r = M.dmrg(nn, J, h, chi=16, n_sweeps=8)
            ent.append({"h": h, "n": nn, "S_half": r["entropy"][nn // 2 - 1], "err": r["E"] - M.exact_energy_free_fermion(nn, J, h),
                        "trunc_max": float(max(r["trunc_weight"]))})
    out["entropy_vs_n"] = ent
    xs = np.log([e["n"] for e in ent if e["h"] == 1.0])
    ys = np.array([e["S_half"] for e in ent if e["h"] == 1.0])
    slope, icpt = np.polyfit(xs, ys, 1)
    out["critical_entropy_fit"] = {"slope_per_ln_N": float(slope), "intercept": float(icpt),
                                   "literature_c_over_6_for_c_half": 1.0 / 12.0, "literature_status": "UNVERIFIED (not derived here; only the measured slope is a result)"}
    return out


# ================================================================================================ driver
def run(quick: bool = False) -> list[dict]:
    t0 = time.time()
    recs = []
    with threadpool_limits(limits=1):
        m = compress(quick)
        recs.append(record_run("p7tnet_compress", {"quick": quick, "n": m["n"], "d": m["d"]}, m,
                               Provenance(**PROV, note="TT-SVD of synthetic functions; a random tensor is the incompressible control")))
        _t("compress", t0)
        m = pde(quick)
        recs.append(record_run("p7tnet_pde", {"quick": quick, "sigma": m["sigma"], "rho": m["rho"], "n": m["n"], "eps": m["eps"]}, m,
                               Provenance(**PROV, note="multi-asset Black-Scholes (geometric-basket call) in the moving frame; closed form is exact; model analogy only")))
        _t("pde", t0)
        m = pde_rank(quick)
        recs.append(record_run("p7tnet_pde_rank", {"quick": quick, "sigma": m["sigma"], "n": m["n"]}, m,
                               Provenance(**PROV, note="rank growth vs payoff kink and correlation; references: closed form (geo) or QMC (others)")))
        _t("pde_rank", t0)
        m = cross_bench(quick)
        recs.append(record_run("p7tnet_cross", {"quick": quick, "ng": m["ng"], "zmax": m["zmax"]}, m,
                               Provenance(**PROV, note="TT-cross vs randomised Sobol QMC at equal evaluations; model analogy only")))
        _t("cross", t0)
        m = dmrg_bench(quick)
        recs.append(record_run("p7tnet_dmrg", {"quick": quick}, m, Provenance(**PROV, note="open TFIM chain; exact references: ED and free fermions")))
        _t("dmrg", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print([r["name"] for r in run(a.quick)])
