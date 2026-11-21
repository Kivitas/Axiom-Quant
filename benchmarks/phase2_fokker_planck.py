"""Phase 2 benchmark: 1-D Fokker-Planck solver (central vs Chang-Cooper), validated, then applied.

Everything is SIMULATED / synthetic. The "macro rate shock" experiment is a MODEL ANALOGY (a double-well state
variable with a tilt and a volatility jump) and says nothing about real interest rates.

Records written (benchmarks/results/): fp_ou, fp_convergence, fp_positivity, fp_absorbing, fp_double_well,
fp_montecarlo, fp_shock.

Usage:  PYTHONPATH=. python benchmarks/phase2_fokker_planck.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import chi2

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.pde import fokker_planck as fp

SCHEMES = ("central", "chang_cooper")


def PROV(seed, note=""):
    return Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=seed, note=note)


def _l1(grid, a, b):
    return float(np.abs(a - b).sum() * grid.h)


def _slope(h, err):
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


# ------------------------------------------------------------------ 1. Ornstein-Uhlenbeck known answer
OU = dict(kappa=1.5, theta=0.5, s=0.8, x0=-1.0, sd0=0.3, T=1.0)


def _ou_fns():
    k, th, s = OU["kappa"], OU["theta"], OU["s"]
    return (lambda x, t: k * (th - x)), (lambda x, t: np.full_like(x, s))


def ou_validation(quick: bool):
    mu, sg = _ou_fns()
    n, nt = (400, 200) if quick else (1000, 1000)
    g = fp.Grid(-5.0, 5.0, n)
    p0 = fp.gaussian_cell_average(g, OU["x0"], OU["sd0"])
    ex = fp.ou_exact_cell_average(g, OU["T"], OU["kappa"], OU["theta"], OU["s"], OU["x0"], OU["sd0"])
    m_ex, v_ex = fp.ou_moments(OU["T"], OU["kappa"], OU["theta"], OU["s"], OU["x0"], OU["sd0"] ** 2)
    # stationary: long run from the same start, exact N(theta, s^2/(2 kappa))
    Tst = 8.0
    m_st, v_st = fp.ou_moments(1e9, OU["kappa"], OU["theta"], OU["s"], OU["x0"], OU["sd0"] ** 2)
    ex_st = fp.gaussian_cell_average(g, m_st, float(np.sqrt(v_st)))
    out = {}
    for sch in SCHEMES:
        r = fp.solve(mu, sg, p0, g, OU["T"], nt, scheme=sch)
        mo = fp.moments(r.x, r.h, r.p[-1])
        r2 = fp.solve(mu, sg, p0, g, Tst, nt * 4, scheme=sch)
        mo2 = fp.moments(r2.x, r2.h, r2.p[-1])
        out[sch] = {
            "l1_error_transient": _l1(g, r.p[-1], ex),
            "linf_error_transient": float(np.abs(r.p[-1] - ex).max()),
            "mean_error": mo["mean"] - m_ex,
            "var_rel_error": mo["var"] / v_ex - 1.0,
            "max_mass_drift": r.max_mass_drift,
            "min_density": r.min_density,
            "stationary_l1_error": _l1(g, r2.p[-1], ex_st),
            "stationary_var_rel_error": mo2["var"] / v_st - 1.0,
            "stationary_max_mass_drift": r2.max_mass_drift,
        }
    prof = fp.solve(mu, sg, p0, g, OU["T"], nt, scheme="chang_cooper").p[-1]
    metrics = {"exact_mean": m_ex, "exact_var": v_ex, "stationary_mean": m_st, "stationary_var": v_st,
               "per_scheme": out, "x": g.centers[::4], "p_chang_cooper": prof[::4], "p_exact": ex[::4]}
    cfg = {**OU, "n": n, "nt": nt, "domain": [-5.0, 5.0], "stationary_T": Tst, "theta_scheme": 0.5}
    return record_run("fp_ou", cfg, metrics, PROV(None, "OU transient and stationary vs closed form (no randomness)"))


# ------------------------------------------------------------------ 2. measured convergence orders
def convergence(quick: bool):
    mu, sg = _ou_fns()
    T = OU["T"]
    ns = [50, 100, 200, 400] if quick else [50, 100, 200, 400, 800]
    nt_space = 400 if quick else 4000
    nt_ref = 640 if quick else 5120
    nts = [5, 10, 20, 40] if quick else [5, 10, 20, 40, 80, 160]
    n_time = 400
    res = {}
    for sch in SCHEMES:
        errs_h, errs_h_linf = [], []
        for n in ns:
            g = fp.Grid(-5, 5, n)
            p0 = fp.gaussian_cell_average(g, OU["x0"], OU["sd0"])
            ex = fp.ou_exact_cell_average(g, T, OU["kappa"], OU["theta"], OU["s"], OU["x0"], OU["sd0"])
            r = fp.solve(mu, sg, p0, g, T, nt_space, scheme=sch)
            errs_h.append(_l1(g, r.p[-1], ex))
            errs_h_linf.append(float(np.abs(r.p[-1] - ex).max()))
        h = [10.0 / n for n in ns]
        g = fp.Grid(-5, 5, n_time)
        p0 = fp.gaussian_cell_average(g, OU["x0"], OU["sd0"])
        ref = fp.solve(mu, sg, p0, g, T, nt_ref, scheme=sch).p[-1]
        errs_dt = []
        for nt in nts:
            r = fp.solve(mu, sg, p0, g, T, nt, scheme=sch)
            errs_dt.append(_l1(g, r.p[-1], ref))
        dts = [T / nt for nt in nts]
        # CN with 2 Rannacher steps for comparison
        errs_dt_r = [_l1(g, fp.solve(mu, sg, p0, g, T, nt, scheme=sch, rannacher=2).p[-1], ref) for nt in nts]
        res[sch] = {
            "h": h, "l1_error_h": errs_h, "linf_error_h": errs_h_linf,
            "slope_h": _slope(h, errs_h),
            "pairwise_order_h": [float(np.log(errs_h[i] / errs_h[i + 1]) / np.log(2)) for i in range(len(h) - 1)],
            "dt": dts, "l1_error_dt": errs_dt, "slope_dt": _slope(dts, errs_dt),
            "pairwise_order_dt": [float(np.log(errs_dt[i] / errs_dt[i + 1]) / np.log(2)) for i in range(len(dts) - 1)],
            "l1_error_dt_rannacher": errs_dt_r, "slope_dt_rannacher": _slope(dts, errs_dt_r),
        }
    cfg = {**OU, "n_levels": ns, "nt_for_space_study": nt_space, "nt_levels": nts, "n_for_time_study": n_time,
           "nt_reference": nt_ref, "norm": "L1 (sum |p - p_ref| h)",
           "note": "space error vs exact OU cell averages; time error vs the same scheme/grid at nt_reference"}
    return record_run("fp_convergence", cfg, res, PROV(None, "log-log slopes fitted, not assumed"))


# ------------------------------------------------------------------ 3. negativity of the plain scheme
DW = dict(s=0.45, xmin=-3.0, xmax=3.0)


def _dw_fns(s):
    return (lambda x, t: x - x**3), (lambda x, t: np.full_like(x, s))


def positivity(quick: bool):
    mu, sg = _dw_fns(DW["s"])
    ns = [40, 80, 160, 320] if quick else [40, 80, 160, 320, 640]
    nt = 800 if quick else 4000
    T = 2.0
    rows = []
    for n in ns:
        g = fp.Grid(DW["xmin"], DW["xmax"], n)
        p0 = fp.gaussian_cell_average(g, -1.0, 0.2)
        row = {"n": n, "h": g.h, "max_cell_peclet": fp.max_cell_peclet(g, mu, sg)}
        for sch in SCHEMES:
            for th in (0.5, 1.0):
                r = fp.solve(mu, sg, p0, g, T, nt, scheme=sch, theta=th)
                neg_mass = float((-np.minimum(r.p, 0)).sum(axis=1).max() * g.h)
                row[f"{sch}_theta{th}"] = {"min_density": r.min_density, "max_mass_drift": r.max_mass_drift,
                                           "max_negative_mass": neg_mass}
            sp = fp.discrete_stationary(g, mu, sg, sch)
            row[f"{sch}_stationary_min"] = float(sp.min())
        rows.append(row)
    cfg = {**DW, "T": T, "nt": nt, "ns": ns, "initial": "N(-1, 0.2^2)", "dt": T / nt,
           "note": "dx = (x - x^3) dt + s dW; theta=0.5 is Crank-Nicolson, theta=1 backward Euler"}
    return record_run("fp_positivity", cfg, {"rows": rows}, PROV(None, "no randomness"))


# ------------------------------------------------------------------ 4. absorbing boundaries vs exact survival
def absorbing(quick: bool):
    b, D, sd0 = 3.0, 0.5, 0.1
    zero = lambda x, t: np.zeros_like(x)  # noqa: E731
    sg = lambda x, t: np.full_like(x, np.sqrt(2 * D))  # noqa: E731
    ns = [100, 200, 400] if quick else [100, 200, 400, 800, 1600]
    ts = [0.5, 1.0, 2.0, 4.0]
    nt = 400 if quick else 2000
    rows = []
    for n in ns:
        g = fp.Grid(-b, b, n)
        p0 = fp.gaussian_cell_average(g, 0.0, sd0)
        r = fp.solve(zero, sg, p0, g, ts[-1], nt, bc="absorbing", scheme="chang_cooper", save_every=nt // 8)
        errs = []
        for t in ts:
            k = int(np.argmin(np.abs(r.t - t)))
            errs.append(float(r.p[k].sum() * g.h - fp.absorbing_survival_exact(r.t[k], D, b, sd0)))
        rows.append({"n": n, "h": g.h, "survival_error": errs})
    h = [r["h"] for r in rows]
    worst = [max(abs(e) for e in r["survival_error"]) for r in rows]
    cfg = {"b": b, "D": D, "sd0": sd0, "n_levels": ns, "nt": nt, "times": ts, "scheme": "chang_cooper"}
    return record_run("fp_absorbing", cfg, {"rows": rows, "worst_abs_error": worst, "slope_h": _slope(h, worst)},
                      PROV(None, "survival probability vs cosine-series closed form"))


# ------------------------------------------------------------------ 5. double-well stationary density
def double_well(quick: bool):
    U = lambda x: x**4 / 4 - x**2 / 2  # noqa: E731
    out = {}
    # (a) time evolution to equilibrium, moderate noise
    s = 0.7
    mu, sg = _dw_fns(s)
    n, nt, T = (300, 400, 60.0) if quick else (600, 1200, 80.0)
    g = fp.Grid(-3, 3, n)
    p0 = fp.gaussian_cell_average(g, -1.0, 0.2)
    ex = fp.stationary_exact_cell_average(g, U, s)
    ev = {}
    for sch in SCHEMES:
        r = fp.solve(mu, sg, p0, g, T, nt, scheme=sch)
        dstat = fp.discrete_stationary(g, mu, sg, sch)
        ev[sch] = {"l1_vs_exact": _l1(g, r.p[-1], ex), "l1_vs_discrete_stationary": _l1(g, r.p[-1], dstat),
                   "min_density": r.min_density, "max_mass_drift": r.max_mass_drift}
    r_cc = fp.solve(mu, sg, p0, g, T, nt, scheme="chang_cooper")
    out["evolved"] = {"s": s, "n": n, "nt": nt, "T": T, "per_scheme": ev, "x": g.centers[::3],
                      "p_fp": r_cc.p[-1][::3], "p_exact": ex[::3]}
    # (b) discrete equilibrium vs n at low noise (high cell Peclet number)
    s2 = 0.45
    mu2, sg2 = _dw_fns(s2)
    rows = []
    for n2 in (40, 80, 160, 320, 640, 1280):
        g2 = fp.Grid(-3, 3, n2)
        ex2 = fp.stationary_exact_cell_average(g2, U, s2)
        row = {"n": n2, "h": g2.h, "max_cell_peclet": fp.max_cell_peclet(g2, mu2, sg2)}
        for sch in SCHEMES:
            sp = fp.discrete_stationary(g2, mu2, sg2, sch)
            row[sch] = {"l1_vs_exact": _l1(g2, sp, ex2), "min_density": float(sp.min())}
        rows.append(row)
    out["discrete_vs_n"] = {"s": s2, "rows": rows}
    # coarse profile for the plot
    g3 = fp.Grid(-3, 3, 40)
    out["coarse_profile"] = {"s": s2, "n": g3.n, "x": g3.centers,
                             "exact": fp.stationary_exact_cell_average(g3, U, s2),
                             **{sch: fp.discrete_stationary(g3, mu2, sg2, sch) for sch in SCHEMES}}
    cfg = {"potential": "U = x^4/4 - x^2/2, mu = -U'", "domain": [-3, 3]}
    return record_run("fp_double_well", cfg, out, PROV(None, "stationary density vs exp(-2U/s^2)/Z"))


# ------------------------------------------------------------------ 6. shock scenario (model analogy)
SHOCK = dict(s_pre=0.35, s_post=0.7, tilt=0.25, t_shock=6.0, T=36.0, x0=-1.0, sd0=0.15, xmin=-3.0, xmax=3.0)


def shock_fns(P=SHOCK):
    ts = P["t_shock"] - 1e-9

    def mu(x, t):
        return x - x**3 + (P["tilt"] if t >= ts else 0.0)

    def sg(x, t):
        return np.full_like(x, P["s_post"] if t >= ts else P["s_pre"])

    return mu, sg


def shock(quick: bool):
    P = SHOCK
    mu, sg = shock_fns(P)
    n, nt = (240, 720) if quick else (480, 2160)
    g = fp.Grid(P["xmin"], P["xmax"], n)
    p0 = fp.gaussian_cell_average(g, P["x0"], P["sd0"])
    ser = {}
    snaps = {}
    for sch in SCHEMES:
        r = fp.solve(mu, sg, p0, g, P["T"], nt, scheme=sch, breakpoints=[P["t_shock"]], save_every=1)
        rows = [fp.moments(r.x, r.h, r.p[k]) for k in range(len(r.t))]
        ser[sch] = {
            "t": r.t[::6],
            "mean": [m["mean"] for m in rows][::6],
            "var": [m["var"] for m in rows][::6],
            "mass_left": [m["mass_left"] for m in rows][::6],
            "mass_right": [m["mass_right"] for m in rows][::6],
            "min_density_at_t": r.p.min(axis=1)[::6],
            "n_modes": [fp.count_modes(r.p[k]) for k in range(0, len(r.t), 6)],
            "min_density": r.min_density,
            "max_mass_drift": r.max_mass_drift,
        }
        if sch == "chang_cooper":
            idx = np.unique(np.linspace(0, len(r.t) - 1, 91).round().astype(int))
            snaps = {"t": r.t[idx], "p": r.p[idx], "x": r.x}
            final = fp.moments(r.x, r.h, r.p[-1])
            # time-of-first-bimodality after the shock
            tm = r.t[[fp.count_modes(r.p[k]) >= 2 and r.t[k] > P["t_shock"] for k in range(len(r.t))]]
    pre_k = int(round(P["t_shock"] / (P["T"] / nt)))
    pre = fp.moments(g.centers, g.h, fp.solve(mu, sg, p0, g, P["t_shock"], pre_k, breakpoints=[P["t_shock"]]).p[-1])
    # equilibrium of the post-shock regime (discrete, Chang-Cooper) for reference
    mu_post = lambda x, t: mu(x, P["T"])  # noqa: E731
    sg_post = lambda x, t: sg(x, P["T"])  # noqa: E731
    eq = fp.discrete_stationary(g, mu_post, sg_post, "chang_cooper")
    eqm = fp.moments(g.centers, g.h, eq)
    metrics = {"series": ser, "snapshots": snaps, "pre_shock_moments": pre, "final_moments": final,
               "post_shock_equilibrium_moments": eqm, "post_shock_equilibrium_modes": fp.count_modes(eq),
               "first_bimodal_time_after_shock": float(tm[0]) if len(tm) else None,
               "peak_modes": max(ser["chang_cooper"]["n_modes"])}
    cfg = {**P, "n": n, "nt": nt, "scheme_main": "chang_cooper", "theta": 0.5,
           "interpretation": "MODEL ANALOGY: double-well state variable with a tilt and volatility jump; "
           "NOT a model of real interest rates"}
    return record_run("fp_shock", cfg, metrics, PROV(None, "synthetic macro-rate-shock analogy (no randomness)"))


# ------------------------------------------------------------------ 7. Monte Carlo cross-check
def montecarlo(quick: bool):
    P = SHOCK
    mu, sg = shock_fns(P)
    T_mc = P["t_shock"] + 3.0
    n = 480
    g = fp.Grid(P["xmin"], P["xmax"], n)
    p0 = fp.gaussian_cell_average(g, P["x0"], P["sd0"])
    nt_fp = 1080
    r = fp.solve(mu, sg, p0, g, T_mc, nt_fp, scheme="chang_cooper", breakpoints=[P["t_shock"]])
    N = 40_000 if quick else 200_000
    nsteps = 900 if quick else 1800  # dt = 0.01 / 0.005
    seed = 20260501
    rng = np.random.default_rng(seed)
    x_init = P["x0"] + P["sd0"] * rng.standard_normal(N)
    xT = fp.euler_maruyama_paths(mu, sg, x_init, T_mc, nsteps, rng, P["xmin"], P["xmax"])
    agg = 8  # FP cells per histogram bin
    edges = g.faces[::agg]
    counts, _ = np.histogram(xT, bins=edges)
    prob = r.p[-1].reshape(-1, agg).sum(axis=1) * g.h
    prob = prob / prob.sum()
    exp = N * prob
    # pool bins with expected count < 10 from both tails into the neighbour so chi-square is valid
    keep = exp >= 10
    lo, hi = int(np.argmax(keep)), len(keep) - int(np.argmax(keep[::-1]))
    o_c = np.concatenate(([counts[:lo].sum()], counts[lo:hi], [counts[hi:].sum()])).astype(float)
    e_c = np.concatenate(([exp[:lo].sum()], exp[lo:hi], [exp[hi:].sum()]))
    ok = e_c > 0
    o_c, e_c = o_c[ok], e_c[ok]
    stat = float(((o_c - e_c) ** 2 / e_c).sum())
    dof = int(len(o_c) - 1)
    pval = float(chi2.sf(stat, dof))
    # L1 distance vs its null distribution (multinomial sampling noise only), seeded
    l1_obs = float(np.abs(counts / N - prob).sum())
    nrng = np.random.default_rng(seed + 1)
    null = np.array([np.abs(nrng.multinomial(N, prob) / N - prob).sum() for _ in range(2000)])
    # distribution-free sanity: mean and variance of the MC vs FP
    fpm = fp.moments(g.centers, g.h, r.p[-1])
    se_mean = float(np.sqrt(fpm["var"] / N))
    metrics = {
        "N_paths": N, "n_bins": int(len(counts)), "n_bins_pooled": int(len(o_c)), "chi2": stat, "dof": dof,
        "chi2_over_dof": stat / dof, "chi2_pvalue": pval,
        "l1_observed": l1_obs, "l1_null_mean": float(null.mean()), "l1_null_p95": float(np.quantile(null, 0.95)),
        "l1_fraction_of_null_below": float((null < l1_obs).mean()),
        "fp_mean": fpm["mean"], "mc_mean": float(xT.mean()), "mean_diff_in_se": float((xT.mean() - fpm["mean"]) / se_mean),
        "fp_var": fpm["var"], "mc_var": float(xT.var()),
        "bin_centers": 0.5 * (edges[1:] + edges[:-1]), "bin_width": float(edges[1] - edges[0]),
        "mc_density": counts / (N * (edges[1] - edges[0])), "fp_density": prob / (edges[1] - edges[0]),
        "mc_density_se": np.sqrt(np.maximum(counts, 1)) / (N * (edges[1] - edges[0])),
    }
    cfg = {**P, "T_mc": T_mc, "n": n, "nt_fp": nt_fp, "N": N, "em_steps": nsteps, "em_dt": T_mc / nsteps,
           "cells_per_bin": agg, "min_expected_count_per_bin": 10, "null_draws": 2000}
    return record_run("fp_montecarlo", cfg, metrics,
                      PROV(seed, "Euler-Maruyama endpoints vs FP density at fixed time (shock scenario)"))


def run(quick: bool) -> list[dict]:
    recs = []
    for f in (ou_validation, convergence, positivity, absorbing, double_well, shock, montecarlo):
        t0 = time.time()
        recs.append(f(quick))
        print(f"  {f.__name__:14s} {time.time() - t0:6.1f}s")
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
