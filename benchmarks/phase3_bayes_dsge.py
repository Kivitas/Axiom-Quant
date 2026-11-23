"""Phase 3 / bayes_dsge: from-scratch HMC + NUTS validation and a small New-Keynesian DSGE estimated with NUTS.

Records written (benchmarks/results/*.json):
  bayes_leapfrog      (synthetic) leapfrog reversibility, volume, eps^2 energy-error scaling
  bayes_validation    (synthetic) NUTS / HMC / RWM on known targets: Gaussians, banana, funnel, logistic, conjugate
  bayes_sbc_conjugate (synthetic) simulation-based calibration of NUTS on a hierarchical normal model
  dsge_solution       (synthetic) QZ vs closed-form solution, determinacy region, IRFs, variance decomposition
  dsge_sim_recovery   (synthetic) NUTS posterior on simulated DSGE data: recovery, contraction, identification, priors
  dsge_sbc            (synthetic) small SBC of the DSGE posterior over prior-drawn datasets
  dsge_real_gm        (REAL)      US 1984Q1-2008Q3 (FRED GDPC1, CPIAUCSL, FEDFUNDS)
  dsge_real_zlbmask   (REAL)      US 1984Q1-2019Q4, policy-rate observation masked in ZLB quarters

Full-run budget is about 4 minutes on a shared 4-core CPU (thin chains and a small SBC are used on purpose; the sizes
are recorded in each record's config).  ``quick=True`` is a smoke run (tens of seconds, dominated by jit compilation).

Usage:  PYTHONPATH=. python benchmarks/phase3_bayes_dsge.py [--quick]
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from axiom.bayes import diagnostics as dg  # noqa: E402
from axiom.bayes import hmc as H  # noqa: E402
from axiom.bayes import nuts as N  # noqa: E402
from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.macro import dsge as D  # noqa: E402

SOURCE = "AXIOM simulators (numpy/scipy/jax)"
SEED = 31337
TRUTH = np.array([1.5, 0.15, 1.5, 0.125, 0.7, 0.6, 0.5, 0.4, 0.5, 0.15, 0.15, 0.5, 2.5, 2.0])  # simulation truth
LAST = {"t": time.time()}


def PROV(seed, note=""):
    return Provenance(synthetic=True, source=SOURCE, seed=seed, note=note)


def _log(msg):
    now = time.time()
    print(f"[bayes_dsge] {msg}  (+{now - LAST['t']:.1f}s)", file=sys.stderr, flush=True)
    LAST["t"] = now


# ============================================================================================ sampler utilities
def run_nuts(target, d, n_chains, n, warm, seed, metric="diag", max_depth=10, q0_scale=1.0, init_inv_metric=None, q0=None):
    rs = []
    for c in range(n_chains):
        rng = np.random.default_rng(seed + 1000 * c)
        start = q0_scale * rng.standard_normal(d) if q0 is None else q0 + q0_scale * rng.standard_normal(d)
        rs.append(
            N.nuts(target, start, n, warm, seed=seed + c, metric=metric, max_depth=max_depth, init_inv_metric=init_inv_metric)
        )
    return rs


def run_rwm(target, d, n_chains, n, warm, seed):
    return [H.rwm(target, np.random.default_rng(seed + c).standard_normal(d), n, warm, seed=seed + c) for c in range(n_chains)]


def agg(rs, names=None, transform=None):
    """Sampler-efficiency summary over chains (min ESS over coordinates; cost = sampling phase only)."""
    x = np.array([r.samples for r in rs])
    if transform is not None:
        x = np.array([[transform(s) for s in ch] for ch in x])
    d = x.shape[2]
    eb = np.array([dg.ess_bulk(x[:, :, j]) for j in range(d)])
    et = np.array([dg.ess_tail(x[:, :, j]) for j in range(d)])
    rh = np.array([dg.rhat(x[:, :, j]) for j in range(d)])
    tsec = sum(r.time_sample for r in rs)
    grads = sum(r.n_grad_sample for r in rs)
    eff = float(np.min(eb))
    return dict(
        ess_bulk_min=eff,
        ess_bulk_median=float(np.median(eb)),
        ess_tail_min=float(np.min(et)),
        rhat_max=float(np.max(rh)),
        n_div=int(sum(r.n_div for r in rs)),
        n_draws=int(x.shape[0] * x.shape[1]),
        ebfmi_min=float(min(dg.ebfmi(r.energy) for r in rs)) if rs[0].name != "rwm" else None,
        mean_leapfrog=float(np.mean([r.n_leapfrog.mean() for r in rs])),
        step_size=float(np.mean([r.step_size for r in rs])),
        accept=float(np.mean([r.accept.mean() for r in rs])),
        max_depth_hits=int(sum(r.extra.get("n_max_depth_hits", 0) for r in rs)),
        sample_seconds=float(tsec),
        warmup_seconds=float(sum(r.time_warmup for r in rs)),
        evals_sample=int(grads),
        ess_per_second=eff / tsec,
        ess_per_eval=eff / grads,
        sampler=rs[0].name,
    )


def moment_check(rs, mean_exact=None, var_exact=None):
    x = np.array([r.samples for r in rs])
    out = {}
    if mean_exact is not None:
        z = []
        for j in range(x.shape[2]):
            e = dg.ess_mean(x[:, :, j])
            z.append((x[:, :, j].mean() - mean_exact[j]) / (x[:, :, j].std(ddof=1) / np.sqrt(e)))
        out["max_abs_z_mean"] = float(np.max(np.abs(z)))
    if var_exact is not None:
        v = x.reshape(-1, x.shape[2]).var(axis=0, ddof=1)
        out["max_rel_err_var"] = float(np.max(np.abs(v / np.asarray(var_exact) - 1)))
        out["rel_err_var_per_coord"] = (v / np.asarray(var_exact) - 1).tolist()
    return out


# ============================================================================================ record 1: leapfrog
def bench_leapfrog(quick):
    cov = H.correlated_gaussian(4, 0.8, 2.0)
    t = H.gaussian_target(cov)
    met = H.Metric.unit(4)
    rng = np.random.default_rng(SEED)
    errs, eps_list = [], np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])
    q0, p0 = rng.standard_normal(4), rng.standard_normal(4)
    for e in eps_list:
        _, _, _, _, dmax = H.integrate(q0, p0, e, int(round(2.0 / e)), t, met)
        errs.append(dmax)
    slope = float(np.polyfit(np.log(eps_list), np.log(errs), 1)[0])
    # reversibility over many random starts and a non-quadratic target (banana)
    ban = H.banana_target()
    mb = H.Metric.unit(2)
    rev = []
    for _k in range(20):
        q, p = rng.standard_normal(2) * np.array([5.0, 1.0]), rng.standard_normal(2)
        q1, p1, *_ = H.integrate(q, p, 0.05, 40, ban, mb)
        q2, p2, *_ = H.integrate(q1, -p1, 0.05, 40, ban, mb)
        rev.append(max(np.max(np.abs(q2 - q)), np.max(np.abs(-p2 - p))))
    # Metropolis acceptance at fixed trajectory length is -> 1 as eps -> 0 (monotone check on the std normal)
    acc = []
    st = H.gaussian_target(np.eye(10))
    for e in (1.0, 0.5, 0.25, 0.1):
        r = H.hmc(st, np.zeros(10), 300 if not quick else 80, 0, seed=1, n_leapfrog=int(round(2.0 / e)), init_eps=e, metric="unit")
        acc.append(float(r.accept.mean()))
    return record_run(
        "bayes_leapfrog",
        dict(eps=eps_list, traj_len=2.0, target="correlated Gaussian d=4 rho=0.8", reversibility_target="banana"),
        dict(max_energy_error=errs, loglog_slope=slope, reversibility_max_error=float(np.max(rev)),
             accept_vs_eps=dict(eps=[1.0, 0.5, 0.25, 0.1], accept=acc)),
        PROV(SEED, "leapfrog integrator checks"),
    )  # fmt: skip


# ============================================================================================ record 2: validation
def bench_validation(quick):
    S = SEED
    nc = 4
    sc = 0.25 if quick else 1.0
    n_nuts, warm = int(700 * sc) or 150, int(350 * sc) or 80
    out = {}

    def pack(name, nuts_rs, rwm_rs=None, hmc_rs=None, **extra):
        rec = {"nuts": agg(nuts_rs), **extra}
        if rwm_rs is not None:
            rec["rwm"] = agg(rwm_rs)
        if hmc_rs is not None:
            rec["hmc"] = agg(hmc_rs)
        out[name] = rec
        return rec

    # ---- standard normals
    for d, n_rwm in ((10, 25000), (100, 15000)):
        t = H.gaussian_target(np.eye(d), f"normal_d{d}")
        rs = run_nuts(t, d, nc, n_nuts, warm, S, "diag")
        rr = run_rwm(t, d, nc, int(n_rwm * sc) or 3000, int(5000 * sc) or 500, S)
        rec = pack(f"normal_d{d}", rs, rr, d=d, check=moment_check(rs, np.zeros(d), np.ones(d)))
        rec["check_rwm"] = moment_check(rr, np.zeros(d), np.ones(d))
    _log("validation: normals")

    # ---- correlated Gaussian: where the metric matters
    d = 20
    cov = H.correlated_gaussian(d, 0.95, 10.0)
    t = H.gaussian_target(cov, "corr_gauss")
    mu0 = np.zeros(d)
    q0s = 3.0
    rs_d = run_nuts(t, d, nc, n_nuts, warm, S, "diag", q0_scale=q0s)
    rs_f = run_nuts(t, d, nc, n_nuts, warm, S, "dense", q0_scale=q0s)
    rh = [H.hmc(t, q0s * np.random.default_rng(S + c).standard_normal(d), n_nuts, warm, seed=S + c, traj_len=1.0, metric="dense") for c in range(nc)]
    rr = run_rwm(t, d, nc, int(40000 * sc) or 4000, int(8000 * sc) or 500, S)
    rec = pack("corr_gauss_d20", rs_d, rr, hmc_rs=rh, d=d, rho=0.95, scale_ratio=10.0,
               check=moment_check(rs_d, mu0, np.diag(cov)))  # fmt: skip
    rec["nuts_dense"] = agg(rs_f)
    rec["check_dense"] = moment_check(rs_f, mu0, np.diag(cov))
    rec["check_rwm"] = moment_check(rr, mu0, np.diag(cov))
    rec["trace"] = dict(
        nuts_dense=rs_f[0].samples[:300, 0].tolist(), rwm=rr[0].samples[:: max(1, len(rr[0].samples) // 300)][:300, 0].tolist()
    )
    rec["trace_note"] = "first 300 NUTS draws vs 300 evenly thinned RWM draws (same number of plotted points, RWM draws are thinned)"
    _log("validation: correlated gaussian")

    # ---- banana
    t = H.banana_target()
    b, s1 = 0.03, 10.0
    var_x2 = 1 + 2 * b**2 * s1**4
    rs = run_nuts(t, 2, nc, n_nuts * 2, warm, S, "diag")
    rr = run_rwm(t, 2, nc, int(50000 * sc) or 4000, int(5000 * sc) or 500, S)
    rec = pack("banana", rs, rr, exact=dict(mean=[0, 0], var=[s1**2, var_x2]),
               check=moment_check(rs, [0, 0], [s1**2, var_x2]))  # fmt: skip
    rec["check_rwm"] = moment_check(rr, [0, 0], [s1**2, var_x2])
    xs = np.concatenate([r.samples for r in rs])
    rec["samples_nuts"] = xs[:: max(1, len(xs) // 1500)].tolist()
    xr = np.concatenate([r.samples for r in rr])
    rec["samples_rwm"] = xr[:: max(1, len(xr) // 1500)].tolist()
    _log("validation: banana")

    # ---- Neal's funnel
    fun = {}
    for centered in (True, False):
        t = H.funnel_target(10, centered=centered)
        rs = run_nuts(t, 10, nc, n_nuts, warm, S, "diag")
        a = agg(rs)
        x = np.concatenate([r.samples for r in rs])
        v = x[:, 0]
        a["v_mean"], a["v_var"] = float(v.mean()), float(v.var())
        a["v_min"] = float(v.min())
        a["frac_v_below_-6"] = float(np.mean(v < -6.0))  # exact: P(N(0,9) < -6) = 0.0228
        a["pct_div"] = 100.0 * a["n_div"] / a["n_draws"]
        a["energy_stats"] = dg.energy_stats(rs[0].energy)
        a["samples"] = x[:: max(1, len(x) // 1500)][:, :2].tolist()
        a["div_points"] = np.concatenate([r.samples[r.divergent][:, :2] for r in rs]).tolist() if a["n_div"] else []
        fun["centered" if centered else "noncentered"] = a
    out["funnel_d10"] = dict(nuts=fun["noncentered"], nuts_centered=fun["centered"], exact={"v_mean": 0.0, "v_var": 9.0, "p_v_below_-6": 0.02275})
    _log("validation: funnel")

    # ---- logistic regression: independent long RWM + Laplace approximation
    rng = np.random.default_rng(S)
    n, dd = 500, 6
    X = np.column_stack([np.ones(n), rng.standard_normal((n, dd - 1))])
    beta = np.array([0.5, 1.0, -0.8, 0.0, 0.4, 0.0])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    t = H.logistic_for(X, y)
    rs = run_nuts(t, dd, nc, n_nuts, warm, S, "diag")
    rr = run_rwm(t, dd, nc, int(25000 * sc) or 3000, int(4000 * sc) or 500, S)
    mode = minimize(lambda b_: -t(b_)[0], np.zeros(dd), jac=lambda b_: -t(b_)[1], method="BFGS").x
    Cl = np.linalg.inv(-t.hessian(mode))
    xn = np.concatenate([r.samples for r in rs])
    xr = np.concatenate([r.samples for r in rr])
    sdn = xn.std(axis=0, ddof=1)
    rec = pack("logistic_d6", rs, rr, n=n, d=dd, truth=beta.tolist())
    rec["compare"] = dict(
        nuts_mean=xn.mean(0).tolist(), rwm_mean=xr.mean(0).tolist(), laplace_mean=mode.tolist(),
        nuts_sd=sdn.tolist(), rwm_sd=xr.std(axis=0, ddof=1).tolist(), laplace_sd=np.sqrt(np.diag(Cl)).tolist(),
        max_abs_mean_diff_nuts_vs_rwm_in_sd=float(np.max(np.abs(xn.mean(0) - xr.mean(0)) / sdn)),
        max_abs_mean_diff_nuts_vs_laplace_in_sd=float(np.max(np.abs(xn.mean(0) - mode) / sdn)),
        max_rel_sd_diff_nuts_vs_rwm=float(np.max(np.abs(sdn / xr.std(axis=0, ddof=1) - 1))),
    )  # fmt: skip
    _log("validation: logistic")

    # ---- conjugate model with exact posterior
    J, tau, sig = 8, 1.0, 1.0
    rng = np.random.default_rng(S + 5)
    mu = rng.standard_normal()
    th = mu + tau * rng.standard_normal(J)
    yy = th + sig * rng.standard_normal(J)
    m, C = H.hier_normal_exact(yy, tau, sig)
    t = H.hier_normal_target(J, tau, sig).bind(jnp.asarray(yy))
    rs = run_nuts(t, J + 1, nc, n_nuts, warm, S, "diag")
    rr = run_rwm(t, J + 1, nc, int(20000 * sc) or 3000, int(3000 * sc) or 500, S)
    rec = pack("conjugate_hier", rs, rr, J=J, check=moment_check(rs, m, np.diag(C)))
    rec["check_rwm"] = moment_check(rr, m, np.diag(C))
    _log("validation: conjugate")
    return record_run(
        "bayes_validation",
        dict(n_chains=nc, nuts_draws=n_nuts, nuts_warmup=warm, quick=quick, note="ESS = min over coordinates of bulk ESS; "
             "cost counts the sampling phase only; RWM 'evals' are log-density evaluations (no gradient)."),
        out,
        PROV(S, "NUTS/HMC/RWM on known targets"),
    )  # fmt: skip


# ============================================================================================ record 3: SBC conjugate
def bench_sbc_conjugate(quick):
    N_ds = 12 if quick else 80
    J, tau, sig, L, nb = 6, 1.0, 1.0, 63, 8
    rng = np.random.default_rng(SEED + 11)
    tgt = H.hier_normal_target(J, tau, sig)
    names = ["mu", "theta_0", "theta_1"]
    ranks = {k: [] for k in names}
    n_div = 0
    for k in range(N_ds):
        mu = rng.standard_normal()
        th = mu + tau * rng.standard_normal(J)
        y = th + sig * rng.standard_normal(J)
        r = N.nuts(tgt.bind(jnp.asarray(y)), np.zeros(J + 1), 252, 150, seed=k, metric="diag")
        n_div += r.n_div
        for nm, tv, col in (("mu", mu, 0), ("theta_0", th[0], 1), ("theta_1", th[1], 2)):
            ranks[nm].append(dg.sbc_rank(tv, dg.thin_to(r.samples[:, col], L)))
    res = {nm: dg.sbc_uniformity(np.array(v), L, nb) for nm, v in ranks.items()}
    for nm in res:
        res[nm]["ranks"] = [int(v) for v in ranks[nm]]
    _log("sbc conjugate")
    return record_run(
        "bayes_sbc_conjugate",
        dict(n_datasets=N_ds, J=J, tau=tau, sigma=sig, L=L, n_bins=nb, draws="252 NUTS draws after 150 warmup, thinned evenly to L=63"),
        dict(per_param=res, total_divergences=n_div),
        PROV(SEED + 11, "SBC: parameters drawn from the prior, data from the model"),
    )  # fmt: skip


# ============================================================================================ record 4: DSGE solution
_stable_root = jax.jit(D.stable_root)


def bench_dsge_solution(quick):
    rng = np.random.default_rng(SEED + 2)
    draws = D.sample_prior(rng, 20 if quick else 100)
    resid, cfdiff, eus = [], [], []
    for th in draws:
        sol = D.solve_qz(th)
        eus.append(sol["eu"])
        resid.append(D.model_residuals(th, sol, n=100))
        ir = np.asarray(D.irf(jnp.asarray(th), 12))
        y = sol["impact"].copy()
        dmax = 0.0
        for h in range(12):
            qz = np.stack([y[0], 4 * y[1], 4 * y[2]])
            dmax = max(dmax, float(np.max(np.abs(qz - ir[h]))))
            y = sol["G1"] @ y
        cfdiff.append(dmax)
    # no-persistence special case
    th0 = TRUTH.copy()
    th0[[4, 5, 6, 7]] = 0.0
    C = D.static_solution(*th0[[0, 1, 2, 3]], *th0[[8, 9, 10]])
    ir0 = np.asarray(D.irf(jnp.asarray(th0), 2))
    static_err = float(np.max(np.abs(ir0[0] - C * np.array([1.0, 4.0, 4.0])[:, None])))
    # determinacy region
    kap = 0.15
    n1, n2 = (25, 13) if quick else (61, 31)
    phi_pi = np.linspace(0.0, 3.0, n1)
    phi_x = np.linspace(0.0, 1.0, n2)
    grids = {}
    for rho_i in (0.0, 0.8):
        code = np.zeros((n2, n1), int)  # 0 explosive/no solution, 1 determinate, 2 indeterminate
        cf = np.zeros((n2, n1), int)
        mism = 0
        near = 0
        cf_dis = 0
        for a, px in enumerate(phi_x):
            for b, pp in enumerate(phi_pi):
                th = TRUTH.copy()
                th[[1, 2, 3, 4]] = [kap, pp, px, rho_i]
                eu = D.solve_qz(th)["eu"]
                code[a, b] = 1 if eu == [1, 1] else (2 if eu[0] == 1 else 0)
                cf[a, b] = int(bool(_stable_root(*th[:5])[2]))
                an = D.taylor_principle_holds(kap, pp, px)
                dist = abs(kap * (pp - 1) + (1 - D.BETA) * px)
                if dist < 1e-9:
                    near += 1  # exactly on the boundary: a unit root, classification is a rounding accident
                else:
                    mism += int(an != (code[a, b] == 1))
                    cf_dis += int((code[a, b] == 1) != bool(cf[a, b]))
        grids[f"rho_i={rho_i}"] = dict(qz_code=code.tolist(), closed_form_determinate=cf.tolist(),
                                       mismatches_vs_analytic=mism, exact_boundary_points_skipped=near,
                                       closed_form_vs_qz_disagreements=cf_dis)  # fmt: skip
    boundary = (1.0 - (1 - D.BETA) * phi_x / kap).tolist()
    # baseline IRFs and decompositions
    ir = np.asarray(D.irf(jnp.asarray(TRUTH), 21))
    f = D.fevd(TRUTH, (1, 4, 8, 20, 40))
    uv = np.asarray(D.unconditional_variance(jnp.asarray(TRUTH)))
    return record_run(
        "dsge_solution",
        dict(truth=TRUTH, names=D.NAMES, beta=D.BETA, kappa_grid=kap, phi_pi_grid=phi_pi, phi_x_grid=phi_x, n_prior_draws=len(draws)),
        dict(
            qz_all_determinate=bool(all(e == [1, 1] for e in eus)),
            max_model_residual=float(max(resid)),
            max_closed_form_vs_qz_irf_diff=float(max(cfdiff)),
            static_case_max_error=static_err,
            determinacy_grids=grids,
            taylor_boundary_phi_pi=boundary,
            irf=ir,
            irf_note="response to one-sd shocks; axes (horizon, [x percent, inflation ann. pp, rate ann. pp], [demand, cost-push, monetary])",
            fevd={str(h): v for h, v in f.items()},
            unconditional_var=uv,
        ),
        PROV(SEED + 2, "model solution checks; no data"),
    )  # fmt: skip


# ============================================================================================ DSGE estimation helpers
def fit_dsge(y, mask, n_chains, warm, n, seed, priors=D.PRIORS, max_depth=8):
    """MAP -> Laplace metric -> NUTS chains started around the mode (jitter 0.3 in unconstrained units)."""
    tg = D.posterior_target(y, mask, priors)
    u0 = D.to_unconstrained(np.array([p.mean + (1.0 if p.transform == "shift1" else 0.0) for p in priors]), priors)
    um, lp = D.map_estimate(tg, u0, maxiter=300)
    M = H.laplace_inv_metric(tg, um)
    rs = run_nuts(tg, len(priors), n_chains, n, warm, seed, "dense", max_depth, 0.3, M, um)
    return tg, um, lp, rs


def constrained(rs, priors=D.PRIORS):
    """Posterior draws in constrained space, shape (chains, draws, n_params)."""
    out = []
    for r in rs:
        out.append(np.asarray([np.asarray(D.to_theta(jnp.asarray(u), priors)[0]) for u in r.samples]))
    return np.array(out)


def prior_moments(priors=D.PRIORS, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    s = np.array([(1.0 if p.transform == "shift1" else 0.0) + p.sample(rng, n) for p in priors]).T
    return s.mean(0), s.var(0), np.percentile(s, [5, 95], axis=0)


def summarise_params(th_ch, priors=D.PRIORS, truth=None):
    """Per-parameter posterior summary and identification (prior-to-posterior contraction)."""
    pm, pv, pq = prior_moments(priors)
    rows = {}
    for j, p in enumerate(priors):
        x = th_ch[:, :, j]
        flat = x.ravel()
        q05, q50, q95 = np.percentile(flat, [5, 50, 95])
        contraction = 1.0 - flat.var() / pv[j]
        row = dict(
            prior_kind=p.kind, prior_mean=p.mean, prior_sd=p.sd, prior_transform=p.transform, prior_why=p.why,
            prior_sd_mc=float(np.sqrt(pv[j])), prior_q05=float(pq[0, j]), prior_q95=float(pq[1, j]),
            post_mean=float(flat.mean()), post_sd=float(flat.std(ddof=1)), q05=float(q05), q50=float(q50), q95=float(q95),
            rhat=dg.rhat(x), ess_bulk=dg.ess_bulk(x), ess_tail=dg.ess_tail(x),
            contraction=float(contraction), sd_ratio=float(flat.std(ddof=1) / np.sqrt(pv[j])),
            mean_shift_in_prior_sd=float((flat.mean() - pm[j]) / np.sqrt(pv[j])),
            weakly_identified=bool(contraction < 0.3),
        )  # fmt: skip
        if truth is not None:
            row["truth"] = float(truth[j])
            row["truth_in_90"] = bool(q05 <= truth[j] <= q95)
            row["z_truth"] = float((truth[j] - flat.mean()) / flat.std(ddof=1))
        rows[p.name] = row
    return rows


def sampler_diag(rs):
    return dict(
        n_div=int(sum(r.n_div for r in rs)),
        ebfmi_min=float(min(dg.ebfmi(r.energy) for r in rs)),
        mean_leapfrog=float(np.mean([r.n_leapfrog.mean() for r in rs])),
        step_size=float(np.mean([r.step_size for r in rs])),
        max_depth_hits=int(sum(r.extra["n_max_depth_hits"] for r in rs)),
        n_chains=len(rs),
        draws_per_chain=int(len(rs[0].samples)),
        warmup=None,
        seconds=float(sum(r.time_sample + r.time_warmup for r in rs)),
        grad_evals=int(sum(r.n_grad_warmup + r.n_grad_sample for r in rs)),
    )


def thin_draws(th_ch, k=400):
    flat = th_ch.reshape(-1, th_ch.shape[2])
    return flat[np.linspace(0, len(flat) - 1, min(k, len(flat))).round().astype(int)]


def alt_priors(priors=D.PRIORS):
    """Alternative prior: each mean moved by +1 prior sd, sd x 1.5 (for the prior-sensitivity check)."""
    from dataclasses import replace

    return tuple(replace(p, mean=p.mean + p.sd, sd=1.5 * p.sd) for p in priors)


_LL: dict = {}


def loglik_target(y, mask):
    """Target of the unconstrained log-likelihood only (no prior), for local identification analysis."""
    if "t" not in _LL:
        def logl(u, yy, mm):
            th, _ = D.to_theta(u)
            return D.loglik(th, yy, mm)

        _LL["t"] = H.Target(logl, D.NP, "dsge_loglik")
    return _LL["t"].bind(jnp.asarray(y), jnp.asarray(mask))


def identification(y, mask, u_at):
    """Eigen-decomposition of the observed information of the log-likelihood (unconstrained coords) at ``u_at``."""
    lt = loglik_target(y, mask)
    Hm = -H.fd_hessian(lt, u_at, 1e-4)
    w, V = np.linalg.eigh(0.5 * (Hm + Hm.T))
    order = np.argsort(w)
    rows = []
    for k in order[:4]:
        load = np.abs(V[:, k])
        top = np.argsort(-load)[:3]
        rows.append(dict(eigenvalue=float(w[k]), top_loadings={D.NAMES[i]: float(V[i, k]) for i in top}))
    return dict(
        eigenvalues=w[order].tolist(),
        condition_number=float(w.max() / max(w.min(), 1e-300)),
        n_nonpositive=int(np.sum(w <= 1e-8)),
        smallest=rows,
        info_diag_by_param=dict(zip(D.NAMES, np.diag(Hm).tolist(), strict=True)),
    )


# ============================================================================================ record 5: simulated recovery
def bench_sim_recovery(quick):
    T = 120
    rng = np.random.default_rng(SEED + 3)
    y = D.simulate(TRUTH, T, rng, burn=0)
    mask = np.ones_like(y)
    nc, warm, n = (2, 100, 100) if quick else (4, 200, 250)
    t0 = time.time()
    tg, um, lp, rs = fit_dsge(y, mask, nc, warm, n, SEED + 3)
    th_ch = constrained(rs)
    rows = summarise_params(th_ch, truth=TRUTH)
    diag = sampler_diag(rs)
    diag["warmup"] = warm
    _log("sim recovery: main fit")
    # identification: curvature of the log-likelihood at the posterior mode
    ident = identification(y, mask, um)
    # prior sensitivity
    ap = alt_priors()
    _, _, _, rs2 = fit_dsge(y, mask, 2, warm - 50, n - 50, SEED + 4, priors=ap)  # 2 shorter chains
    th2 = constrained(rs2, ap)
    sens = {}
    for j, nm in enumerate(D.NAMES):
        f1, f2 = th_ch[:, :, j].ravel(), th2[:, :, j].ravel()
        sens[nm] = dict(
            mean_base=float(f1.mean()), mean_alt=float(f2.mean()), sd_base=float(f1.std(ddof=1)),
            shift_in_post_sd=float((f2.mean() - f1.mean()) / f1.std(ddof=1)),
            alt_prior_mean=ap[j].mean, alt_prior_sd=ap[j].sd,
        )  # fmt: skip
    _log("sim recovery: prior sensitivity")
    n_in = int(sum(r["truth_in_90"] for r in rows.values()))
    return record_run(
        "dsge_sim_recovery",
        dict(truth=TRUTH, names=D.NAMES, T=T, n_chains=nc, warmup=warm, draws=n, seed=SEED + 3,
             init="L-BFGS posterior mode, Laplace metric start, chains jittered 0.3 sd in unconstrained space",
             max_tree_depth=8, alt_prior="mean + 1 prior sd, sd x 1.5 (2 chains, 50 fewer warmup and draws)", wall_seconds=time.time() - t0),
        dict(params=rows, sampler=diag, truth_in_90_count=n_in, n_params=len(rows), identification=ident,
             prior_sensitivity=sens, posterior_draws=thin_draws(th_ch), data=y,
             map_logpost=lp, map_theta=np.asarray(D.to_theta(jnp.asarray(um))[0])),
        PROV(SEED + 3, "DSGE data simulated with known parameters"),
    )  # fmt: skip


# ============================================================================================ record 6: DSGE SBC
def _sbc_one(args):
    k, T, warm, n, L = args
    rng = np.random.default_rng(SEED + 7000 + k)
    th = D.sample_prior(rng, 1)[0]
    y = D.simulate(th, T, rng)
    try:
        tg = D.posterior_target(y)
        u0 = D.to_unconstrained(np.array([p.mean + (1.0 if p.transform == "shift1" else 0.0) for p in D.PRIORS]))
        um, _ = D.map_estimate(tg, u0, maxiter=120)
        M = H.laplace_inv_metric(tg, um)
        r = N.nuts(tg, um + 0.1 * rng.standard_normal(D.NP), n, warm, seed=SEED + k, metric="dense", max_depth=8, init_inv_metric=M)
        thd = np.array([np.asarray(D.to_theta(jnp.asarray(u))[0]) for u in r.samples])
        ranks = [dg.sbc_rank(th[j], dg.thin_to(thd[:, j], L)) for j in range(D.NP)]
        z = [(th[j] - thd[:, j].mean()) / thd[:, j].std(ddof=1) for j in range(D.NP)]
        return dict(ok=True, ranks=ranks, z=z, n_div=r.n_div, truth=th.tolist(), seconds=r.time_sample + r.time_warmup,
                    ess_min=float(min(dg.ess_bulk(thd[None, :, j]) for j in range(D.NP))))  # fmt: skip
    except Exception as e:  # noqa: BLE001  (a failed dataset is reported, not hidden)
        return dict(ok=False, error=repr(e)[:200], truth=th.tolist())


def bench_dsge_sbc(quick, workers):
    T, warm, n, L, nb = 100, (60 if quick else 120), (80 if quick else 160), 63, 8
    N_ds = 4 if quick else 15
    t0 = time.time()
    args = [(k, T, warm, n, L) for k in range(N_ds)]
    if workers <= 1:
        res = [_sbc_one(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_sbc_one, args))
    ok = [r for r in res if r["ok"]]
    failed = [r for r in res if not r["ok"]]
    ranks = np.array([r["ranks"] for r in ok]) if ok else np.zeros((0, D.NP), int)
    per = {}
    for j, nm in enumerate(D.NAMES):
        u = (ranks[:, j] + 0.5) / (L + 1)
        per[nm] = dict(
            ranks=ranks[:, j].tolist(),
            cover50=float(np.mean(np.abs(u - 0.5) < 0.25)),
            cover90=float(np.mean(np.abs(u - 0.5) < 0.45)),
            hist4=np.bincount(ranks[:, j] // ((L + 1) // 4), minlength=4).tolist(),
        )
    pooled = dg.sbc_uniformity(ranks.ravel(), L, nb) if len(ranks) else {}
    allu = (ranks + 0.5) / (L + 1)
    n_int = int(allu.size)
    metrics = dict(
        per_param=per, pooled=pooled, n_ok=len(ok), n_failed=len(failed), failures=[f["error"] for f in failed],
        total_divergences=int(sum(r["n_div"] for r in ok)),
        cover50_all=float(np.mean(np.abs(allu - 0.5) < 0.25)) if n_int else None,
        cover90_all=float(np.mean(np.abs(allu - 0.5) < 0.45)) if n_int else None,
        n_intervals=n_int, ess_min_median=float(np.median([r["ess_min"] for r in ok])) if ok else None,
        mean_seconds_per_dataset=float(np.mean([r["seconds"] for r in ok])) if ok else None,
        z_all=np.array([r["z"] for r in ok]) if ok else [],
    )  # fmt: skip
    _log("dsge sbc")
    return record_run(
        "dsge_sbc",
        dict(n_datasets=N_ds, T=T, warmup=warm, draws=n, L=L, n_bins=nb, workers=workers, wall_seconds=time.time() - t0,
             note="one NUTS chain per dataset, parameters drawn from the PRIOR (Taylor-principle region), ranks on constrained scale; "
                  "draws are autocorrelated (thinned to L=63), so uniformity tests are only sensitive to gross miscalibration"),
        metrics,
        PROV(SEED + 7000, "SBC of DSGE posterior"),
    )  # fmt: skip


# ============================================================================================ real data
DATASETS = ["fred_GDPC1.csv", "fred_CPIAUCSL.csv", "fred_FEDFUNDS.csv"]


def quarterly_us():
    """Quarterly observables from FRED (latest vintage). Missing stays NaN; incomplete quarters are NaN."""
    from axiom.data import fred

    gdp, cpi, ff = fred.series("GDPC1"), fred.series("CPIAUCSL"), fred.series("FEDFUNDS")

    def qmean(s):
        g = s.resample("QS").agg(["mean", "count"])
        return g["mean"].where(g["count"] == 3)

    import pandas as pd

    df = pd.DataFrame(
        {"dy": 100 * np.log(gdp).diff(), "pi": 400 * np.log(qmean(cpi)).diff(), "i": qmean(ff)}
    )
    return df


def window(df, start, end, zlb_mask=False, zlb_thresh=0.25):
    w = df.loc[start:end]
    if w.isna().any().any():
        raise ValueError(f"missing observations inside window {start}..{end}: {w.isna().sum().to_dict()}")
    y = w[["dy", "pi", "i"]].to_numpy(float)
    mask = np.ones_like(y)
    if zlb_mask:
        mask[:, 2] = (y[:, 2] > zlb_thresh).astype(float)
    return w.index, y, mask


def ppc_stats(y):
    """Statistics of a (T,3) array with NaN for unobserved entries: means, sds, lag-1 autocorrelations, cross-correlations."""
    s = {}
    nm = ["dy", "pi", "i"]
    for k in range(3):
        v = y[:, k]
        s[f"mean_{nm[k]}"] = np.nanmean(v)
        s[f"sd_{nm[k]}"] = np.nanstd(v, ddof=1)
        a, b = v[1:], v[:-1]
        ok = np.isfinite(a) & np.isfinite(b)
        s[f"ac1_{nm[k]}"] = np.corrcoef(a[ok], b[ok])[0, 1]
    for a_, b_ in ((0, 1), (1, 2), (0, 2)):
        ok = np.isfinite(y[:, a_]) & np.isfinite(y[:, b_])
        s[f"corr_{nm[a_]}_{nm[b_]}"] = np.corrcoef(y[ok, a_], y[ok, b_])[0, 1]
    return s


def innovations(theta, y, mask):
    """Standardised one-step-ahead Kalman prediction errors at ``theta`` (observed entries only)."""
    T, R, Z, d, valid = (np.asarray(v) for v in D.obs_matrices(jnp.asarray(theta)))
    S = R @ R.T
    P = np.asarray(D.lyapunov(jnp.asarray(T), jnp.asarray(S)))
    a = np.zeros(T.shape[0])
    out = np.full(y.shape, np.nan)
    for t in range(len(y)):
        m = mask[t] > 0
        Zt = Z[m]
        v = y[t, m] - d[m] - Zt @ a
        F = Zt @ P @ Zt.T
        if m.any():
            Lc = np.linalg.cholesky(F)
            out[t, m] = np.linalg.solve(Lc, v)  # whitened innovations (unit variance, uncorrelated across series)
            K = P @ Zt.T @ np.linalg.inv(F)
            a = a + K @ v
            P = P - K @ Zt @ P
        a = T @ a
        P = T @ P @ T.T + S
    return out


def bench_real(name, df, start, end, zlb_mask, quick, note):
    idx, y, mask = window(df, start, end, zlb_mask)
    nc, warm, n = (2, 100, 100) if quick else (4, 200, 250)
    t0 = time.time()
    tg, um, lp, rs = fit_dsge(y, mask, nc, warm, n, SEED + 50)
    th_ch = constrained(rs)
    rows = summarise_params(th_ch)
    diag = sampler_diag(rs)
    diag["warmup"] = warm
    draws = thin_draws(th_ch, 300 if not quick else 60)
    rng = np.random.default_rng(SEED + 51)
    # posterior bands for IRFs and FEVD
    irfs = np.asarray(D.irf_batch(jnp.asarray(draws), 21))
    bands = np.percentile(irfs, [5, 16, 50, 84, 95], axis=0)
    fe = {}
    ir40 = np.asarray(D.irf_batch(jnp.asarray(draws[:100]), 40))
    for h in (1, 4, 8, 20, 40):
        v = np.sum(ir40[:, :h] ** 2, axis=1)
        fe[str(h)] = np.mean(v / v.sum(axis=2, keepdims=True), axis=0)
    # posterior predictive check (data-sized replications, same missing pattern)
    rep = D.simulate_batch(draws, len(y), rng)
    rep[:, mask == 0] = np.nan
    yobs = np.where(mask > 0, y, np.nan)
    obs_s = ppc_stats(yobs)
    rep_s = [ppc_stats(r) for r in rep]
    ppc = {}
    for k, v in obs_s.items():
        r = np.array([s[k] for s in rep_s])
        p_hi = float(np.mean(r >= v))
        ppc[k] = dict(observed=float(v), rep_mean=float(r.mean()), rep_q05=float(np.percentile(r, 5)), rep_q95=float(np.percentile(r, 95)),
                      p_upper=p_hi, p_two_sided=float(2 * min(p_hi, 1 - p_hi)))  # fmt: skip
    th_mean = draws.mean(0)
    inn = innovations(th_mean, y, mask)
    inn_stats = {}
    for k, nm in enumerate(["dy", "pi", "i"]):
        v = inn[:, k]
        ok = np.isfinite(v)
        vv = v[ok]
        ac = float(np.corrcoef(vv[1:], vv[:-1])[0, 1]) if len(vv) > 3 else None
        inn_stats[nm] = dict(sd=float(vv.std(ddof=1)), ac1=ac, n=int(ok.sum()), ac1_se=float(1 / np.sqrt(ok.sum())),
                             max_abs=float(np.max(np.abs(vv))))  # fmt: skip
    # identification at the posterior mean (local information)
    ident = identification(y, mask, um)
    # an extra, cheap model-fit statistic: log-likelihood at the posterior mean
    ll_mean = float(D.loglik(jnp.asarray(th_mean), jnp.asarray(y), jnp.asarray(mask)))
    prov = provenance_for(
        DATASETS, note=f"US quarterly {start}..{end}; FRED latest vintage (pinned hashes); no pretrained model, no look-ahead model"
    )
    rec = record_run(
        name,
        dict(
            window=[str(start), str(end)], n_obs=len(y), series=dict(dy="100*dlog(GDPC1), quarterly", pi="400*dlog(quarterly avg CPIAUCSL)",
                                                                   i="quarterly avg FEDFUNDS, percent p.a."),
            zlb_rule=("policy-rate observation masked (skipped by the Kalman filter, not filled) when quarterly average FEDFUNDS <= 0.25"
                      if zlb_mask else "none (window ends before the zero lower bound)"),
            n_missing_rate=int((mask[:, 2] == 0).sum()), n_chains=nc, warmup=warm, draws=n, seed=SEED + 50,
            beta_fixed=D.BETA, names=D.NAMES, note=note, wall_seconds=time.time() - t0,
            data_caveat="latest-vintage (revised) GDP: the estimates use data not available in real time; leakage is not an issue "
                        "for a model fitted in-sample, but this is not a real-time forecasting exercise",
        ),
        dict(
            dates=[str(d_.date()) for d_ in idx], data=y, mask=mask, params=rows, sampler=diag, identification=ident,
            irf_bands=bands, irf_band_quantiles=[5, 16, 50, 84, 95], fevd_post_mean=fe, ppc=ppc,
            innovations=inn_stats, loglik_at_post_mean=ll_mean, posterior_draws=draws,
            n_weak=int(sum(r["weakly_identified"] for r in rows.values())),
            weak_params=[k for k, r in rows.items() if r["weakly_identified"]],
        ),
        prov,
    )  # fmt: skip
    _log(f"real data {name}")
    return rec


# ============================================================================================ entry point
def run(quick: bool) -> list[dict]:
    workers = int(os.environ.get("AXIOM_WORKERS", "3"))
    recs = []
    LAST["t"] = time.time()
    recs.append(bench_leapfrog(quick))
    _log("leapfrog")
    recs.append(bench_validation(quick))
    recs.append(bench_sbc_conjugate(quick))
    recs.append(bench_dsge_solution(quick))
    _log("dsge solution")
    recs.append(bench_sim_recovery(quick))
    recs.append(bench_dsge_sbc(quick, 1 if quick else workers))
    try:
        df = quarterly_us()
        recs.append(bench_real("dsge_real_gm", df, "1984-01-01", "2008-07-01", False, quick,
                               "Great Moderation window before the zero lower bound"))  # fmt: skip
        recs.append(bench_real("dsge_real_zlbmask", df, "1984-01-01", "2019-10-01", True, quick,
                               "Longer pre-pandemic window; ZLB-quarter rate observations masked"))  # fmt: skip
    except Exception as e:  # noqa: BLE001  data unavailable (offline and cold cache): report, never fabricate
        print(f"[bayes_dsge] REAL-DATA PART SKIPPED: {e!r}", file=sys.stderr)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    out = run(a.quick)
    print(f"done: {[r['name'] for r in out]} in {time.time() - t_start:.0f}s")
