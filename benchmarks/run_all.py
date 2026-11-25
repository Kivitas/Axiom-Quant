"""Run every Phase 1 benchmark and record results (JSON) under benchmarks/results/.

All data here is SIMULATED and flagged synthetic=True. Nothing in this file is hand-entered:
figures and docs/RESULTS.md are generated from the JSON records by scripts/build_report.py.

Usage:  python benchmarks/run_all.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.special import ndtri

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.core.rng import spawn
from axiom.mc import greeks as g
from axiom.mc.qmc import brownian_bridge_matrix, incremental_matrix, sobol_owen
from axiom.pde import cn
from axiom.pricing import bs
from axiom.pricing.asian import asian_payoffs, control_variate, geometric_asian_call
from axiom.rmt import core as R
from axiom.stochastic import rough as rb

# (phase prefix, module name): each benchmarks/<prefix>_<name>.py exposes run(quick) -> list[record]
PHASE_MODULES = [
    ("phase2", "fokker_planck"), ("phase2", "ising"), ("phase2", "hawkes"), ("phase2", "schrodinger"),
    ("phase3", "forecasting"), ("phase3", "statespace"), ("phase3", "var_family"),
    ("phase3", "bayes_dsge"), ("phase3", "backtest_risk"),
    ("phase4", "wasserstein"), ("phase4", "fisher_geometry"), ("phase4", "rmt_real"),
    ("phase4", "tda"), ("phase4", "signatures"),
    ("phase5", "decide_data"), ("phase5", "execution"), ("phase5", "portfolio"),
    ("phase5", "arlo_head"), ("phase5", "rhen_engine"), ("phase5", "rhen_scaleup"),
    ("phase5", "decision_pipeline"), ("phase5", "risk_gate"),
    ("phase6", "lob_engine"), ("phase6", "lob_formal"),
    ("phase7", "qfin"), ("phase7", "tnet"), ("phase7", "games"), ("phase7", "gaugeqft"),
]

PROV = lambda seed, note="": Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=seed, note=note)  # noqa: E731


# ------------------------------------------------------------------ 1. MC convergence
def mc_convergence(quick: bool):
    S0, K, r, sig, T, n = 100.0, 100.0, 0.05, 0.2, 1.0, 16
    ms = list(range(6, 13 if quick else 17))
    R_ = 20 if quick else 50
    A_inc, A_bb = incremental_matrix(n, T), brownian_bridge_matrix(n, T)
    geo_exact = geometric_asian_call(S0, K, r, sig, T, n)

    def est_from_z(z, A, cv):
        arith, geo = asian_payoffs(z, A, S0, K, r, sig, T)
        return control_variate(arith, geo, geo_exact)[0] if cv else float(arith.mean())

    # reference: QMC + CV, many randomisations (independent of the methods being scored by seed)
    ref_est = []
    for s in range(20):
        u = sobol_owen(19 if not quick else 16, n, seed=90_000 + s)
        ref_est.append(est_from_z(ndtri(u), A_bb, True))
    ref, ref_se = float(np.mean(ref_est)), float(np.std(ref_est, ddof=1) / np.sqrt(len(ref_est)))

    methods = ["pseudo_random", "antithetic", "control_variate", "sobol_bridge", "sobol_incremental", "sobol_bridge_cv"]
    err = {k: [] for k in methods}
    for m in ms:
        N = 2**m
        sq = {k: [] for k in methods}
        for rep in range(R_):
            rng = np.random.default_rng(np.random.SeedSequence([1001, m, rep]))
            z = rng.standard_normal((N, n))
            sq["pseudo_random"].append(est_from_z(z, A_inc, False))
            sq["control_variate"].append(est_from_z(z, A_inc, True))
            zh = rng.standard_normal((N // 2, n))
            a1, _ = asian_payoffs(zh, A_inc, S0, K, r, sig, T)
            a2, _ = asian_payoffs(-zh, A_inc, S0, K, r, sig, T)
            sq["antithetic"].append(float(0.5 * (a1 + a2).mean()))
            u = sobol_owen(m, n, seed=int(np.random.SeedSequence([1002, m, rep]).generate_state(1)[0]))
            zq = ndtri(u)
            sq["sobol_bridge"].append(est_from_z(zq, A_bb, False))
            sq["sobol_incremental"].append(est_from_z(zq, A_inc, False))
            sq["sobol_bridge_cv"].append(est_from_z(zq, A_bb, True))
        for k in methods:
            err[k].append(float(np.sqrt(np.mean((np.array(sq[k]) - ref) ** 2))))
    Ns = [2**m for m in ms]
    slopes = {k: float(np.polyfit(np.log(Ns), np.log(err[k]), 1)[0]) for k in methods}
    cfg = dict(
        S0=S0,
        K=K,
        r=r,
        sigma=sig,
        T=T,
        monitoring_dates=n,
        log2N=ms,
        replications=R_,
        reference="QMC+CV Sobol bridge, 20 randomisations",
    )
    metrics = dict(
        N=Ns,
        rmse=err,
        loglog_slope=slopes,
        reference=ref,
        reference_se=ref_se,
        geometric_exact=geo_exact,
        variance_reduction_vs_pseudo_at_largest_N={
            k: float((err["pseudo_random"][-1] / err[k][-1]) ** 2) for k in methods
        },
    )
    return record_run(
        "mc_convergence", cfg, metrics, PROV(1000, "arithmetic Asian call, equal sample budget per method")
    )


# ------------------------------------------------------------------ 2. Greeks
def greeks_bench(quick: bool):
    S0, r, sig, T = 100.0, 0.03, 0.2, 1.0
    N = 100_000 if quick else 200_000
    strikes = np.linspace(85, 115, 31)
    rng = spawn(2000, 1)[0]
    z = rng.standard_normal(N)
    curves = {"strike": strikes.tolist()}
    names = ("delta", "gamma", "vega")
    for nm in names:
        curves[f"analytic_{nm}"] = []
        curves[f"lr_{nm}_mean"], curves[f"lr_{nm}_se"] = [], []
        curves[f"fd_{nm}_mean"], curves[f"fd_{nm}_se"] = [], []
    for K in strikes:
        lr = g.lr_digital(z, S0, K, r, sig, T)
        fd = g.fd_digital(z, S0, K, r, sig, T, h_rel=0.005)
        ana = (
            bs.digital_delta(S0, K, r, sig, T),
            bs.digital_gamma(S0, K, r, sig, T),
            bs.digital_vega(S0, K, r, sig, T),
        )
        for i, nm in enumerate(names):
            curves[f"analytic_{nm}"].append(float(ana[i]))
            m, se = g.mean_se(lr[i])
            curves[f"lr_{nm}_mean"].append(m)
            curves[f"lr_{nm}_se"].append(se)
            m, se = g.mean_se(fd[i])
            curves[f"fd_{nm}_mean"].append(m)
            curves[f"fd_{nm}_se"].append(se)
    # RMSE vs analytic per bump size at the ATM strike (bias-variance tradeoff of FD)
    K = 100.0
    ref = (bs.digital_delta(S0, K, r, sig, T), bs.digital_gamma(S0, K, r, sig, T), bs.digital_vega(S0, K, r, sig, T))
    h_list = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
    reps = 20 if quick else 40
    rmse = {"h_rel": h_list, "lr": [[], [], []], "fd": {nm: [] for nm in names}}
    base = np.random.SeedSequence(2001)
    lr_runs = [[], [], []]
    fd_runs = {h: [[], [], []] for h in h_list}
    for s in base.spawn(reps):
        zz = np.random.default_rng(s).standard_normal(50_000)
        lr = g.lr_digital(zz, S0, K, r, sig, T)
        for i in range(3):
            lr_runs[i].append(lr[i].mean())
        for h in h_list:
            fd = g.fd_digital(zz, S0, K, r, sig, T, h_rel=h)
            for i in range(3):
                fd_runs[h][i].append(fd[i].mean())
    rmse["lr"] = [float(np.sqrt(np.mean((np.array(lr_runs[i]) - ref[i]) ** 2))) for i in range(3)]
    rmse["fd"] = {
        nm: [float(np.sqrt(np.mean((np.array(fd_runs[h][i]) - ref[i]) ** 2))) for h in h_list]
        for i, nm in enumerate(names)
    }
    # barrier: per-sample std versus number of monitoring dates (honest failure analysis)
    B, Kb = 130.0, 100.0
    bar = {
        "n_dates": [],
        "lr_std_delta": [],
        "fd_std_delta": [],
        "lr_std_gamma": [],
        "fd_std_gamma": [],
        "lr_mean_delta": [],
        "fd_mean_delta": [],
        "lr_se_delta": [],
        "fd_se_delta": [],
    }
    for n in (6, 12, 24, 48):
        zb = spawn(2002 + n, 1)[0].standard_normal((200_000 if not quick else 80_000, n))
        lr = g.lr_barrier(zb, S0, Kb, B, r, sig, T)
        fd = g.fd_barrier(zb, S0, Kb, B, r, sig, T, h_rel=0.01)
        bar["n_dates"].append(n)
        bar["lr_std_delta"].append(float(lr[0].std()))
        bar["fd_std_delta"].append(float(fd[0].std()))
        bar["lr_std_gamma"].append(float(lr[1].std()))
        bar["fd_std_gamma"].append(float(fd[1].std()))
        m, se = g.mean_se(lr[0])
        bar["lr_mean_delta"].append(m)
        bar["lr_se_delta"].append(se)
        m, se = g.mean_se(fd[0])
        bar["fd_mean_delta"].append(m)
        bar["fd_se_delta"].append(se)
    cfg = dict(S0=S0, r=r, sigma=sig, T=T, N=N, strikes="85..115", fd_bump_rel=0.005, barrier=B, barrier_strike=Kb)
    return record_run(
        "greeks",
        cfg,
        dict(digital_curves=curves, fd_bump_rmse_atm=rmse, barrier_variance_vs_dates=bar),
        PROV(2000, "digital call and discretely monitored up-and-out call"),
    )


# ------------------------------------------------------------------ 3. PDE
def pde_bench(quick: bool):
    S0, K, r, sig, T = 100.0, 100.0, 0.05, 0.2, 1.0
    exact = float(bs.call(S0, K, r, sig, T))
    levels = [(100 * 2**k, 50 * 2**k) for k in range(5 if not quick else 4)]
    errs = [abs(cn.call_price(S0, K, r, sig, T, nx=nx, nt=nt)[0] - exact) for nx, nt in levels]
    h = [1.0 / nx for nx, _ in levels]
    slope = float(np.polyfit(np.log(h), np.log(errs), 1)[0])

    # Feynman-Kac: PDE vs path expectation for a local volatility
    def sfn(S, t):
        return 0.25 * (100.0 / S) ** 0.3

    pde_lv = cn.call_price(S0, K, r, 0.25, T, nx=1200, nt=600, sigma_fn=sfn, width_stds=9.0)[0]
    steps, Np = 400, 400_000 if quick else 1_000_000
    dt = T / steps
    rng = spawn(3000, 1)[0]
    x = np.full(Np, np.log(S0))
    for _ in range(steps):
        s = 0.25 * (100.0 / np.exp(x)) ** 0.3
        x += (r - 0.5 * s**2) * dt + s * np.sqrt(dt) * rng.standard_normal(Np)
    pay = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0)
    mc, se = float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(Np))
    cfg = dict(S0=S0, K=K, r=r, sigma=sig, T=T, grids=levels, local_vol="0.25*(100/S)^0.3", mc_paths=Np, mc_steps=steps)
    return record_run(
        "pde",
        cfg,
        dict(
            black_scholes_exact=exact,
            abs_error=errs,
            grid_nx=[nx for nx, _ in levels],
            loglog_slope_vs_h=slope,
            local_vol_pde_price=float(pde_lv),
            local_vol_mc_price=mc,
            local_vol_mc_se=se,
        ),
        PROV(3000, "Crank-Nicolson with Rannacher start-up; Feynman-Kac check vs Euler paths"),
    )


# ------------------------------------------------------------------ 4. RMT
def rmt_bench(quick: bool):
    rng = spawn(4000, 1)[0]
    N, T = 300, 900
    q = N / T
    noise = np.linalg.eigvalsh(R.sample_corr(rng.standard_normal((T, N))))
    f = rng.standard_normal((T, 1))
    strength = 0.3
    planted = np.linalg.eigvalsh(
        R.sample_corr(np.sqrt(1 - strength) * rng.standard_normal((T, N)) + np.sqrt(strength) * f)
    )
    lo, hi = R.mp_edges(q)
    # out-of-sample minimum-variance risk with a known true covariance
    Nn, Tn, reps = 80, 160, 100 if not quick else 40
    r2 = spawn(4001, 1)[0]
    beta = 0.5 + 0.5 * r2.random(Nn)
    idio = 0.5 + r2.random(Nn)
    true = np.outer(beta, beta) + np.diag(idio**2)
    L = np.linalg.cholesky(true)
    realised = {"sample": [], "ledoit_wolf": [], "clip_denoise": []}
    for _ in range(reps):
        X = r2.standard_normal((Tn, Nn)) @ L.T
        S = np.cov(X.T)
        lw, _ = R.ledoit_wolf(X)
        sd = np.sqrt(np.diag(S))
        clip = R.clip_denoise(R.sample_corr(X), Tn) * np.outer(sd, sd)
        for name, Sig in (("sample", S), ("ledoit_wolf", lw), ("clip_denoise", clip)):
            w = R.min_variance_weights(Sig)
            realised[name].append(float(w @ true @ w))
    mv = float(1.0 / np.sum(np.linalg.solve(true, np.ones(Nn))))  # true minimum variance
    summary = {
        k: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in realised.items()
    }
    cfg = dict(N=N, T=T, q=q, planted_factor_strength=strength, portfolio_test=dict(N=Nn, T=Tn, replications=reps))
    return record_run(
        "rmt",
        cfg,
        dict(
            mp_lambda_minus=lo,
            mp_lambda_plus=hi,
            eig_noise=noise,
            eig_planted=planted,
            realised_variance=summary,
            true_minimum_variance=mv,
        ),
        PROV(4000, "pure-noise and one-factor synthetic panels; true covariance known"),
    )


# ------------------------------------------------------------------ 5. rough volatility
def rough_bench(quick: bool):
    n, T = 128, 1.0
    rows = []
    paths = {}
    for H in (0.1, 0.3, 0.5):
        m = rb.RoughBergomi(n_steps=n, T=T, H=H, eta=1.0, rho=0.0, xi0=0.04)
        WH, _ = m.sample_gaussians(3000 if not quick else 1500, spawn(5000 + int(H * 100), 1)[0])
        est = rb.simulate_fbm_increments_var_scaling_H(WH, dt=T / n)
        rows.append(dict(H_true=H, H_estimated=est))
        paths[str(H)] = (WH[:3] - 0).tolist()
    return record_run(
        "rough",
        dict(n_steps=n, T=T, eta=1.0, paths_per_H=3000),
        dict(hurst_recovery=rows, sample_paths=paths, grid=(np.arange(1, n + 1) * T / n).tolist()),
        PROV(5000, "exact Gaussian Volterra simulation; H recovered by variance scaling"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller sample sizes (for CI smoke runs)")
    ap.add_argument("--only", default="", help="comma-separated module names from PHASE_MODULES (skips the Phase 1 runs too)")
    ap.add_argument("--skip-phase1", action="store_true")
    args = ap.parse_args()
    for fn in (() if (args.only or args.skip_phase1) else (mc_convergence, greeks_bench, pde_bench, rmt_bench, rough_bench)):
        t0 = time.time()
        rec = fn(args.quick)
        print(f"{rec['name']:16s} run_id={rec['run_id']}  {time.time() - t0:6.1f}s")

    # Registered phase modules: each benchmarks/<phase>_<name>.py exposes run(quick) -> list[record]
    import importlib

    only = [a for a in args.only.split(",") if a] if args.only else None
    for phase, name in PHASE_MODULES:
        if only and name not in only:
            continue
        t0 = time.time()
        recs = importlib.import_module(f"benchmarks.{phase}_{name}").run(args.quick)
        print(f"{phase + '_' + name:28s} {len(recs)} records  {time.time() - t0:6.1f}s")
