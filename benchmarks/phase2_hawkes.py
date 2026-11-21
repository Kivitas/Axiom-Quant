"""Phase 2 / Hawkes: validation of the exponential-kernel Hawkes toolkit + stylized-facts scorecard.

All data are SIMULATED (synthetic=True). Records written (benchmarks/results/*.json):
  hawkes_validation  - sample path, simulator-vs-theory checks, time-change goodness-of-fit and Q-Q data
  hawkes_estimation  - MLE consistency in T, Wald coverage, bootstrap SE check, near-critical degradation,
                       goodness-of-fit power (rejection rates) under misspecification
  stylized_facts     - model-by-fact scorecard pass rates over seeds (GBM, Heston, rough Bergomi, Hawkes counts)

Usage:  PYTHONPATH=. python benchmarks/phase2_hawkes.py [--quick]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.stochastic import hawkes as hk
from axiom.stochastic import stylized_facts as sf
from axiom.stochastic.rough import RoughBergomi

SOURCE = "AXIOM simulators (numpy/scipy)"
BASE_SEED = 20260
THETA = dict(mu=0.5, alpha=0.6, beta=1.0)  # n = 0.6, stationary intensity 1.25


def PROV(seed, note=""):
    return Provenance(synthetic=True, source=SOURCE, seed=seed, note=note)


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, *key]))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def _pmap(fn, args, workers):
    if workers <= 1 or len(args) < 2:
        return [fn(a) for a in args]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        return list(ex.map(fn, args, chunksize=max(1, len(args) // (4 * workers))))


# ------------------------------------------------------------------------------------------ workers
def _fit_rep(a):
    """a = (key tuple, mu, alpha, beta, T). Simulate (cluster) and fit; returns estimates, SEs, coverage flags."""
    key, mu, alpha, beta, T = a
    rng = _rng(*key)
    t = hk.simulate_cluster(mu, alpha, beta, T, rng)
    try:
        f = hk.fit_mle(t, T)
    except (ValueError, RuntimeError):
        return dict(ok=False)
    truth = dict(mu=mu, alpha=alpha, beta=beta, n=alpha / beta)
    out = dict(ok=True, converged=f.converged, N=int(t.size), valid_se=bool(np.isfinite(f.se["n"])))
    for k in ("mu", "alpha", "beta", "n"):
        est = getattr(f, k)
        lo, hi = f.ci(k)
        out[k] = est
        out["se_" + k] = f.se[k]
        out["cov_" + k] = bool(lo <= truth[k] <= hi) if np.isfinite(lo) else None
    return out


def _gof_rep(a):
    """a = (key, kind, kw, T). kind in {'true','lomax','poisson_sin'}; returns KS/LB p-values after fitting."""
    key, kind, kw, T = a
    rng = _rng(*key)
    if kind == "true":
        t = hk.simulate_cluster(THETA["mu"], THETA["alpha"], THETA["beta"], T, rng)
    elif kind == "lomax":
        sh, sc = kw["shape"], kw["scale"]
        t = hk.simulate_cluster(0.3, 0.7, 1.0, T, rng, delay_sampler=lambda r, k: r.pareto(sh, k) * sc)
    elif kind == "poisson_sin":
        per = kw["period"]
        t = hk.simulate_inhomogeneous_poisson(lambda s: 1.0 + 0.95 * np.sin(2 * np.pi * s / per), 1.95, T, rng)
    else:
        raise ValueError(kind)
    f = hk.fit_mle(t, T, with_se=False)
    g = hk.gof_time_change(t, T, f.mu, f.alpha, f.beta)
    return dict(ks_p=g["ks_pvalue"], lb_p=g["ljung_box_p"], n=f.n, N=int(t.size))


def _boot_rep(a):
    key, T, B = a
    rng = _rng(*key)
    t = hk.simulate_cluster(THETA["mu"], THETA["alpha"], THETA["beta"], T, rng)
    f = hk.fit_mle(t, T)
    bs = hk.parametric_bootstrap(f, B, rng)
    return dict(
        hessian_se_n=f.se["n"],
        boot_sd_n=float(np.std(bs["n"], ddof=1)),
        hessian_se_beta=f.se["beta"],
        boot_sd_beta=float(np.std(bs["beta"], ddof=1)),
        failed=int(bs["failed"]),
    )


def _downsample(x, m=400):
    x = np.asarray(x)
    if len(x) <= m:
        return x
    return x[np.linspace(0, len(x) - 1, m).astype(int)]


# ------------------------------------------------------------------------------------------ validation
def hawkes_validation(quick: bool, workers: int):
    mu, alpha, beta = THETA["mu"], THETA["alpha"], THETA["beta"]
    n = alpha / beta
    # ---- (1) sample path
    Tp = 40.0
    ev = hk.simulate_thinning(mu, alpha, beta, Tp, _rng(1), burn_in=30.0)
    grid = np.linspace(0, Tp, 2001)
    lam = hk.intensity_at(grid, ev, mu, alpha, beta)
    # ---- (2) simulators vs theory
    T, R = 20.0, (300 if quick else 4000)
    sims = {}
    cnt = {}
    for name, sim, k in (("thinning", hk.simulate_thinning, 2), ("cluster", hk.simulate_cluster, 3)):
        rng = _rng(k)
        c = np.array([len(sim(mu, alpha, beta, T, rng)) for _ in range(R)], float)
        cnt[name] = c
        sims[name] = dict(count_mean=c.mean(), count_se=c.std(ddof=1) / np.sqrt(R), count_var=c.var(ddof=1))
    exact = hk.expected_count(mu, alpha, beta, T)
    for name in sims:
        sims[name]["z_vs_exact"] = (sims[name]["count_mean"] - exact) / sims[name]["count_se"]
    ks2 = stats.ks_2samp(cnt["thinning"], cnt["cluster"])
    # stationary mean intensity (burn-in), both simulators
    Ts, Rs = 200.0, (60 if quick else 400)
    stat = {}
    for name, sim, k in (("thinning", hk.simulate_thinning, 4), ("cluster", hk.simulate_cluster, 5)):
        rng = _rng(k)
        r = np.array([len(sim(mu, alpha, beta, Ts, rng, burn_in=60.0)) / Ts for _ in range(Rs)])
        stat[name] = dict(mean=r.mean(), se=r.std(ddof=1) / np.sqrt(Rs))
    # inter-arrival time two-sample KS (first 50 gaps pooled from stationary-ish runs)
    gaps = {}
    for name, sim, k in (("thinning", hk.simulate_thinning, 6), ("cluster", hk.simulate_cluster, 7)):
        rng = _rng(k)
        g = [np.diff(sim(mu, alpha, beta, 100.0, rng, burn_in=40.0)) for _ in range(30 if quick else 150)]
        gaps[name] = np.concatenate(g)
    ks_gap = stats.ks_2samp(gaps["thinning"], gaps["cluster"])
    # ---- (3) time-change GOF with Q-Q data: true model and two misspecified generators
    Tg = 500.0 if quick else 3000.0
    cases = {}
    specs = {
        "true_exp_hawkes": ("true", {}),
        "lomax_kernel": ("lomax", dict(shape=1.2, scale=0.02)),
        "periodic_poisson_P25": ("poisson_sin", dict(period=25.0)),
    }
    for i, (nm, (kind, kw)) in enumerate(specs.items()):
        rng = _rng(10 + i)
        if kind == "true":
            t = hk.simulate_cluster(mu, alpha, beta, Tg, rng)
        elif kind == "lomax":
            t = hk.simulate_cluster(0.3, 0.7, 1.0, Tg, rng, delay_sampler=lambda r, k, kw=kw: r.pareto(kw["shape"], k) * kw["scale"])
        else:
            t = hk.simulate_inhomogeneous_poisson(
                lambda s, kw=kw: 1.0 + 0.95 * np.sin(2 * np.pi * s / kw["period"]), 1.95, Tg, rng
            )
        f = hk.fit_mle(t, Tg)
        g = hk.gof_time_change(t, Tg, f.mu, f.alpha, f.beta)
        cases[nm] = dict(
            kind=kind,
            kwargs=kw,
            fit=f.to_dict(),
            n_events=int(t.size),
            ks_stat=g["ks_stat"],
            ks_pvalue=g["ks_pvalue"],
            lb_pvalue=g["ljung_box_p"],
            lag1_z=g["lag1_autocorr_z"],
            tau_mean=g["tau_mean"],
            tau_var=g["tau_var"],
            qq_theoretical=_downsample(g["qq_theoretical"]),
            qq_empirical=_downsample(g["qq_empirical"]),
        )
    cfg = dict(
        params=THETA, branching_ratio=n, path_T=Tp, sim_window_T=T, sim_reps=R, stationary_T=Ts, stationary_reps=Rs,
        gof_T=Tg, burn_in=60.0,
    )
    metrics = dict(
        path=dict(events=ev, grid=grid, intensity=lam, stationary_intensity=hk.stationary_intensity(mu, alpha, beta)),
        simulators=dict(
            exact_expected_count=exact,
            per_simulator=sims,
            count_ks2_stat=ks2.statistic,
            count_ks2_pvalue=ks2.pvalue,
            gap_ks2_pvalue=ks_gap.pvalue,
            gap_ks2_n=[len(gaps["thinning"]), len(gaps["cluster"])],
        ),
        stationary=dict(target=hk.stationary_intensity(mu, alpha, beta), per_simulator=stat),
        gof=cases,
    )
    return record_run(
        "hawkes_validation", cfg, metrics,
        PROV(BASE_SEED, "exp-kernel Hawkes: simulators vs closed forms, time-change GOF incl. misspecified generators"),
    )


# ------------------------------------------------------------------------------------------ estimation
def _summ(vals, truth):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    return dict(
        mean=v.mean(), bias=v.mean() - truth, sd=v.std(ddof=1), rmse=float(np.sqrt(np.mean((v - truth) ** 2))), count=len(v)
    )


def hawkes_estimation(quick: bool, workers: int):
    mu, alpha, beta = THETA["mu"], THETA["alpha"], THETA["beta"]
    truth = dict(mu=mu, alpha=alpha, beta=beta, n=alpha / beta)
    # ---- consistency in T
    Ts = [100, 200] if quick else [125, 250, 500, 1000, 2000, 4000]
    R = 3 if quick else 40
    cons = {}
    for T in Ts:
        res = _pmap(_fit_rep, [((100, int(T), r), mu, alpha, beta, float(T)) for r in range(R)], workers)
        res = [x for x in res if x["ok"]]
        cons[int(T)] = {k: _summ([x[k] for x in res], truth[k]) for k in ("mu", "alpha", "beta", "n")}
        cons[int(T)]["mean_se_n"] = float(np.nanmean([x["se_n"] for x in res]))
        cons[int(T)]["not_converged"] = int(sum(not x["converged"] for x in res))
        cons[int(T)]["reps"] = len(res)
    # ---- coverage of 95% Wald CIs at T=1000
    Tc, Rc = (200.0, 6) if quick else (1000.0, 200)
    res = _pmap(_fit_rep, [((200, r), mu, alpha, beta, Tc) for r in range(Rc)], workers)
    res = [x for x in res if x["ok"]]
    cov = {}
    for k in ("mu", "alpha", "beta", "n"):
        flags = [x["cov_" + k] for x in res if x["cov_" + k] is not None]
        lo, hi = wilson(int(sum(flags)), len(flags))
        cov[k] = dict(coverage=float(np.mean(flags)), wilson_lo=lo, wilson_hi=hi, n_reps=len(flags))
    cov["invalid_se"] = int(sum(not x["valid_se"] for x in res))
    cov["SD_over_meanSE_n"] = float(np.std([x["n"] for x in res], ddof=1) / np.nanmean([x["se_n"] for x in res]))
    # ---- parametric bootstrap SE check
    Tb, D, B = (150.0, 1, 4) if quick else (1000.0, 8, 30)
    bres = _pmap(_boot_rep, [((300, d), Tb, B) for d in range(D)], workers)
    boot = dict(
        T=Tb, datasets=D, B=B,
        hessian_se_n=[x["hessian_se_n"] for x in bres],
        boot_sd_n=[x["boot_sd_n"] for x in bres],
        hessian_se_beta=[x["hessian_se_beta"] for x in bres],
        boot_sd_beta=[x["boot_sd_beta"] for x in bres],
        failed=int(sum(x["failed"] for x in bres)),
        mean_ratio_boot_over_hessian_n=float(np.mean([x["boot_sd_n"] / x["hessian_se_n"] for x in bres])),
    )
    # ---- near-critical degradation: fix stationary intensity at 1 (mu = 1-n, beta=1), T fixed
    ns = [0.3, 0.9] if quick else [0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97]
    Tn, Rn = (200.0, 4) if quick else (1000.0, 40)
    Tn2, Rn2 = (100.0, 4) if quick else (250.0, 60)  # short window: fewer relaxation times 1/(beta(1-n))

    def near_sweep(T_, R_, tag):
        out = {}
        for n_ in ns:
            res = _pmap(_fit_rep, [((400, tag, int(n_ * 1000), r), 1.0 - n_, n_, 1.0, T_) for r in range(R_)], workers)
            res = [x for x in res if x["ok"]]
            tr = dict(mu=1.0 - n_, alpha=n_, beta=1.0, n=n_)
            entry = {k: _summ([x[k] for x in res], tr[k]) for k in ("mu", "beta", "n")}
            flags = [x["cov_n"] for x in res if x["cov_n"] is not None]
            lo, hi = wilson(int(sum(flags)), len(flags))
            entry["coverage_n"] = dict(coverage=float(np.mean(flags)), wilson_lo=lo, wilson_hi=hi, n_reps=len(flags))
            entry["mean_se_n"] = float(np.nanmean([x["se_n"] for x in res]))
            entry["invalid_se"] = int(sum(not x["valid_se"] for x in res))
            entry["not_converged"] = int(sum(not x["converged"] for x in res))
            entry["mean_events"] = float(np.mean([x["N"] for x in res]))
            out[n_] = entry
        return out

    near = near_sweep(Tn, Rn, 0)
    near_short = near_sweep(Tn2, Rn2, 1)
    # ---- GOF power: rejection rate at 5% for KS and Ljung-Box on tau
    Tg = 200.0 if quick else 2000.0
    Rg = 3 if quick else 30
    scen = {
        "null_true_model": ("true", {}),
        "lomax_shape1.5_scale0.5": ("lomax", dict(shape=1.5, scale=0.5)),
        "lomax_shape1.2_scale0.02": ("lomax", dict(shape=1.2, scale=0.02)),
        "poisson_sin_period5": ("poisson_sin", dict(period=5.0)),
        "poisson_sin_period25": ("poisson_sin", dict(period=25.0)),
        "poisson_sin_period100": ("poisson_sin", dict(period=100.0)),
    }
    gof = {}
    for i, (nm, (kind, kw)) in enumerate(scen.items()):
        res = _pmap(_gof_rep, [((500, i, r), kind, kw, Tg) for r in range(Rg)], workers)
        ksr = int(sum(x["ks_p"] < 0.05 for x in res))
        lbr = int(sum(x["lb_p"] < 0.05 for x in res))
        gof[nm] = dict(
            reps=len(res), ks_reject_rate=ksr / len(res), ks_reject_wilson=wilson(ksr, len(res)),
            lb_reject_rate=lbr / len(res), lb_reject_wilson=wilson(lbr, len(res)),
            median_ks_p=float(np.median([x["ks_p"] for x in res])), median_events=float(np.median([x["N"] for x in res])),
        )
    cfg = dict(params=THETA, consistency_T=Ts, consistency_reps=R, coverage_T=Tc, coverage_reps=Rc, bootstrap=dict(T=Tb, D=D, B=B),
               near_critical_n=ns, near_critical_T=Tn, near_critical_reps=Rn, near_critical_short_T=Tn2, near_critical_short_reps=Rn2, near_critical_design="beta=1, mu=1-n (stationary intensity 1)",
               gof_T=Tg, gof_reps=Rg, gof_scenarios={k: dict(kind=v[0], **v[1]) for k, v in scen.items()})
    metrics = dict(truth=truth, consistency=cons, coverage=cov, bootstrap=boot, near_critical=near, near_critical_short=near_short, gof_power=gof)
    return record_run("hawkes_estimation", cfg, metrics, PROV(BASE_SEED, "MLE consistency/coverage/near-critical/GOF power"))


# ------------------------------------------------------------------------------------------ stylized facts
def _wilson_dict(k, n):
    lo, hi = wilson(int(k), int(n))
    return dict(rate=float(k / n), wilson_lo=lo, wilson_hi=hi, n=int(n))


def stylized_facts_run(quick: bool, workers: int):
    P = 12 if quick else 200  # seeds (independent paths) per model
    n_days = 252 if quick else 1008
    dt = 1.0 / 252.0
    hest = sf.HestonSpec()  # kappa=2, theta=0.04, xi=0.4, rho=-0.7, v0=theta
    rb = dict(H=0.1, eta=1.5, rho=-0.7, xi0=0.04)
    hw = dict(mu=0.2, alpha=0.09, beta=0.1, jump_sd=0.3)  # n=0.9, mean 2 events/bin, decay time 1/(beta(1-n)) = 100 bins
    gbm = dict(mu=0.05, sigma=0.2)
    t0 = time.time()
    model = RoughBergomi(n_days, n_days * dt, rb["H"], rb["eta"], rb["rho"], rb["xi0"])
    series = {
        "GBM (Gaussian RW)": sf.gbm_returns(P, n_days, dt, gbm["mu"], gbm["sigma"], _rng(900)),
        "Heston (rho=-0.7)": sf.heston_returns(P, n_days, dt, hest, _rng(901)),
        "rough Bergomi (H=0.1, rho=-0.7)": sf.rbergomi_returns(model, P, _rng(902)),
        "Hawkes counts (n=0.9)": sf.hawkes_count_returns(P, n_days, hw["mu"], hw["alpha"], hw["beta"], hw["jump_sd"], _rng(903)),
    }
    out = {}
    for name, R in series.items():
        sc = [sf.scorecard(r) for r in R]
        facts = {}
        for f in sf.FACTS:
            passes = sum(s[f]["passed"] for s in sc)
            facts[f] = _wilson_dict(passes, len(sc))

        def col(f, k, sc=sc):
            return np.array([s[f][k] for s in sc], float)

        acf_abs = np.mean([sf.acf(np.abs(r - r.mean()), 50) for r in R], axis=0)
        gam = col("vol_clustering", "powerlaw_gamma")
        kb = {h: np.array([s["agg_gaussianity"]["kurtosis_by_horizon"][h] for s in sc]) for h in (1, 5, 20)}
        out[name] = dict(
            facts=facts,
            mean_facts_passed=float(np.mean([s["n_passed"] for s in sc])),
            stats=dict(
                excess_kurtosis_mean=float(col("heavy_tails", "excess_kurtosis").mean()),
                excess_kurtosis_sd=float(col("heavy_tails", "excess_kurtosis").std(ddof=1)),
                hill_alpha_mean=float(np.nanmean(col("heavy_tails", "hill_alpha"))),
                hill_alpha_sd=float(np.nanstd(col("heavy_tails", "hill_alpha"), ddof=1)),
                robust_lb_pass_rate=float(np.mean(col("no_autocorr", "robust_lb_p") > 0.05)),
                classical_lb_pass_rate=float(np.mean([s["no_autocorr"]["classical_lb_pass"] for s in sc])),
                acf_abs_lag1_mean=float(col("vol_clustering", "acf_abs_lag1").mean()),
                acf_abs_lag20_mean=float(col("vol_clustering", "acf_abs_lag20").mean()),
                powerlaw_gamma_mean=float(np.nanmean(gam)) if np.isfinite(gam).any() else None,
                powerlaw_gamma_valid=int(np.isfinite(gam).sum()),
                leverage_mean_corr=float(col("leverage", "mean_corr_r_r2").mean()),
                leverage_mean_corr_sd=float(col("leverage", "mean_corr_r_r2").std(ddof=1)),
                kurt_h1=float(kb[1].mean()),
                kurt_h5=float(kb[5].mean()),
                kurt_h20=float(kb[20].mean()),
            ),
            acf_abs_mean=acf_abs,
        )
    cfg = dict(
        seeds_per_model=P, n_periods=n_days, dt=dt, heston=dict(kappa=hest.kappa, theta=hest.theta, xi=hest.xi, rho=hest.rho, v0=hest.v0, substeps=4),
        rbergomi=dict(rb, n_steps=n_days, note="one grid step per day, S0=1, r=0; Cholesky-exact Volterra, left-point Euler spot"),
        hawkes=hw, gbm=gbm, facts=list(sf.FACTS), source=sf.CITATION,
        criteria="see docstring of axiom.stochastic.stylized_facts (fixed before running; no tuning to force passes)",
    )
    metrics = dict(models=out, lags=list(range(1, 51)), facts=list(sf.FACTS), seconds=time.time() - t0)
    return record_run(
        "stylized_facts", cfg, metrics,
        PROV(BASE_SEED, "model-by-fact checklist on SIMULATED returns; fact list after Cont (2001), UNVERIFIED; not market evidence"),
    )


# ------------------------------------------------------------------------------------------ entry point
def run(quick: bool) -> list[dict]:
    workers = 1 if quick else max(1, min(4, os.cpu_count() or 1))
    recs = []
    for fn in (hawkes_validation, hawkes_estimation, stylized_facts_run):
        t = time.time()
        recs.append(fn(quick, workers))
        print(f"{fn.__name__}: {time.time() - t:.1f}s", flush=True)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
