"""Phase 3 / statespace: Kalman filter, GARCH family, Markov switching, unit-root tests; synthetic validation and
real-data applications.

Records written (benchmarks/results/*.json). SYNTHETIC (simulated, known truth):
  statespace_kalman_validation, statespace_kalman_recovery, statespace_garch_validation, statespace_garch_recovery,
  statespace_ms_validation, statespace_ms_recovery, statespace_unitroot
REAL DATA (axiom.data only, synthetic=False; latest vintage of the pinned files, see each record's config):
  statespace_real_garch (Fama-French daily market excess return), statespace_real_msgdp (Markov switching on GDP growth and
  industrial production vs the NBER indicator), statespace_real_uc (trend-cycle decomposition of log real GDP vs CBO
  potential), statespace_real_unitroot (ADF/KPSS on macro-financial series).

statsmodels and arch are used ONLY as independent cross-checks of the own implementations.

Usage:  PYTHONPATH=. python benchmarks/phase3_statespace.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.econometrics import garch as G
from axiom.econometrics import kalman as K
from axiom.econometrics import regime_switching as R
from axiom.econometrics import unitroot as U

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

SOURCE = "AXIOM simulators (numpy/scipy)"
BASE_SEED = 30303


def PROV(seed, note=""):
    return Provenance(synthetic=True, source=SOURCE, seed=seed, note=note)


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, *key]))


def _key(*parts) -> int:
    return sum(ord(c) * (i + 1) for i, c in enumerate("".join(map(str, parts)))) % 100000


def _sim_model(mdl, truth):
    """Simulation copy of a model with a proper (non-diffuse) initial state; filtering uses ``mdl.build``."""
    m = mdl.build(truth)
    if m.n_diffuse:
        return K.StateSpace(m.Z, m.H, m.T, m.Q, m.a1, np.eye(m.m), m.R, m.c, m.d)
    return m


def nn(x):
    """JSON-safe scalar/array: non-finite -> None."""
    if isinstance(x, (list, tuple)):
        return [nn(v) for v in x]
    if isinstance(x, np.ndarray):
        return [nn(v) for v in x.tolist()]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    print(f"  {fn.__name__}: {time.time() - t:.1f}s", flush=True)
    return r


# ==============================================================================================================
# 1. Kalman filter
# ==============================================================================================================


def kalman_validation(quick: bool) -> dict:
    import statsmodels.api as sm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = _rng(1)
    n = 120 if quick else 300
    out = {}
    # --- local level with missing observations
    th = np.array([1.0, 0.5])
    ll_m = K.LocalLevel()
    mod = ll_m.build(th)
    y, a_true = K.simulate(_sim_model(ll_m, th), n, rng)
    y[[10, 11, 40, 41, 42, n - 1]] = np.nan
    fr = K.kalman_filter(mod, y)
    sm_ = K.kalman_smoother(mod, y)
    rts = K.rts_smoother(K.LocalLevel().build(th), y)  # RTS on the large-variance prior: pinv, so only roughly comparable
    uc = sm.tsa.UnobservedComponents(y.ravel(), "llevel").smooth(th)
    fc_m = K.forecast(mod, fr, 5)
    fc_s = uc.get_forecast(5)
    out["local_level_nan"] = {
        "n": n, "n_missing": int(np.isnan(y).sum()),
        "loglik_own": fr.loglik, "loglik_statsmodels": float(uc.llf), "loglik_absdiff": abs(fr.loglik - float(uc.llf)),
        "fast_vs_generic_absdiff": abs(ll_m.loglik(th, y) - fr.loglik),
        "smoothed_state_maxabs": float(np.abs(sm_.a[:, 0] - uc.smoothed_state[0]).max()),
        "smoothed_var_maxabs": float(np.abs(sm_.V[:, 0, 0] - uc.smoothed_state_cov[0, 0]).max()),
        "filtered_state_maxabs": float(np.abs(fr.a_filt[:, 0] - uc.filtered_state[0]).max()),
        "forecast_mean_maxabs": float(np.abs(fc_m["mean"][:, 0] - fc_s.predicted_mean).max()),
        "forecast_var_maxabs": float(np.abs(fc_m["var"][:, 0] - fc_s.var_pred_mean).max()),
        "dk_vs_rts_maxabs_nondiffuse": float(
            np.abs(
                K.kalman_smoother(K.AR1Noise().build([0.6, 1.0, 0.5, 0.0]), y).a
                - K.rts_smoother(K.AR1Noise().build([0.6, 1.0, 0.5, 0.0]), y).a
            ).max()
        ),
        "rts_diffuse_maxabs": float(np.abs(rts.a[:, 0] - sm_.a[:, 0]).max()),
        "kappa": ll_m.kappa,
    }
    # demo series for the figure: filtered vs smoothed states with bands, true level shown
    yd, ad = K.simulate(_sim_model(ll_m, th), 120, _rng(5))
    yd[[30, 31, 32, 33, 34, 80]] = np.nan
    frd, smd = K.kalman_filter(mod, yd), K.kalman_smoother(mod, yd)
    out["demo"] = {
        "y": nn(yd[:, 0]), "truth": nn(ad[:, 0]), "filtered_mean": nn(frd.a_filt[:, 0]), "filtered_sd": nn(np.sqrt(frd.P_filt[:, 0, 0])),
        "smoothed_mean": nn(smd.a[:, 0]), "smoothed_sd": nn(np.sqrt(smd.V[:, 0, 0])), "params": th.tolist(),
        "coverage_smoothed_95": float(np.mean(np.abs(smd.a[1:, 0] - ad[1:, 0]) <= 1.96 * np.sqrt(smd.V[1:, 0, 0]))),
    }
    # --- AR(1) + noise, stationary start
    thA = np.array([0.8, 0.6, 0.4, 0.0])
    mA = K.AR1Noise().build(thA)
    yA, _ = K.simulate(mA, n, rng)
    ucA = sm.tsa.UnobservedComponents(yA.ravel(), level=False, irregular=True, autoregressive=1).smooth([thA[2], thA[1], thA[0]])
    frA, smA = K.kalman_filter(mA, yA), K.kalman_smoother(mA, yA)
    out["ar1_plus_noise"] = {
        "loglik_own": frA.loglik, "loglik_statsmodels": float(ucA.llf), "loglik_absdiff": abs(frA.loglik - float(ucA.llf)),
        "smoothed_state_maxabs": float(np.abs(smA.a[:, 0] - ucA.smoothed_state[0]).max()),
    }
    # --- ARMA(1,1)
    arma = K.ARMA(1, 1)
    thR = np.array([0.6, 0.3, 1.2, 0.5])
    yR, _ = K.simulate(arma.build(thR), n, rng)
    ll_own = arma.loglik(thR, yR)
    ll_sm = float(SARIMAX(yR.ravel() - 0.5, order=(1, 0, 1), trend="n").loglike([0.6, 0.3, 1.2]))
    fit_own = K.fit_mle(arma, yR)
    fit_sm = SARIMAX(yR.ravel(), order=(1, 0, 1), trend="c").fit(disp=0)
    out["arma11"] = {
        "loglik_own": ll_own, "loglik_statsmodels": ll_sm, "loglik_absdiff": abs(ll_own - ll_sm),
        "mle_loglik_own": fit_own.loglik, "mle_loglik_statsmodels": float(fit_sm.llf),
        "mle_loglik_diff_own_minus_sm": fit_own.loglik - float(fit_sm.llf),
        "mle_params_own": fit_own.params, "mle_se_own": dict(zip(arma.names, nn(fit_own.se), strict=True)),
        "mle_ar_ma_statsmodels": [float(fit_sm.params[1]), float(fit_sm.params[2])],
        "mle_se_statsmodels_ar_ma": [float(fit_sm.bse[1]), float(fit_sm.bse[2])],
    }
    # --- local linear trend (two diffuse states)
    thT = np.array([0.5, 0.2, 0.02])
    llt = K.LocalLinearTrend()
    mT = llt.build(thT)
    yT, _ = K.simulate(_sim_model(llt, thT), n, rng)
    ucT = sm.tsa.UnobservedComponents(yT.ravel(), "lltrend").smooth(thT)
    frT, smT = K.kalman_filter(mT, yT), K.kalman_smoother(mT, yT)
    out["local_linear_trend"] = {
        "loglik_own": frT.loglik, "loglik_statsmodels": float(ucT.llf), "loglik_absdiff": abs(frT.loglik - float(ucT.llf)),
        "smoothed_level_maxabs": float(np.abs(smT.a[:, 0] - ucT.smoothed_state[0]).max()),
        "smoothed_slope_maxabs": float(np.abs(smT.a[:, 1] - ucT.smoothed_state[1]).max()),
    }
    # --- simulation smoother: draws have the smoothed mean and covariance
    rngs = _rng(2)
    ns = 300 if quick else 600
    draws = K.simulation_smoother(mA, yA[:60], ns, rngs)
    sm60 = K.kalman_smoother(mA, yA[:60])
    z_mean = (draws.mean(0)[:, 0] - sm60.a[:, 0]) / np.sqrt(sm60.V[:, 0, 0] / ns)
    out["simulation_smoother"] = {
        "n_draws": ns, "mean_z_max_abs": float(np.abs(z_mean).max()), "mean_z_rms": float(np.sqrt(np.mean(z_mean**2))),
        "var_ratio_mean": float(np.mean(draws.var(0, ddof=1)[:, 0] / sm60.V[:, 0, 0])),
    }
    # --- innovations are white under the true model (rejection rate) and not under a misspecified one
    reps = 25 if quick else 120
    rej_true, rej_wrong = 0, 0
    rg = _rng(3)
    for _ in range(reps):
        yy, _a = K.simulate(mA, 200, rg)
        z = K.kalman_filter(mA, yy).std_resid[:, 0]
        rej_true += K.ljung_box(z, 10)[1] < 0.05
        zz = K.kalman_filter(K.LocalLevel().build([0.5, 0.5]), yy).std_resid[1:, 0]  # random-walk model for an AR(0.8) signal
        rej_wrong += K.ljung_box(zz, 10)[1] < 0.05
    lo, hi = wilson(int(rej_true), reps)
    out["innovation_whiteness"] = {
        "reps": reps, "lags": 10, "size_true_model": rej_true / reps, "size_true_wilson95": [lo, hi],
        "rejection_misspecified_local_level": rej_wrong / reps,
    }
    # --- forecast interval coverage under the true model
    rg = _rng(4)
    reps = 40 if quick else 200
    hs = (1, 3, 6, 12)
    hit = {h: 0 for h in hs}
    ml = K.LocalLevel().build(th)
    for _ in range(reps):
        yy, _a = K.simulate(_sim_model(K.LocalLevel(), th), 100 + 12, rg)
        f = K.forecast(ml, K.kalman_filter(ml, yy[:100]), 12)
        for h in hs:
            hit[h] += f["lower"][h - 1, 0] <= yy[100 + h - 1, 0] <= f["upper"][h - 1, 0]
    out["forecast_coverage"] = {"reps": reps, "level": 0.95, "coverage": {str(h): hit[h] / reps for h in hs}}
    return record_run(
        "statespace_kalman_validation",
        {"quick": quick, "seed": BASE_SEED, "n": n, "crosscheck": "statsmodels UnobservedComponents / SARIMAX at identical parameters",
         "true": {"local_level": th.tolist(), "ar1_noise": thA.tolist(), "arma11": thR.tolist(), "lltrend": thT.tolist()}},
        out,
        PROV(BASE_SEED, "known-parameter simulations; statsmodels used only as an independent cross-check"),
    )


def kalman_recovery(quick: bool) -> dict:
    R_ = 10 if quick else 40
    cases = {
        "local_level": (K.LocalLevel(), np.array([1.0, 0.3]), [100, 300, 1000] if not quick else [100, 300]),
        "ar1_noise": (K.AR1Noise(), np.array([0.8, 0.5, 0.5, 0.0]), [200, 600] if not quick else [200]),
    }
    res = {}
    for name, (mdl, truth, Ts) in cases.items():
        res[name] = {"truth": dict(zip(mdl.names, truth.tolist(), strict=True)), "by_T": {}}
        for T in Ts:
            rg = _rng(10, T, len(truth))
            est, cov, fails, hess_bad = [], [], 0, 0
            for _ in range(R_):
                y, _a = K.simulate(_sim_model(mdl, truth), T, rg)
                try:
                    f = K.fit_mle(mdl, y, starts=mdl.start_values(y)[:2], maxiter=100)
                except (ValueError, np.linalg.LinAlgError):
                    fails += 1
                    continue
                est.append(f.theta)
                if f.hessian_ok:
                    cov.append(np.abs(f.theta - truth) <= 1.96 * f.se)
                else:
                    hess_bad += 1
            est = np.array(est)
            cov = np.array(cov)
            row = {}
            for i, nm in enumerate(mdl.names):
                c = int(cov[:, i].sum()) if len(cov) else 0
                lo, hi = wilson(c, len(cov))
                row[nm] = {
                    "mean": float(est[:, i].mean()), "bias": float(est[:, i].mean() - truth[i]),
                    "bias_se": float(est[:, i].std(ddof=1) / math.sqrt(len(est))),
                    "rmse": float(np.sqrt(np.mean((est[:, i] - truth[i]) ** 2))),
                    "coverage95": c / max(len(cov), 1), "coverage_wilson95": [lo, hi],
                }
            res[name]["by_T"][str(T)] = {"reps": R_, "fit_failures": fails, "hessian_not_pd": hess_bad, "params": row}
    return record_run(
        "statespace_kalman_recovery",
        {"quick": quick, "reps": R_, "seed": BASE_SEED, "wald_interval": "estimate +/- 1.96 delta-method SE from numerical Hessian"},
        res,
        PROV(BASE_SEED, "exact Gaussian MLE of known-parameter simulations"),
    )


# ==============================================================================================================
# 2. GARCH
# ==============================================================================================================

GARCH_TRUTH = {
    ("garch", "normal"): dict(mu=0.05, omega=0.05, alpha=0.08, beta=0.9),
    ("garch", "t"): dict(mu=0.05, omega=0.05, alpha=0.08, beta=0.9, nu=6.0),
    ("gjr", "normal"): dict(mu=0.05, omega=0.04, alpha=0.03, gamma=0.1, beta=0.9),
    ("gjr", "t"): dict(mu=0.05, omega=0.03, alpha=0.03, gamma=0.1, beta=0.9, nu=7.0),
    ("egarch", "normal"): dict(mu=0.05, omega=0.02, alpha=0.12, gamma=-0.08, beta=0.97),
    ("egarch", "t"): dict(mu=0.05, omega=0.02, alpha=0.12, gamma=-0.08, beta=0.97, nu=7.0),
}


def _arch_fit(y, kind, dist):
    from arch import arch_model

    am = arch_model(
        y, mean="Constant", vol="EGARCH" if kind == "egarch" else "GARCH", p=1, o=0 if kind == "garch" else 1, q=1,
        dist="normal" if dist == "normal" else "t",
    )  # fmt: skip
    return am.fit(disp="off", cov_type="robust")


def garch_validation(quick: bool) -> dict:
    n = 1500 if quick else 4000
    out = {"crosscheck": {}, "formulas": {}}
    for (kind, dist), th in GARCH_TRUTH.items():
        y, _s2 = G.simulate_garch(kind, th, n, _rng(20, _key(kind, dist)), dist)
        mine = G.fit_garch(y, kind, dist)
        ar = _arch_fit(y, kind, dist)
        # order of arch's parameters equals ours (mu, omega, alpha, [gamma], beta, [nu])
        pa = ar.params.values
        sa = ar.std_err.values
        out["crosscheck"][f"{kind}-{dist}"] = {
            "n": n, "loglik_own": mine.loglik, "loglik_arch": float(ar.loglikelihood),
            "loglik_diff_own_minus_arch": mine.loglik - float(ar.loglikelihood),
            "param_maxabs_diff": float(np.abs(mine.theta - pa).max()),
            "param_max_diff_in_se": float(np.max(np.abs(mine.theta - pa) / sa)),
            "robust_se_maxrel_diff": float(np.max(np.abs(mine.se_robust - sa) / sa)),
            "params_own": mine.params, "params_arch": dict(zip(mine.names, pa.tolist(), strict=True)),
            "robust_se_own": dict(zip(mine.names, nn(mine.se_robust), strict=True)),
            "robust_se_arch": dict(zip(mine.names, sa.tolist(), strict=True)),
            "boundary": mine.boundary, "converged": mine.converged,
            "persistence_own": mine.persistence,
        }
    # unconditional variance, persistence, and multi-step forecast closed forms against long simulation
    nl = 40000 if quick else 400000
    for (kind, dist), th in GARCH_TRUTH.items():
        if kind == "egarch" and dist == "t":
            continue
        y, s2 = G.simulate_garch(kind, th, nl, _rng(21, _key(kind, dist)), dist)
        uv = G.unconditional_variance(kind, th, dist)
        # standard error of the sample mean of sigma2 via batch means
        bm = s2[: (nl // 100) * 100].reshape(100, -1).mean(1)
        out["formulas"][f"{kind}-{dist}"] = {
            "uncond_var_formula": uv, "sim_mean_sigma2": float(s2.mean()), "sim_mean_se_batch": float(bm.std(ddof=1) / 10),
            "z": float((s2.mean() - uv) / (bm.std(ddof=1) / 10)), "persistence": G.persistence(kind, th), "n": nl,
        }
    # forecast closed form vs Monte Carlo
    fc = {}
    nsim = 20000 if quick else 400000
    for (kind, dist), th in GARCH_TRUTH.items():
        if kind == "egarch" and dist == "t":
            continue
        s2n = 1.0 if kind != "egarch" else 2.0
        cf = G.forecast_variance(kind, th, dist, s2n, 20)
        mc = G.forecast_variance_sim(kind, th, dist, s2n, 20, nsim, _rng(22, _key(kind, dist)))
        fc[f"{kind}-{dist}"] = {"s2_next": s2n, "closed": cf[[0, 4, 9, 19]].tolist(), "monte_carlo": mc[[0, 4, 9, 19]].tolist(),
                                "max_rel_diff": float(np.max(np.abs(mc / cf - 1))), "horizons": [1, 5, 10, 20]}
    out["forecast_closed_vs_mc"] = fc
    out["egarch_t_infinite_variance"] = {
        "uncond_var": nn(G.unconditional_variance("egarch", GARCH_TRUTH[("egarch", "t")], "t")),
        "h2_forecast": nn(G.forecast_variance("egarch", GARCH_TRUTH[("egarch", "t")], "t", 1.0, 2)[1]),
        "note": "E exp(s|z|) diverges for Student-t z, so E[sigma2] is infinite for EGARCH-t",
    }
    return record_run(
        "statespace_garch_validation",
        {"quick": quick, "seed": BASE_SEED, "n": n, "truth": {f"{k}-{d}": v for (k, d), v in GARCH_TRUTH.items()},
         "arch_version": __import__("arch").__version__},
        out,
        PROV(BASE_SEED, "known-parameter simulations; arch used only as an independent cross-check"),
    )


def garch_recovery(quick: bool) -> dict:
    R_ = 10 if quick else 50
    cases = [("garch", "normal"), ("gjr", "t")]
    Ts = [500, 2000] if quick else [500, 2000, 6000]
    res = {"by_model": {}}
    for kind, dist in cases:
        th = GARCH_TRUTH[(kind, dist)]
        names = G.names_for(kind, dist)
        truth = np.array([th[k] for k in names])
        res["by_model"][f"{kind}-{dist}"] = {"truth": th, "by_T": {}}
        for T in Ts:
            rg = _rng(30, T, len(truth))
            est, cov_r, n_se_ok, n_bound, bad_stat = [], [], 0, 0, 0
            for _ in range(R_):
                y, _s = G.simulate_garch(kind, th, T, rg, dist)
                f = G.fit_garch(y, kind, dist)
                est.append(f.theta)
                n_bound += bool(f.boundary)
                bad_stat += f.persistence >= 1
                if np.all(np.isfinite(f.se_robust)):
                    n_se_ok += 1
                    cov_r.append(np.abs(f.theta - truth) <= 1.96 * f.se_robust)
            est, cov_r = np.array(est), np.array(cov_r)
            row = {}
            for i, nm in enumerate(names):
                c = int(cov_r[:, i].sum()) if len(cov_r) else 0
                row[nm] = {
                    "bias": float(est[:, i].mean() - truth[i]), "bias_se": float(est[:, i].std(ddof=1) / math.sqrt(len(est))),
                    "rmse": float(np.sqrt(np.mean((est[:, i] - truth[i]) ** 2))),
                    "coverage95_robust": c / max(len(cov_r), 1), "coverage_wilson95": list(wilson(c, len(cov_r))),
                }
            res["by_model"][f"{kind}-{dist}"]["by_T"][str(T)] = {
                "reps": R_, "se_available": n_se_ok, "boundary_solutions": int(n_bound), "persistence_ge_1": int(bad_stat), "params": row,
            }
    # iid Gaussian data: alpha should be ~ 0 (GARCH not identified)
    Rn = 20 if quick else 100
    Tn = 1000
    rg = _rng(31)
    al, be, tvals, llr = [], [], [], []
    for _ in range(Rn):
        y = 0.05 + rg.standard_normal(Tn)
        f = G.fit_garch(y, "garch", "normal")
        al.append(f.params["alpha"])
        be.append(f.params["beta"])
        # LR test of alpha = beta = 0 against the constant-variance Gaussian model (non-standard null distribution)
        ll0 = float(np.sum(stats.norm.logpdf(y, y.mean(), y.std())))
        llr.append(2 * (f.loglik - ll0))
        se = f.se_robust[2]
        if np.isfinite(se) and se > 0:
            tvals.append(f.params["alpha"] / se)
    al, llr = np.array(al), np.array(llr)
    res["iid_gaussian_null"] = {
        "T": Tn, "reps": Rn, "alpha_hat_mean": float(al.mean()), "alpha_hat_median": float(np.median(al)),
        "alpha_hat_q95": float(np.quantile(al, 0.95)), "alpha_hat_max": float(al.max()),
        "share_alpha_below_0p02": float(np.mean(al < 0.02)), "beta_hat_median": float(np.median(be)),
        "share_robust_t_gt_1p96": float(np.mean(np.array(tvals) > 1.96)) if tvals else None,
        "lr_median": float(np.median(llr)), "lr_q95": float(np.quantile(llr, 0.95)), "lr_gt_5p99_share": float(np.mean(llr > 5.99)),
        "note": "H0: constant variance. alpha=0 is on the boundary and beta is unidentified, so Wald/LR have non-standard laws",
    }
    return record_run(
        "statespace_garch_recovery",
        {"quick": quick, "reps": R_, "Ts": Ts, "seed": BASE_SEED, "interval": "estimate +/- 1.96 sandwich SE"},
        res,
        PROV(BASE_SEED, "known-parameter simulations; QMLE, sandwich SEs"),
    )


# ==============================================================================================================
# 3. Markov switching
# ==============================================================================================================


def ms_validation(quick: bool) -> dict:
    import statsmodels.api as sm

    out = {}
    rg = _rng(40)
    # two regimes, mean+variance
    P2 = np.array([[0.95, 0.05], [0.10, 0.90]])
    mu2, s22 = np.array([-1.0, 1.0]), np.array([2.0, 0.5])
    n = 300 if quick else 500
    y, s = R.simulate_ms(n, mu2, s22, P2, rg)
    fh = R.hamilton_filter(y, mu2, s22, P2)
    smo = R.kim_smoother(fh["filt"], fh["pred"], P2)
    mod = sm.tsa.MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    p_sm = [P2[0, 0], P2[1, 0], mu2[0], mu2[1], s22[0], s22[1]]
    sm_ll = float(mod.loglike(p_sm))
    rr = mod.smooth(p_sm)
    est = R.fit_markov_switching(y, 2, "both")
    sm_fit = mod.fit(disp=0, search_reps=10, search_scale=0.5, em_iter=10)
    out["two_regime_fixed_params"] = {
        "n": n, "loglik_own": fh["loglik"], "loglik_statsmodels": sm_ll, "loglik_absdiff": abs(fh["loglik"] - sm_ll),
        "filtered_prob_maxabs": float(np.abs(rr.filtered_marginal_probabilities[:, 0] - fh["filt"][:, 0]).max()),
        "smoothed_prob_maxabs": float(np.abs(rr.smoothed_marginal_probabilities[:, 0] - smo[:, 0]).max()),
        "viterbi_accuracy": float(np.mean(R.viterbi(y, mu2, s22, P2) == s)),
        "smoothed_accuracy": float(np.mean(smo.argmax(1) == s)),
        "filtered_accuracy": float(np.mean(fh["filt"].argmax(1) == s)),
    }
    out["two_regime_mle"] = {
        "loglik_own_em": R.fit_em(y, 2, "both").loglik, "loglik_own_mle": est.loglik, "loglik_statsmodels_fit": float(sm_fit.llf),
        "own_minus_statsmodels": est.loglik - float(sm_fit.llf),
        "mu_own": est.mu, "sigma2_own": est.sigma2, "P_diag_own": np.diag(est.P), "mu_true": mu2, "sigma2_true": s22,
        "expected_duration_own": est.durations, "expected_duration_true": R.expected_durations(P2),
        "se": est.se, "converged": est.converged,
    }
    # label switching: likelihood is invariant to relabelling, ordering fixes it
    perm = [1, 0]
    ll_perm = R.hamilton_filter(y, mu2[perm], s22[perm], P2[np.ix_(perm, perm)])["loglik"]
    out["label_switching"] = {
        "loglik_original_labels": fh["loglik"], "loglik_swapped_labels": ll_perm, "absdiff": abs(fh["loglik"] - ll_perm),
        "fit_mu_ordered_ascending": bool(np.all(np.diff(est.mu) > 0)),
    }
    # three regimes: statsmodels loglik at fixed params
    P3 = np.array([[0.93, 0.05, 0.02], [0.04, 0.92, 0.04], [0.02, 0.06, 0.92]])
    mu3, s23 = np.array([-2.0, 0.0, 2.5]), np.array([1.0, 0.6, 1.2])
    y3, s3 = R.simulate_ms(n, mu3, s23, P3, rg)
    fh3 = R.hamilton_filter(y3, mu3, s23, P3)
    mod3 = sm.tsa.MarkovRegression(y3, k_regimes=3, trend="c", switching_variance=True)
    names = mod3.param_names
    pv = []
    for nm in names:
        if nm.startswith("p["):
            i, j = int(nm[2]), int(nm[5])  # 'p[i->j]' = P(S_t=i | S_{t-1}=j)
            pv.append(P3[i, j])
        elif nm.startswith("const"):
            pv.append(mu3[int(nm[6])])
        else:
            pv.append(s23[int(nm[7])])
    sm_ll3 = float(mod3.loglike(pv))
    e3 = R.fit_markov_switching(y3, 3, "both", n_starts=8, se=False)
    out["three_regime"] = {
        "n": n, "loglik_own_fixed": fh3["loglik"], "loglik_statsmodels_fixed": sm_ll3, "loglik_absdiff": abs(fh3["loglik"] - sm_ll3),
        "mle_loglik": e3.loglik, "mle_mu": e3.mu, "mle_sigma2": e3.sigma2, "mle_durations": e3.durations,
        "viterbi_accuracy_true_params": float(np.mean(R.viterbi(y3, mu3, s23, P3) == s3)),
        "accuracy_estimated_params_best_perm": R.best_permutation_accuracy(s3, e3.smooth.argmax(1), 3)[0],
        "aic_k2_vs_k3_on_3regime_data": [R.fit_markov_switching(y3, 2, "both", se=False).aic, e3.aic],
    }
    # variance-only switching, mean-only switching: log-likelihood vs statsmodels at fixed params
    mod_v = sm.tsa.MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True, switching_trend=False)
    pv = [P2[0, 0], P2[1, 0], 0.1, 2.0, 0.5]
    out["variance_only"] = {
        "loglik_own": R.hamilton_filter(y, [0.1, 0.1], [2.0, 0.5], P2)["loglik"], "loglik_statsmodels": float(mod_v.loglike(pv)),
    }
    out["variance_only"]["absdiff"] = abs(out["variance_only"]["loglik_own"] - out["variance_only"]["loglik_statsmodels"])
    # ROC AUC implementation against sklearn
    from sklearn.metrics import roc_auc_score

    out["auc_check"] = {"own": R.roc_auc(smo[:, 0], s == 0), "sklearn": float(roc_auc_score(s == 0, smo[:, 0]))}
    return record_run(
        "statespace_ms_validation",
        {"quick": quick, "seed": BASE_SEED, "n": n, "crosscheck": "statsmodels MarkovRegression at identical parameters"},
        out,
        PROV(BASE_SEED, "known-parameter simulations; statsmodels used only as an independent cross-check"),
    )


def ms_recovery(quick: bool) -> dict:
    R_ = 6 if quick else 12
    T = 400
    seps = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    P = np.array([[0.95, 0.05], [0.08, 0.92]])
    res = {"mean_switching": [], "variance_switching": [], "three_regime": {}}
    # (a) accuracy vs separation (mean-switching, common sigma = 1): d = (mu1 - mu0)/sigma
    for d in seps:
        rg = _rng(50, int(d * 10))
        acc_est, acc_orc, acc_maj, mu_err, hit_floor, conv, ll_gap = [], [], [], [], 0, 0, []
        for _ in range(R_):
            y, s = R.simulate_ms(T, [-d / 2, d / 2], [1.0, 1.0], P, rg)
            try:
                f = R.fit_em(y, 2, "mean", n_starts=4, seed=int(rg.integers(1_000_000)))
            except ValueError:
                continue
            acc_est.append(R.best_permutation_accuracy(s, f.smooth.argmax(1), 2)[0])
            fo = R.hamilton_filter(y, [-d / 2, d / 2], [1.0, 1.0], P)
            acc_orc.append(float(np.mean(R.kim_smoother(fo["filt"], fo["pred"], P).argmax(1) == s)))
            acc_maj.append(max(np.mean(s == 0), np.mean(s == 1)))
            mu_err.append(float(f.mu[1] - f.mu[0] - d))
            hit_floor += f.floor_hit
            conv += f.converged
            ll_gap.append(f.loglik - fo["loglik"])
        res["mean_switching"].append({
            "separation": d, "reps": len(acc_est), "acc_estimated": float(np.mean(acc_est)), "acc_estimated_sd": float(np.std(acc_est, ddof=1)),
            "acc_oracle_params": float(np.mean(acc_orc)), "acc_majority_baseline": float(np.mean(acc_maj)),
            "mu_gap_bias": float(np.mean(mu_err)), "mu_gap_rmse": float(np.sqrt(np.mean(np.square(mu_err)))),
            "ll_estimated_minus_true_params_mean": float(np.mean(ll_gap)), "var_floor_hits": int(hit_floor), "em_converged": int(conv),
        })
    # (b) variance-switching, accuracy vs variance ratio
    for ratio in ([1.5, 3.0, 6.0] if quick else [1.5, 2.0, 4.0, 8.0]):
        rg = _rng(51, int(ratio * 10))
        acc_est, acc_orc, acc_maj = [], [], []
        for _ in range(R_):
            y, s = R.simulate_ms(T, [0.0, 0.0], [1.0, ratio], P, rg)
            f = R.fit_em(y, 2, "var", n_starts=4, seed=int(rg.integers(1_000_000)))
            acc_est.append(R.best_permutation_accuracy(s, f.smooth.argmax(1), 2)[0])
            fo = R.hamilton_filter(y, [0.0, 0.0], [1.0, ratio], P)
            acc_orc.append(float(np.mean(R.kim_smoother(fo["filt"], fo["pred"], P).argmax(1) == s)))
            acc_maj.append(max(np.mean(s == 0), np.mean(s == 1)))
        res["variance_switching"].append({
            "variance_ratio": ratio, "reps": R_, "acc_estimated": float(np.mean(acc_est)), "acc_oracle_params": float(np.mean(acc_orc)),
            "acc_majority_baseline": float(np.mean(acc_maj)),
        })
    # (c) three regimes, well separated, T = 600
    P3 = np.array([[0.94, 0.04, 0.02], [0.03, 0.94, 0.03], [0.02, 0.05, 0.93]])
    mu3, s23 = np.array([-3.0, 0.0, 3.0]), np.array([1.0, 1.0, 1.0])
    rg = _rng(52)
    acc, order_ok = [], 0
    R3 = 5 if quick else 14
    for _ in range(R3):
        y, s = R.simulate_ms(600, mu3, s23, P3, rg)
        f = R.fit_em(y, 3, "mean", n_starts=5, seed=int(rg.integers(1_000_000)))
        acc.append(float(np.mean(f.smooth.argmax(1) == s)))  # ordering only, no permutation search
        order_ok += int(np.all(np.diff(f.mu) > 0))
    res["three_regime"] = {"T": 600, "reps": R3, "acc_mean": float(np.mean(acc)), "acc_min": float(np.min(acc)),
                           "mu_true": mu3, "ordered_ok": order_ok}
    res["config_table"] = {"T": T, "P": P, "reps": R_}
    return record_run(
        "statespace_ms_recovery",
        {"quick": quick, "seed": BASE_SEED, "T": T, "separations": seps, "P": P.tolist(), "accuracy": "share of periods whose smoothed argmax regime equals the simulated state (best relabelling)"},
        res,
        PROV(BASE_SEED, "known-state simulations: classification accuracy is measured against the simulated state path"),
    )


# ==============================================================================================================
# 4. Unit roots
# ==============================================================================================================


def _ar1(n, phi, rg, burn=100):
    e = rg.standard_normal(n + burn)
    y = np.zeros(n + burn)
    for t in range(1, n + burn):
        y[t] = phi * y[t - 1] + e[t]
    return y[burn:]


def unitroot_run(quick: bool) -> dict:
    from arch.unitroot import PhillipsPerron
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.stattools import kpss as sm_kpss

    out = {"crosscheck": [], "size_power": []}
    rg = _rng(60)
    # cross-check: statistic and lag identical to statsmodels/arch; critical values vs MacKinnon
    ncheck = 4 if quick else 12
    dmax = {"adf_stat": 0.0, "kpss_stat": 0.0, "pp_stat": 0.0, "adf_crit5": 0.0, "lag_mismatch": 0, "pval_adf": 0.0}
    for i in range(ncheck):
        T = [150, 300, 600][i % 3]
        y = np.cumsum(rg.standard_normal(T)) if i % 2 == 0 else _ar1(T, 0.9, rg)
        for reg in ("c", "ct"):
            a = U.adf(y, reg)
            s = adfuller(y, regression=reg, autolag="AIC")
            dmax["adf_stat"] = max(dmax["adf_stat"], abs(a.stat - s[0]))
            dmax["lag_mismatch"] += int(a.usedlag != s[2])
            dmax["adf_crit5"] = max(dmax["adf_crit5"], abs(a.crit["5%"] - s[4]["5%"]))
            dmax["pval_adf"] = max(dmax["pval_adf"], abs(a.pvalue - s[1]))
            L = int(math.ceil(12 * (T / 100) ** 0.25))
            k = U.kpss(y, reg, lags=L)
            dmax["kpss_stat"] = max(dmax["kpss_stat"], abs(k.stat - sm_kpss(y, regression=reg, nlags=L)[0]))
            p = U.pp(y, reg, lags=L)
            dmax["pp_stat"] = max(dmax["pp_stat"], abs(p.stat - PhillipsPerron(y, lags=L, trend=reg).stat))
    out["crosscheck"] = dmax
    out["crosscheck_n_series"] = ncheck * 2
    # asymptotic KPSS critical values from the literature (UNVERIFIED here) vs our Monte-Carlo critical values at T=2000
    out["kpss_crit_mc_T2000"] = {reg: U.kpss(np.arange(2000.0) + rg.standard_normal(2000), reg).crit for reg in ("c", "ct")}
    out["kpss_crit_literature_UNVERIFIED"] = {"c": {"1%": 0.739, "5%": 0.463, "10%": 0.347}, "ct": {"1%": 0.216, "5%": 0.146, "10%": 0.119}}
    # size and power
    Rr = 40 if quick else 250
    Ts = [100, 250] if quick else [100, 250, 500]
    dgps = {
        "random_walk": lambda T, g: np.cumsum(g.standard_normal(T)),
        "ar_0.9": lambda T, g: _ar1(T, 0.9, g),
        "ar_0.97": lambda T, g: _ar1(T, 0.97, g),
        "trend_stationary": lambda T, g: 0.05 * np.arange(T) + _ar1(T, 0.5, g),
        "rw_with_drift": lambda T, g: 0.1 * np.arange(T) + np.cumsum(g.standard_normal(T)),
    }
    for T in Ts:
        for name, f in dgps.items():
            g = _rng(61, T, sum(map(ord, name)))
            reg = "ct" if name in ("trend_stationary", "rw_with_drift") else "c"
            rej_adf = rej_kpss = rej_pp = 0
            lags = []
            for _ in range(Rr):
                y = f(T, g)
                a = U.adf(y, reg)
                lags.append(a.usedlag)
                rej_adf += a.reject_5pct
                rej_kpss += U.kpss(y, reg).reject_5pct
                rej_pp += U.pp(y, reg).reject_5pct
            out["size_power"].append({
                "T": T, "dgp": name, "regression": reg, "reps": Rr,
                "adf_reject_rate": rej_adf / Rr, "adf_wilson": list(wilson(rej_adf, Rr)),
                "pp_reject_rate": rej_pp / Rr, "pp_wilson": list(wilson(rej_pp, Rr)),
                "kpss_reject_rate": rej_kpss / Rr, "kpss_wilson": list(wilson(rej_kpss, Rr)), "adf_mean_lag": float(np.mean(lags)),
                "adf_null_true": name in ("random_walk", "rw_with_drift"), "kpss_null_true": name in ("ar_0.9", "ar_0.97", "trend_stationary"),
            })
    return record_run(
        "statespace_unitroot",
        {"quick": quick, "seed": BASE_SEED, "reps": Rr, "level": 0.05, "null_simulation_draws": U.N_SIM,
         "note": "critical values/p-values from own Monte Carlo null laws (iid Gaussian errors), no published tables"},
        out,
        PROV(BASE_SEED, "size/power of ADF, PP and KPSS on simulated random walks, AR(rho), trend-stationary series"),
    )


# ==============================================================================================================
# 5. Real data
# ==============================================================================================================


def _real_prov(ids, note):
    from axiom.data.store import provenance_for

    return provenance_for(ids, note)


def _retrieved(ids):
    from axiom.data.store import manifest_entry

    return {i: manifest_entry(i)["retrieved_utc"] for i in ids}


def real_garch(quick: bool) -> dict:
    from axiom.data import french

    ff = french.daily_factors()
    ids = ["french_F-F_Research_Data_Factors_daily.zip"]
    r = ff["Mkt-RF"]  # percent; excess return of the value-weighted US market
    if quick:
        r = r.loc["2010-01-01":]
    samples = {"1926-": r, "1990-": r.loc["1990-01-01":]}
    if quick:
        samples = {"2010-": r}
    first_oos_date = pd.Timestamp("2005-01-03") if not quick else pd.Timestamp("2018-01-02")
    out = {"in_sample": {}, "oos": {}, "arch_crosscheck": {}}
    series_keep = {}
    for sname, ser in samples.items():
        y = ser.to_numpy()
        out["in_sample"][sname] = {"n": int(y.size), "start": str(ser.index[0].date()), "end": str(ser.index[-1].date()), "models": {}}
        for kind in G.KINDS:
            for dist in G.DISTS:
                t0 = time.time()
                f = G.fit_garch(y, kind, dist)
                tt = f.t_robust()
                out["in_sample"][sname]["models"][f"{kind}-{dist}"] = {
                    "params": f.params, "se_robust": dict(zip(f.names, nn(f.se_robust), strict=True)),
                    "se_hessian": dict(zip(f.names, nn(f.se_hessian), strict=True)),
                    "loglik": f.loglik, "aic": f.aic, "bic": f.bic, "persistence": f.persistence, "uncond_var": nn(f.uncond_var),
                    "uncond_vol_annualised_pct": nn(math.sqrt(252 * f.uncond_var)) if np.isfinite(f.uncond_var) else None,
                    "boundary": f.boundary, "converged": f.converged, "fit_seconds": time.time() - t0,
                    "ljung_box_sq_std_resid_p_lag20": K.ljung_box(f.std_resid**2, 20)[1],
                    "ljung_box_std_resid_p_lag20": K.ljung_box(f.std_resid, 20)[1],
                    "t_stats_robust": dict(zip(f.names, nn(tt), strict=True)),
                }
                if sname.startswith("1990") or quick:
                    ar = _arch_fit(y, kind, dist)
                    out["arch_crosscheck"][f"{sname}{kind}-{dist}"] = {
                        "loglik_own": f.loglik, "loglik_arch": float(ar.loglikelihood), "diff": f.loglik - float(ar.loglikelihood),
                        "param_max_diff_in_arch_se": float(np.max(np.abs(f.theta - ar.params.values) / ar.std_err.values)),
                        "max_rel_diff_robust_se": float(np.max(np.abs(f.se_robust - ar.std_err.values) / ar.std_err.values)),
                    }
                if sname.startswith(("1990", "2010")) and (kind, dist) in (("gjr", "t"), ("egarch", "t"), ("garch", "t")):
                    series_keep[f"{kind}-{dist}"] = f
        # news impact curves at the full-sample estimates (t distribution), shock grid in percent
    sk = "1990-" if "1990-" in samples else "2010-"
    nic_grid = np.linspace(-6, 6, 121)
    out["nic"] = {"grid": nic_grid, "sample": sk, "curves": {}}
    for m, f in series_keep.items():
        out["nic"]["curves"][m] = f.nic(nic_grid)
    out["nic"]["sigma2_ref"] = float(np.mean(series_keep["gjr-t"].sigma2))
    # fitted volatility vs |return| for plots (post-1990 sample)
    y90 = samples[sk]
    dates = [str(d.date()) for d in y90.index]
    out["vol_path"] = {
        "dates": dates, "abs_return": nn(np.round(np.abs(y90.to_numpy() - series_keep["gjr-t"].params["mu"]), 4)),
        "vol_gjr_t": nn(np.round(np.sqrt(series_keep["gjr-t"].sigma2), 4)), "vol_egarch_t": nn(np.round(np.sqrt(series_keep["egarch-t"].sigma2), 4)),
        "vol_garch_t": nn(np.round(np.sqrt(series_keep["garch-t"].sigma2), 4)),
    }
    # out-of-sample one-day variance forecasts: expanding window, refit every ~4 years
    refit = 1000 if not quick else 250
    for sname, ser in samples.items():
        y = ser.to_numpy()
        idx = ser.index
        first = int(np.searchsorted(idx, first_oos_date))
        proxy = y[first:] ** 2
        fc = {}
        for kind in G.KINDS:
            t0 = time.time()
            f, thetas = G.rolling_one_step(y, kind, "t", first, refit)
            fc[f"{kind}-t"] = f
            print(f"    oos {sname} {kind}-t {time.time() - t0:.1f}s", flush=True)
        fc["garch-normal"], _ = G.rolling_one_step(y, "garch", "normal", first, refit)
        ew = G.ewma_variance(y)[first:]
        fc["ewma-0.94"] = ew
        fc["constant"] = np.array([np.mean(y[:t] ** 2) for t in range(first, y.size)])
        losses = {k: {"qlike": G.qlike(proxy, v), "mse": G.mse_loss(proxy, v)} for k, v in fc.items()}
        res = {"n_oos": int(proxy.size), "start": str(idx[first].date()), "end": str(idx[-1].date()), "refit_every_days": refit,
               "n_refits": len(thetas), "models": {}, "dm_vs": {}}
        for k in fc:
            res["models"][k] = {"qlike": float(losses[k]["qlike"].mean()), "mse": float(losses[k]["mse"].mean()),
                                "mean_forecast_over_mean_proxy": float(fc[k].mean() / proxy.mean())}
        for ref in ("garch-t", "ewma-0.94"):
            res["dm_vs"][ref] = {}
            for k in fc:
                if k == ref:
                    continue
                row = {}
                for lname in ("qlike", "mse"):
                    d, st, p = G.diebold_mariano(losses[k][lname], losses[ref][lname])
                    row[lname] = {"mean_diff": d, "dm": st, "p": p}
                res["dm_vs"][ref][k] = row
        # crisis subsamples
        crises = {"2008-09-01:2009-06-30": ("2008-09-01", "2009-06-30"), "2020-02-18:2020-06-30": ("2020-02-18", "2020-06-30")}
        res["crisis"] = {}
        for cn, (a, b) in crises.items():
            msk = (idx[first:] >= a) & (idx[first:] <= b)
            if msk.sum() > 5:
                res["crisis"][cn] = {k: {"qlike": float(losses[k]["qlike"][msk].mean()), "mse": float(losses[k]["mse"][msk].mean())} for k in fc} | {"n": int(msk.sum())}
        out["oos"][sname] = res
    return record_run(
        "statespace_real_garch",
        {"quick": quick, "data": "Kenneth French daily Mkt-RF (US value-weighted market return in excess of the risk-free rate), percent",
         "samples": {k: {"start": str(v.index[0].date()), "end": str(v.index[-1].date()), "n": int(v.size)} for k, v in samples.items()},
         "vintage": "latest pinned file", "retrieved_utc": _retrieved(ids), "oos_start": str(first_oos_date.date()),
         "leakage": "in-sample fits use the whole sample (descriptive); out-of-sample forecasts use parameters estimated on data before each forecast date (expanding window), no look-ahead in the variance filter",
         "proxy": "squared daily excess return (noisy proxy for the latent variance)"},
        out,
        _real_prov(ids, "daily market excess return; GARCH/GJR/EGARCH QMLE; forecast comparison"),
    )


def _quarter_flags(usrec: pd.Series, idx: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """NBER recession indicator on the dating of the series (quarter: >= 2 of 3 months in recession)."""
    if freq == "M":
        return usrec.reindex(idx).to_numpy()
    out = np.zeros(len(idx))
    for i, d in enumerate(idx):
        mths = pd.date_range(d, periods=3, freq="MS")
        out[i] = float(usrec.reindex(mths).sum() >= 2)
    return out


def _episodes(flag: np.ndarray) -> list[tuple[int, int]]:
    eps, s = [], None
    for i, v in enumerate(flag):
        if v and s is None:
            s = i
        if not v and s is not None:
            eps.append((s, i - 1))
            s = None
    if s is not None:
        eps.append((s, len(flag) - 1))
    return eps


def _timing(prob: np.ndarray, flag: np.ndarray, thr: float = 0.5, window: int = 4) -> dict:
    eps = _episodes(flag)
    lags = []
    for s, e in eps:
        hit = np.where(prob[max(0, s - window) : e + 1] > thr)[0]
        lags.append(int(hit[0] + max(0, s - window) - s) if hit.size else None)
    pad = np.zeros(len(flag), bool)
    for s, e in eps:
        pad[max(0, s - 1) : e + 2] = True
    false_alarm_periods = int(np.sum((prob > thr) & ~pad))
    return {"n_episodes": len(eps), "first_cross_lag_periods": lags, "episodes_detected": int(sum(x is not None for x in lags)),
            "false_alarm_periods_outside_pm1": false_alarm_periods,
            "median_lag": float(np.median([x for x in lags if x is not None])) if any(x is not None for x in lags) else None}


def real_msgdp(quick: bool) -> dict:
    from axiom.data import fred

    ids = ["fred_GDPC1.csv", "fred_USREC.csv", "fred_INDPRO.csv"]
    gdp, usrec, ip = fred.series("GDPC1"), fred.series("USREC"), fred.series("INDPRO")
    g = (400 * np.log(gdp).diff()).dropna()  # annualised quarterly growth, percent
    ipg = (1200 * np.log(ip).diff()).dropna().loc["1948-02-01":]  # annualised monthly growth, percent
    if quick:
        ipg = ipg.loc["1990-01-01":]
    out = {}
    # primary window ends 2019-12: the 2020 COVID quarters/months are single-observation outliers (GDP -29%/+35% annualised)
    # that a Gaussian regime model turns into their own 1-2 period "regimes"; the full-sample fits are kept as a reported failure mode
    specs = [
        ("gdp", g, "Q", "to2019", "2019-12-31", [("mean", 2), ("both", 2), ("mean", 3)]),
        ("gdp_full", g, "Q", "full", None, [("mean", 2), ("both", 2)]),
        ("indpro", ipg, "M", "to2019", "2019-12-31", [("mean", 2), ("both", 2)]),
        ("indpro_full", ipg, "M", "full", None, [("mean", 2), ("both", 2)]),
    ]
    for name, ser0, freq, win, end, models in specs:
        ser = ser0 if end is None else ser0.loc[:end]
        y = ser.to_numpy()
        flag = _quarter_flags(usrec, ser.index, freq)
        out[name] = {"start": str(ser.index[0].date()), "end": str(ser.index[-1].date()), "n": int(y.size), "freq": freq, "window": win,
                     "nber_share": float(flag.mean()), "n_nber_episodes": len(_episodes(flag)), "models": {}}
        keep = {}
        for sw, Kk in models:
            t0 = time.time()
            f = R.fit_markov_switching(y, Kk, sw, n_starts=6 if not quick else 3)
            sm_prob, fl_prob = f.smooth[:, 0], f.filt[:, 0]  # regime 0 = lowest mean (variance-only: lowest variance), fixed ex ante
            hv = f.smooth[:, -1]  # highest-variance regime for variance-switching specs (post-hoc alternative reading)
            m = {
                "mu": f.mu, "sigma2": f.sigma2, "P": f.P, "durations": f.durations, "ergodic": f.ergodic, "loglik": f.loglik,
                "aic": f.aic, "bic": f.bic, "converged": f.converged, "se": f.se, "var_floor_hit": f.floor_hit,
                "auc_smoothed": R.roc_auc(sm_prob, flag), "auc_filtered": R.roc_auc(fl_prob, flag),
                "auc_predicted_oneahead": R.roc_auc(f.pred[:, 0], flag),
                "auc_smoothed_highest_index_regime": R.roc_auc(hv, flag),
                "timing_smoothed": _timing(sm_prob, flag), "timing_filtered": _timing(fl_prob, flag),
                "mean_prob_in_nber": float(sm_prob[flag == 1].mean()), "mean_prob_outside_nber": float(sm_prob[flag == 0].mean()),
                "min_regime_share_smoothed": float(f.smooth.mean(0).min()), "seconds": time.time() - t0,
            }
            if Kk == 3:
                m["auc_smoothed_regime0_plus_1"] = R.roc_auc(f.smooth[:, 0] + f.smooth[:, 1], flag)
            out[name]["models"][f"{sw}-K{Kk}"] = m
            keep[f"{sw}-K{Kk}"] = f
        eps = _episodes(flag)
        out[name]["nber_mean_episode_length_periods"] = float(np.mean([e - s_ + 1 for s_, e in eps])) if eps else None
        out[name]["series"] = {
            "dates": [str(d.date()) for d in ser.index], "nber": nn(flag), "growth": nn(np.round(y, 3)),
            "smooth_mean-K2": nn(np.round(keep["mean-K2"].smooth[:, 0], 4)), "filt_mean-K2": nn(np.round(keep["mean-K2"].filt[:, 0], 4)),
            "smooth_both-K2": nn(np.round(keep["both-K2"].smooth[:, 0], 4)),
        }
    return record_run(
        "statespace_real_msgdp",
        {"quick": quick, "data": "FRED GDPC1 (real GDP, quarterly, annualised log growth); INDPRO (industrial production, monthly, annualised log growth); USREC (NBER recession indicator, monthly)",
         "vintage": "latest pinned vintage of each file (not real-time: later data revisions and the NBER dating lag are NOT reflected)",
         "retrieved_utc": _retrieved(ids), "nber_quarter_rule": ">= 2 of 3 months flagged in USREC",
         "windows": "primary: start to 2019-12 (pre-COVID); '_full' entries add 2020-onward and are reported as a failure mode",
         "caveat": "NBER peak/trough dates are announced with a lag of many months; the comparison is descriptive/out-of-model, parameters are estimated on the full window (filtered probabilities are therefore NOT real-time)"},
        out,
        _real_prov(ids, "Markov-switching recession probabilities vs NBER indicator (descriptive)"),
    )


def hp_trend(y: np.ndarray, lam: float = 1600.0) -> np.ndarray:
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    n = y.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    A = sparse.eye(n) + lam * (D.T @ D)
    return spsolve(A.tocsc(), y)


def real_uc(quick: bool) -> dict:
    from axiom.data import fred

    ids = ["fred_GDPC1.csv", "fred_GDPPOT.csv", "fred_USREC.csv"]
    gdp, pot, usrec = fred.series("GDPC1"), fred.series("GDPPOT"), fred.series("USREC")
    pot = pot.reindex(gdp.index)  # GDPPOT extends to 2036 (projections): restrict to dates with actual GDP
    yl = 100 * np.log(gdp)
    cbo_gap = 100 * (np.log(gdp) - np.log(pot))
    ok = ~np.isnan(cbo_gap.to_numpy())
    flag = _quarter_flags(usrec, gdp.index, "Q")
    out = {"n": int(yl.size), "start": str(gdp.index[0].date()), "end": str(gdp.index[-1].date()),
           "cbo_gap_available": int(ok.sum()), "models": {}}
    y = yl.to_numpy()
    cbo = cbo_gap.to_numpy()
    cfgs = [("slope_var", K.TrendCycle(True))] if quick else [("slope_var", K.TrendCycle(True)), ("drift_fixed", K.TrendCycle(False))]
    series = {}
    for nm, mdl in cfgs:
        t0 = time.time()
        f = K.fit_mle(mdl, y, starts=mdl.start_values(y)[: 2 if quick else 3])
        ssm = f.ssm
        fr = K.kalman_filter(ssm, y)
        sm_ = K.kalman_smoother(ssm, y, fr)
        cyc_s, cyc_f = sm_.a[:, 2], fr.a_filt[:, 2]
        trend_s = sm_.a[:, 0]
        cyc_sd = np.sqrt(sm_.V[:, 2, 2])
        c = lambda a, b: float(np.corrcoef(a[ok], b[ok])[0, 1])  # noqa: E731
        phi = f.theta[(2 if nm == "drift_fixed" else 3) - 1 : (2 if nm == "drift_fixed" else 3) + 1]
        roots = np.roots([1, -phi[0], -phi[1]])
        out["models"][nm] = {
            "params": f.params, "se": dict(zip(mdl.names, nn(f.se), strict=True)), "loglik": f.loglik, "aic": f.aic, "bic": f.bic,
            "converged": f.converged, "hessian_ok": f.hessian_ok, "seconds": time.time() - t0,
            "cycle_period_quarters": float(2 * math.pi / abs(np.angle(roots[0]))) if np.iscomplex(roots[0]) and abs(np.angle(roots[0])) > 1e-9 else None,
            "cycle_ar_root_modulus": float(np.abs(roots[0])),
            "corr_smoothed_gap_vs_cbo": c(cyc_s, cbo), "corr_filtered_gap_vs_cbo": c(cyc_f, cbo),
            "corr_filtered_vs_smoothed_gap": float(np.corrcoef(cyc_f, cyc_s)[0, 1]),
            "rmse_gap_vs_cbo": float(np.sqrt(np.mean((cyc_s[ok] - cbo[ok]) ** 2))),
            "sd_gap_own": float(cyc_s.std()), "sd_gap_cbo": float(np.nanstd(cbo)),
            "mean_smoothed_gap_in_nber": float(cyc_s[flag == 1].mean()), "mean_smoothed_gap_outside_nber": float(cyc_s[flag == 0].mean()),
            "mean_cbo_gap_in_nber": float(np.nanmean(cbo[flag == 1])), "mean_cbo_gap_outside_nber": float(np.nanmean(cbo[flag == 0])),
            "mean_cycle_sd_smoothed": float(cyc_sd.mean()),
            "corr_gap_diff_vs_cbo_diff": float(np.corrcoef(np.diff(cyc_s)[ok[1:] & ok[:-1]], np.diff(cbo)[ok[1:] & ok[:-1]])[0, 1]),
        }
        series[nm] = {"cycle_smoothed": cyc_s, "cycle_filtered": cyc_f, "cycle_sd": cyc_sd, "trend": trend_s}
    hp = hp_trend(y, 1600.0)
    hp_gap = y - hp
    out["hp_filter_lambda1600"] = {
        "corr_gap_vs_cbo": float(np.corrcoef(hp_gap[ok], cbo[ok])[0, 1]), "rmse_gap_vs_cbo": float(np.sqrt(np.mean((hp_gap[ok] - cbo[ok]) ** 2))),
        "sd_gap": float(hp_gap.std()),
    }
    best = "slope_var"
    out["series"] = {
        "dates": [str(d.date()) for d in gdp.index], "log_gdp_x100": nn(np.round(y, 4)), "cbo_gap": nn(np.round(cbo, 4)),
        "hp_gap": nn(np.round(hp_gap, 4)), "nber": nn(flag), "uc_model": best,
        **{k: nn(np.round(v, 4)) for k, v in series[best].items()},
    }
    return record_run(
        "statespace_real_uc",
        {"quick": quick, "data": "FRED GDPC1 (log real GDP x100), GDPPOT (CBO potential output, restricted to GDPC1 dates), USREC",
         "vintage": "latest pinned vintage; GDPPOT is a CBO estimate that is itself revised and uses information the UC model does not",
         "retrieved_utc": _retrieved(ids), "model": "local linear trend (level+slope shocks) + stationary AR(2) cycle, diffuse level/slope, exact Gaussian MLE, multiple starts",
         "caveat": "correlation with CBO gap is a descriptive agreement, not accuracy: CBO is not the truth. Trend-cycle UC models are weakly identified (cycle/trend split depends on variance ratios)"},
        out,
        _real_prov(ids, "unobserved-components output gap vs CBO potential"),
    )


def real_unitroot(quick: bool) -> dict:
    from axiom.data import fred, french

    ids = ["fred_GDPC1.csv", "fred_UNRATE.csv", "fred_FEDFUNDS.csv", "fred_DGS10.csv", "fred_CPIAUCSL.csv", "fred_VIXCLS.csv",
           "fred_BAMLH0A0HYM2.csv", "french_F-F_Research_Data_Factors_daily.zip"]
    ff = french.daily_factors()
    series = {
        "log real GDP (GDPC1, q)": (np.log(fred.series("GDPC1")), "ct"),
        "unemployment rate (UNRATE, m)": (fred.series("UNRATE"), "c"),
        "fed funds rate (FEDFUNDS, m)": (fred.series("FEDFUNDS"), "c"),
        "10y Treasury yield (DGS10, daily)": (fred.series("DGS10"), "c"),
        "log CPI (CPIAUCSL, m)": (np.log(fred.series("CPIAUCSL")), "ct"),
        "log VIX (VIXCLS, daily)": (np.log(fred.series("VIXCLS")), "c"),
        "HY credit spread (BAMLH0A0HYM2, daily)": (fred.series("BAMLH0A0HYM2"), "c"),
        "cumulative market excess log return (FF, daily)": (np.log1p(ff["Mkt-RF"] / 100).cumsum(), "ct"),
    }
    out = {"rows": []}
    for nm, (s, reg) in series.items():
        s0 = s.dropna()  # holidays / missing days dropped, never filled
        if quick and len(s0) > 3000:
            s0 = s0.iloc[-3000:]
        y = s0.to_numpy()
        a = U.adf(y, reg)
        k = U.kpss(y, reg)
        p = U.pp(y, reg)
        if a.reject_5pct and not k.reject_5pct:
            verdict = "both indicate stationary"
        elif not a.reject_5pct and k.reject_5pct:
            verdict = "both indicate unit root"
        elif a.reject_5pct and k.reject_5pct:
            verdict = "DISAGREE: ADF rejects unit root but KPSS rejects stationarity"
        else:
            verdict = "DISAGREE/INCONCLUSIVE: neither test rejects (low power)"
        out["rows"].append({
            "series": nm, "regression": reg, "start": str(s0.index[0].date()), "end": str(s0.index[-1].date()), "n": int(y.size),
            "adf_stat": a.stat, "adf_lag": a.usedlag, "adf_p": a.pvalue, "adf_crit5": a.crit["5%"],
            "pp_stat": p.stat, "pp_p": p.pvalue, "kpss_stat": k.stat, "kpss_lags": k.usedlag, "kpss_p": k.pvalue, "kpss_crit5": k.crit["5%"],
            "adf_rejects": bool(a.reject_5pct), "kpss_rejects": bool(k.reject_5pct), "verdict": verdict,
        })
    return record_run(
        "statespace_real_unitroot",
        {"quick": quick, "level": 0.05, "retrieved_utc": _retrieved(ids), "vintage": "latest pinned vintage of each series",
         "note": "daily series have market holidays/missing days dropped (not filled); ADF lag by AIC, KPSS lag ceil(12 (T/100)^0.25); critical values from own Monte Carlo",
         "caveat": "all four tests have low power against persistent stationary alternatives and are distorted by structural breaks and by the conditional heteroskedasticity of financial series"},
        out,
        _real_prov(ids, "ADF/KPSS/PP on macro-financial series"),
    )


# ==============================================================================================================
def run(quick: bool) -> list[dict]:
    recs = []
    steps = [kalman_validation, kalman_recovery, garch_validation, garch_recovery, ms_validation, ms_recovery, unitroot_run,
             real_garch, real_msgdp, real_uc, real_unitroot]
    for fn in steps:
        t = time.time()
        recs.append(fn(quick))
        print(f"{fn.__name__}: {time.time() - t:.1f}s wall, cpu so far {time.process_time():.0f}s", flush=True)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
