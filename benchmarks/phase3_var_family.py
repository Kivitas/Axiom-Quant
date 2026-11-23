"""Phase 3 / VAR family: VAR(p), Minnesota BVAR, SVAR identification, local projections, scenario generator.

Records written (benchmarks/results/*.json). SYNTHETIC (simulated, known truth):
  var_family_var_sim        - VAR vs statsmodels, parameter recovery, bootstrap-band coverage, Granger size/power
  var_family_bvar_sim       - Minnesota prior behaviour, exact marginal-likelihood identity, BVAR vs OLS in large simulated systems
  var_family_svar_sim       - Cholesky (right/wrong ordering), Blanchard-Quah, sign restrictions (RWZ) vs known truth
  var_family_lp_var_sim     - local projections vs VAR IRFs: bias/variance/coverage by horizon, correct and misspecified VAR
  var_family_esg_sim        - scenario generator calibration (fan-chart coverage, event-probability reliability)
REAL DATA (synthetic=False; axiom.data only, pinned hashes, no look-ahead into estimation):
  var_family_us_monetary_{full,post1990,prezlb} - US monetary-policy transmission: Cholesky/BVAR/sign/LP, price-puzzle test
  var_family_us_forecast    - pseudo-out-of-sample BVAR vs OLS VAR vs random walk (final-vintage data, NOT real-time)
  var_family_us_vintage     - real-time ALFRED vintage forecasting exercise (revisions)
  var_family_us_esg         - scenario generator on US data: fan charts with realized overlay, event probabilities, conditional paths
  var_family_sweden         - small open economy VAR for Sweden (OECD-MEI mirrors on FRED), exchange-rate/price puzzle checks

Usage:  PYTHONPATH=. python benchmarks/phase3_var_family.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data import fred, store  # noqa: E402
from axiom.econometrics import bvar as Bv  # noqa: E402
from axiom.econometrics import local_projections as LP  # noqa: E402
from axiom.econometrics import svar as S  # noqa: E402
from axiom.econometrics import var as V  # noqa: E402
from axiom.macro import scenarios as SC  # noqa: E402

SOURCE = "AXIOM simulators (numpy/scipy)"
BASE_SEED = 30311


def PROV(seed, note=""):
    return Provenance(synthetic=True, source=SOURCE, seed=seed, note=note)


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, *key]))


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# =========================================================================================== 1. VAR (synthetic)
def run_var_sim(quick: bool) -> dict:
    rng = _rng(1)
    A = np.array([[[0.5, 0.1, 0.0], [0.0, 0.4, 0.1], [0.1, 0.0, 0.3]], [[0.1, 0, 0], [0, 0.1, 0], [0, 0.05, 0.1]]])
    Sg = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    c = np.array([0.1, 0.2, 0.0])
    y = V.simulate_var(A, c, 400, rng, sigma=Sg)
    from statsmodels.tsa.api import VAR as SMVAR  # independent cross-check only

    r = V.fit_var(y, 2)
    m = SMVAR(y).fit(2)
    P = V.cholesky_impact(r.sigma)
    cross = {
        "coef_maxabs": float(np.abs(r.coefs - m.coefs).max()),
        "intercept_maxabs": float(np.abs(r.intercept - m.intercept).max()),
        "sigma_maxabs": float(np.abs(r.sigma - m.sigma_u).max()),
        "irf_maxabs": float(np.abs(V.irf(r.coefs, 12) - m.irf(12).irfs).max()),
        "orth_irf_maxabs": float(np.abs(V.irf(r.coefs, 12, P) - m.irf(12).orth_irfs).max()),
        "fevd_maxabs": float(np.abs(V.fevd(r.coefs, P, 11).transpose(1, 0, 2) - m.fevd(12).decomp).max()),
        "aic_diff": float(abs(r.info()["aic"] - m.aic)),
        "bic_diff": float(abs(r.info()["bic"] - m.bic)),
        "granger_wald_diff": float(abs(V.granger_wald(r, 0, 1)["wald"] - m.test_causality(0, [1], kind="wald").test_statistic)),
        "forecast_maxabs": float(np.abs(V.forecast(r, 8)[0] - m.forecast(y[-2:], 8)).max()),
    }
    # parameter recovery vs T: mean |z| of standardised errors
    B_true = np.vstack([c[None], A[0].T, A[1].T])
    rec = []
    for T in ([200, 2000] if quick else [100, 400, 1600, 6400]):
        zs = []
        for k in range(10 if quick else 60):
            yy = V.simulate_var(A, c, T, _rng(2, T, k), sigma=Sg)
            rr = V.fit_var(yy, 2)
            zs.append(((rr.stacked() - B_true) / rr.coef_se()).ravel())
        zs = np.array(zs)
        rec.append({"T": T, "mean_z2": float(np.mean(zs**2)), "frac_abs_z_gt_1.96": float(np.mean(np.abs(zs) > 1.96))})
    # bootstrap-band coverage (recursive-design residual bootstrap) on the recursive 3-var system
    cov_out = {}
    sysm = S.recursive_system()
    H = 12
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    persist = S.recursive_system()
    persist["coefs"] = persist["coefs"].copy()
    persist["coefs"][0][0, 0], persist["coefs"][0][2, 2] = 0.90, 0.93  # persistent variant (largest root ~0.95)
    persist_true = V.irf(persist["coefs"], H, persist["impact"])
    n_rep, n_boot = (8, 99) if quick else (150, 199)
    for label, sy, tr, T in (("T250_moderate", sysm, true, 250), ("T120_persistent", persist, persist_true, 120)):
        hit68 = np.zeros((H + 1, 3, 3))
        hit90 = np.zeros((H + 1, 3, 3))
        wid = np.zeros((H + 1, 3, 3))
        for k in range(n_rep):
            rg = _rng(3, T, k)
            yy = V.simulate_var(sy["coefs"], sy["intercept"], T, rg, impact=sy["impact"])
            rr = V.fit_var(yy, 1)
            b68 = V.bootstrap_irf(rr, H, n_boot, rg, level=0.68)
            b90 = V.bootstrap_irf(rr, H, n_boot, rg, level=0.90)
            hit68 += (b68["lo"] <= tr) & (tr <= b68["hi"])
            hit90 += (b90["lo"] <= tr) & (tr <= b90["hi"])
            wid += b90["hi"] - b90["lo"]
        mask = np.abs(tr) > 1e-9  # exclude exactly-zero structural impact entries (trivially covered)
        cov_out[label] = {
            "T": T,
            "n_rep": n_rep,
            "n_boot": n_boot,
            "cov68_by_horizon": [float((hit68[h] / n_rep)[mask[h]].mean()) for h in range(H + 1)],
            "cov90_by_horizon": [float((hit90[h] / n_rep)[mask[h]].mean()) for h in range(H + 1)],
            "pooled68": float((hit68 / n_rep)[mask].mean()),
            "pooled90": float((hit90 / n_rep)[mask].mean()),
            "mean_width90_by_horizon": [float((wid[h] / n_rep)[mask[h]].mean()) for h in range(H + 1)],
            "largest_root": float(np.max(np.abs(np.linalg.eigvals(sy["coefs"][0])))),
        }
    # Granger size / power
    n_g = 60 if quick else 600
    A0 = np.array([[[0.5, 0.0], [0.0, 0.5]]])
    A1 = np.array([[[0.5, 0.0], [0.3, 0.5]]])
    p0, p1 = [], []
    for k in range(n_g):
        rg = _rng(4, k)
        p0.append(V.granger_wald(V.fit_var(V.simulate_var(A0, np.zeros(2), 150, rg, sigma=np.eye(2)), 1), 1, 0)["p_chi2"])
        p1.append(V.granger_wald(V.fit_var(V.simulate_var(A1, np.zeros(2), 150, rg, sigma=np.eye(2)), 1), 1, 0)["p_chi2"])
    gr = {
        "n": n_g,
        "T": 150,
        "size_at_5pct": float(np.mean(np.array(p0) < 0.05)),
        "size_se": float(np.sqrt(0.05 * 0.95 / n_g)),
        "power_at_5pct": float(np.mean(np.array(p1) < 0.05)),
        "pvalue_ks_uniform": float(stats.kstest(p0, "uniform").pvalue),
    }
    # lag selection by IC on a clear VAR(2)
    Al = np.array([[[0.4, 0.1], [0.0, 0.3]], [[0.3, 0.0], [0.2, 0.25]]])
    picks = {"aic": [], "bic": [], "hq": []}
    for k in range(10 if quick else 100):
        yy = V.simulate_var(Al, np.zeros(2), 400, _rng(5, k), sigma=np.eye(2))
        b = V.select_lag(yy, 6)["best"]
        for key in picks:
            picks[key].append(b[key])
    lagsel = {key: {int(p): int(np.sum(np.array(v) == p)) for p in range(1, 7)} for key, v in picks.items()}
    metrics = {
        "statsmodels_crosscheck": cross,
        "recovery": rec,
        "bootstrap_coverage": cov_out,
        "granger": gr,
        "lag_selection_counts_true_p2": lagsel,
        "true_irf_recursive": true.tolist(),
        "irf_names": sysm["names"],
    }
    cfg = {"quick": quick, "H": H, "cross_check_T": 400, "boot_levels": [0.68, 0.90]}
    return record_run("var_family_var_sim", cfg, metrics, PROV(BASE_SEED, "VAR OLS validation; statsmodels used only as cross-check"))


# ========================================================================================== 2. BVAR (synthetic)
def _random_stable_var1(n, rng, rho=0.55, noise=0.03, target=0.9):
    A1 = rho * np.eye(n) + noise * rng.standard_normal((n, n))
    ev = np.max(np.abs(np.linalg.eigvals(A1)))
    return A1 * (target / ev if ev > target else 1.0)


def _oos_compare(y, T, p, lam):
    """Expanding-window 1-step comparison on y[T:]: OLS VAR(p), BVAR(lam) posterior mean, random walk, true-DGP-free."""
    e_o, e_b, e_rw, ls_b, ls_o = [], [], [], [], []
    s2 = Bv._scale_variances(y[:T], p)
    for t in range(T, y.shape[0]):
        hist = y[:t]
        ro = V.fit_var(hist, p)
        post = Bv.fit_bvar(hist, p, lam, sigma2=s2)
        x = np.concatenate([hist[-p:][::-1].reshape(-1), [1.0]])
        fo = V.forecast_mean(ro, 1, hist)[0]
        fb = x @ post.B
        e_o.append(y[t] - fo)
        e_b.append(y[t] - fb)
        e_rw.append(y[t] - hist[-1])
        ls_b.append(post.predictive_logpdf(y[t], x))
        ls_o.append(stats.multivariate_normal.logpdf(y[t], mean=fo, cov=ro.sigma))
    e_o, e_b, e_rw = map(np.array, (e_o, e_b, e_rw))
    return {
        "msfe_ols": float(np.mean(np.sum(e_o**2, 1))),
        "msfe_bvar": float(np.mean(np.sum(e_b**2, 1))),
        "msfe_rw": float(np.mean(np.sum(e_rw**2, 1))),
        "ls_bvar": float(np.mean(ls_b)),
        "ls_ols": float(np.mean(ls_o)),
    }


def run_bvar_sim(quick: bool) -> dict:
    # (a) prior-posterior behaviour on one system
    rng = _rng(10)
    A = np.array([[[0.5, 0.1, 0.0], [0.0, 0.4, 0.1], [0.1, 0.0, 0.3]], [[0.1, 0, 0], [0, 0.1, 0], [0, 0.05, 0.1]]])
    Sg = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
    y = V.simulate_var(A, np.array([0.1, 0.2, 0.0]), 150, rng, sigma=Sg)
    ols = V.fit_var(y, 2)
    lams = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 25))
    d_rw, d_ols, lml = [], [], []
    s2 = Bv._scale_variances(y, 2)
    for lam in lams:
        post = Bv.fit_bvar(y, 2, lam, const_var=1e6, sigma2=s2)
        c, k = post.mean_coefs()
        rw = np.stack([np.eye(3), np.zeros((3, 3))])
        d_rw.append(float(np.abs(c - rw).max()))
        d_ols.append(float(np.abs(c - ols.coefs).max()))
        lml.append(post.log_ml)
    # exact chain-rule identity residual
    pr = Bv.minnesota_prior(s2, 2, 0.4)
    full = Bv.posterior(y[:60], 2, pr)
    tot = 0.0
    for t in range(2, 60):
        if t == 2:
            post_t = Bv.BVARPosterior(pr.b0, np.diag(pr.omega_diag), pr.psi, pr.d, 2, 3, 0, 0.0, pr, y[:t])
        else:
            post_t = Bv.posterior(y[:t], 2, pr)
        tot += post_t.predictive_logpdf(y[t], np.concatenate([y[t - 2 : t][::-1].reshape(-1), [1.0]]))
    prior_post = {
        "lambda_grid": lams,
        "maxabs_dist_to_random_walk": d_rw,
        "maxabs_dist_to_ols": d_ols,
        "log_marginal_likelihood": lml,
        "chain_rule_residual": float(abs(tot - full.log_ml)),
        "chain_rule_log_ml": float(full.log_ml),
    }
    # (b) BVAR vs OLS in simulated large systems (OLS overfits)
    configs = [(5, 70, 40), (10, 70, 40), (15, 80, 40)] if not quick else [(8, 60, 10)]
    n_sys = 4 if quick else 24
    p = 3
    big = []
    lam_grid = np.exp(np.linspace(np.log(0.02), np.log(5), 12))
    curve_acc = {}
    for n, T, n_ev in configs:
        res = []
        curves = []
        for sidx in range(n_sys):
            rg = _rng(11, n, sidx)
            A1 = _random_stable_var1(n, rg)
            yy = V.simulate_var(A1[None], np.zeros(n), T + n_ev, rg, sigma=np.eye(n))
            best = Bv.choose_lambda_ml(yy[:T], p, grid=lam_grid)
            res.append({**_oos_compare(yy, T, p, best["best"]), "lam_ml": best["best"]})
            if n == 10:
                s2s = Bv._scale_variances(yy[:T], p)
                curves.append([oos_ms for oos_ms in (np.mean([np.sum((yy[t] - np.concatenate([yy[t - p : t][::-1].reshape(-1), [1.0]]) @
                                                                      Bv.fit_bvar(yy[:t], p, g, sigma2=s2s).B) ** 2) for t in range(T, T + n_ev)])
                                                      for g in lam_grid)])
        r_ols = np.array([r_["msfe_ols"] for r_ in res])
        r_b = np.array([r_["msfe_bvar"] for r_ in res])
        r_rw = np.array([r_["msfe_rw"] for r_ in res])
        ratio = r_b / r_ols
        big.append(
            {
                "n_vars": n,
                "T_train": T,
                "n_eval": n_ev,
                "p": p,
                "regressors_per_equation": n * p + 1,
                "n_systems": n_sys,
                "msfe_ratio_bvar_over_ols_mean": float(ratio.mean()),
                "msfe_ratio_se": float(ratio.std(ddof=1) / np.sqrt(n_sys)),
                "bvar_win_share": float(np.mean(ratio < 1)),
                "msfe_ratio_bvar_over_rw_mean": float(np.mean(r_b / r_rw)),
                "mean_logscore_bvar": float(np.mean([r_["ls_bvar"] for r_ in res])),
                "mean_logscore_ols_plugin": float(np.mean([r_["ls_ols"] for r_ in res])),
                "lam_ml_median": float(np.median([r_["lam_ml"] for r_ in res])),
            }
        )
        if curves:
            curve_acc = {"lambda_grid": lam_grid, "mean_msfe_by_lambda": np.mean(curves, axis=0), "n_vars": n,
                         "msfe_ols_mean": float(r_ols.mean()), "msfe_bvar_ml_mean": float(r_b.mean())}
    metrics = {"prior_to_posterior": prior_post, "large_system_oos": big, "tightness_curve": curve_acc}
    cfg = {"quick": quick, "p_large": p, "lambda_choice": "max marginal likelihood on training sample", "prior": {"alpha": 2.0, "d": "n+2"}}
    return record_run("var_family_bvar_sim", cfg, metrics, PROV(BASE_SEED, "BVAR on simulated VAR(1) systems, known truth"))


# ========================================================================================== 3. SVAR (synthetic)
def run_svar_sim(quick: bool) -> dict:
    H = 24 if not quick else 12
    # --- Cholesky right vs wrong ordering (MC)
    sysm = S.recursive_system()
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    n_rep = 12 if quick else 200
    T = 300
    est_r, est_w = [], []
    perm = [2, 1, 0]
    for k in range(n_rep):
        yy = V.simulate_var(sysm["coefs"], sysm["intercept"], T, _rng(20, k), impact=sysm["impact"])
        r = V.fit_var(yy, 1)
        est_r.append(V.irf(r.coefs, H, S.cholesky_identify(r.sigma)))
        rp = V.fit_var(yy[:, perm], 1)
        e = V.irf(rp.coefs, H, S.cholesky_identify(rp.sigma))
        est_w.append(e)
    est_r, est_w = np.array(est_r), np.array(est_w)
    # monetary shock responses (shock 2 in the right order; shock 0 in the permuted order = policy variable first)
    right_resp = est_r[:, :, :, 2]  # (rep, h, var)
    wrong_resp = est_w[:, :, [2, 1, 0], 0]  # reorder variables back to activity, inflation, rate
    tr = true[:, :, 2]
    chol = {
        "T": T,
        "n_rep": n_rep,
        "true": tr,
        "mean_right": right_resp.mean(0),
        "lo_right": np.quantile(right_resp, 0.16, axis=0),
        "hi_right": np.quantile(right_resp, 0.84, axis=0),
        "mean_wrong": wrong_resp.mean(0),
        "lo_wrong": np.quantile(wrong_resp, 0.16, axis=0),
        "hi_wrong": np.quantile(wrong_resp, 0.84, axis=0),
        "rmse_right_by_var": np.sqrt(((right_resp - tr) ** 2).mean(axis=(0, 1))),
        "rmse_wrong_by_var": np.sqrt(((wrong_resp - tr) ** 2).mean(axis=(0, 1))),
        "bias_right_by_var": (right_resp.mean(0) - tr).mean(0),
        "bias_wrong_by_var": (wrong_resp.mean(0) - tr).mean(0),
        "var_names": sysm["names"],
    }
    # --- Blanchard-Quah
    bq = S.bq_system()
    tbq = V.irf(bq["coefs"], H, bq["impact"])
    ests, lrs = [], []
    for k in range(n_rep):
        yy = V.simulate_var(bq["coefs"], bq["intercept"], 400, _rng(21, k), impact=bq["impact"])
        r = V.fit_var(yy, 1)
        B = S.blanchard_quah(r.coefs, r.sigma)
        ests.append(V.irf(r.coefs, H, B))
        lrs.append(S.long_run_response(r.coefs, B))
    ests, lrs = np.array(ests), np.array(lrs)
    # long-run SVAR with a deliberately wrong sample size (short) to show finite-sample bias
    bq_out = {
        "T": 400,
        "n_rep": n_rep,
        "true_irf": tbq,
        "mean_irf": ests.mean(0),
        "lo_irf": np.quantile(ests, 0.16, axis=0),
        "hi_irf": np.quantile(ests, 0.84, axis=0),
        "true_long_run": bq["long_run"],
        "mean_long_run": lrs.mean(0),
        "rmse_irf": float(np.sqrt(((ests - tbq) ** 2).mean())),
        "var_names": bq["names"],
    }
    # --- sign restrictions
    ss = S.sign_system()
    rest = S.sign_restrictions_demand_supply_monetary()
    tsign = V.irf(ss["coefs"], H, ss["impact"])
    sign_out = {"true": tsign, "var_names": ss["names"], "by_T": []}
    for T in ([200, 2000] if quick else [100, 400, 2000, 10000]):
        yy = V.simulate_var(ss["coefs"], ss["intercept"], T, _rng(22, T), impact=ss["impact"])
        r = V.fit_var(yy, 1)
        # (i) set at the OLS point estimate: pure identification width
        out = S.sign_restricted_irfs(r.coefs, r.sigma, rest, H, 1000 if quick else 3000, _rng(23, T))
        th = out["irfs"]
        # (ii) posterior (BVAR draws) pooled over rotations: identification + sampling uncertainty
        post = Bv.fit_bvar(yy, 1, 5.0, delta=0.0)  # loose prior around zero (stationary data), lam large
        cd, _, sd = post.draw(150 if quick else 400, _rng(24, T))
        pp = S.sign_restricted_posterior(cd, sd, rest, H, _rng(25, T), rot_per_draw=2)
        bs = S.band_summary(pp["irfs"], 0.68)
        bs_set = S.band_summary(th, 0.68)
        viol = np.maximum(th.min(0) - tsign, 0) + np.maximum(tsign - th.max(0), 0)  # distance of the truth outside the sampled set
        in_set = bool(np.all(viol[:, :, 2] <= 1e-9))
        cover_post = float(np.mean((tsign >= bs["lo"]) & (tsign <= bs["hi"])))
        # width of the monetary-shock response band (rate and inflation) at h=4
        sign_out["by_T"].append(
            {
                "T": T,
                "accept_rate_at_point_estimate": float(out["accept_rate"]),
                "accept_rate_posterior": float(pp["accept_rate"]),
                "frac_posterior_draws_with_nonempty_set": float(pp["frac_draws_nonempty"]),
                "truth_inside_set_min_max_monetary": in_set,
                "truth_max_distance_outside_set_all_shocks": float(viol.max()),
                "truth_max_distance_outside_set_monetary": float(viol[:, :, 2].max()),
                "set_width_monetary_by_var_h4": (th.max(0) - th.min(0))[4, :, 2],
                "set_width_monetary_by_var_h12": (th.max(0) - th.min(0))[min(12, H), :, 2],
                "posterior68_width_monetary_by_var_h4": (bs["hi"] - bs["lo"])[4, :, 2],
                "point_estimate_set_median_monetary": bs_set["median"][:, :, 2],
                "set_lo_monetary": th.min(0)[:, :, 2],
                "set_hi_monetary": th.max(0)[:, :, 2],
                "post_lo68_monetary": bs["lo"][:, :, 2],
                "post_hi68_monetary": bs["hi"][:, :, 2],
                "post_median_monetary": bs["median"][:, :, 2],
                "posterior68_pointwise_coverage_all_entries": cover_post,
                "n_accepted_posterior": int(pp["irfs"].shape[0]),
            }
        )
    # Monte-Carlo behaviour of the sign-restricted posterior bands across datasets (T=250): does the truth lie in the set / band?
    n_mc = 8 if quick else 40
    cov68, dist = [], []
    for k in range(n_mc):
        yy = V.simulate_var(ss["coefs"], ss["intercept"], 250, _rng(26, k), impact=ss["impact"])
        r = V.fit_var(yy, 1)
        out = S.sign_restricted_irfs(r.coefs, r.sigma, rest, H, 600, _rng(27, k))
        th = out["irfs"]
        dist.append(float(np.maximum(np.maximum(th.min(0) - tsign, 0), np.maximum(tsign - th.max(0), 0))[:, :, 2].max()))
        post = Bv.fit_bvar(yy, 1, 5.0, delta=0.0)
        cd, _, sd = post.draw(100 if quick else 200, _rng(28, k))
        pp = S.sign_restricted_posterior(cd, sd, rest, H, _rng(29, k), rot_per_draw=2)
        bs = S.band_summary(pp["irfs"], 0.68)
        cov68.append(((tsign[:, :, 2] >= bs["lo"][:, :, 2]) & (tsign[:, :, 2] <= bs["hi"][:, :, 2])).mean(0))
    sign_out["mc_T250"] = {"n_datasets": n_mc, "coverage68_monetary_by_var": np.mean(cov68, axis=0),
                           "median_truth_distance_outside_point_set": float(np.median(dist)), "p90_truth_distance_outside_point_set": float(np.quantile(dist, 0.9)),
                           "frac_datasets_truth_within_0.05_of_set": float(np.mean(np.array(dist) <= 0.05))}
    metrics = {"cholesky": chol, "blanchard_quah": bq_out, "sign": sign_out, "H": H}
    cfg = {"quick": quick, "H": H, "restrictions": "demand(+,+,+), supply(+,-), monetary(-,-,+) on [activity, inflation, rate], h=0,1"}
    return record_run("var_family_svar_sim", cfg, metrics, PROV(BASE_SEED, "SVAR identification vs known structural truth"))


# ============================================================================================ 4. LP vs VAR
def _lp_dgps():
    base = S.recursive_system()
    # misspecified for VAR(1)/LP(1): true VAR(3) with strong third lag
    A = np.zeros((3, 3, 3))
    A[0] = base["coefs"][0] * 0.7
    A[1] = np.array([[0.10, 0.0, 0.0], [0.0, 0.10, 0.0], [0.0, 0.0, 0.10]])
    A[2] = np.array([[0.15, 0.0, -0.05], [0.0, 0.15, -0.03], [0.05, 0.0, 0.15]])
    mis = {"coefs": A, "impact": base["impact"], "intercept": np.zeros(3), "names": base["names"]}
    return {"correct_VAR1": base, "persistent_VAR3": mis}


def run_lp_var_sim(quick: bool) -> dict:
    H = 20 if not quick else 10
    n_rep = 15 if quick else 250
    T = 200
    out = {}
    for name, sy in _lp_dgps().items():
        true = V.irf(sy["coefs"], H, sy["impact"])[:, :, 2]  # responses to shock 2 (policy)
        for p_est in (1, 4):
            vars_, lps, lp_in = [], [], []
            for k in range(n_rep):
                yy = V.simulate_var(sy["coefs"], sy["intercept"], T, _rng(30, zlib.crc32(name.encode()) % 1000, k), impact=sy["impact"])
                r = V.fit_var(yy, p_est)
                vars_.append(V.irf(r.coefs, H, S.cholesky_identify(r.sigma))[:, :, 2])
                lp = LP.local_projection(yy, 2, p_est, H, level=0.68)
                lps.append(lp["irf"])
                lp_in.append((lp["lo"] <= true) & (true <= lp["hi"]))
            vars_, lps = np.array(vars_), np.array(lps)

            def stat(x, true=true):
                return {
                    "bias": (x.mean(0) - true),
                    "sd": x.std(0, ddof=1),
                    "rmse": np.sqrt(((x - true) ** 2).mean(0)),
                    "mean": x.mean(0),
                }

            out[f"{name}_p{p_est}"] = {
                "T": T,
                "n_rep": n_rep,
                "p_est": p_est,
                "true": true,
                "var": stat(vars_),
                "lp": stat(lps),
                "lp_hac68_coverage": np.mean(lp_in, axis=0),
                "var_names": sy["names"],
            }
    metrics = {"cases": out, "H": H}
    cfg = {"quick": quick, "T": T, "n_rep": n_rep, "shock": "policy (Cholesky position 3)", "hac": "Newey-West bandwidth h+1"}
    return record_run("var_family_lp_var_sim", cfg, metrics, PROV(BASE_SEED, "LP vs VAR IRFs, known truth, correct and misspecified"))


# ============================================================================================= 5. ESG (synthetic)
def run_esg_sim(quick: bool) -> dict:
    n_rep = 15 if quick else 150
    H, T, n = 12, 200, 3
    sysm = S.recursive_system()
    cov = {q: np.zeros((H, n)) for q in (0.68, 0.90)}
    pit_all = []
    # event: variable 2 (rate) at horizon H ends above a threshold = its unconditional 80% quantile (set from the DGP)
    ref = V.simulate_var(sysm["coefs"], sysm["intercept"], 200000, _rng(40), impact=sysm["impact"])
    thr = float(np.quantile(ref[:, 2], 0.80))
    pred_p, real_e = [], []
    for k in range(n_rep):
        rg = _rng(41, k)
        yy = V.simulate_var(sysm["coefs"], sysm["intercept"], T + H, rg, impact=sysm["impact"])
        hist, fut = yy[:T], yy[T:]
        post = Bv.fit_bvar(hist, 2, 1.0, delta=0.0)
        sc = SC.generate(post, hist, sysm["names"], H, 1000 if not quick else 200, rg)
        for q in cov:
            lo, hi = np.quantile(sc.paths, [(1 - q) / 2, 1 - (1 - q) / 2], axis=0)
            cov[q] += (fut >= lo) & (fut <= hi)
        pit_all.append((sc.paths < fut[None]).mean(0))
        pred_p.append(SC.event_probability(sc.paths, 2, ">", thr, when="end")["prob"])
        real_e.append(float(fut[-1, 2] > thr))
    pred_p, real_e = np.array(pred_p), np.array(real_e)
    bins = np.linspace(0, 1, 6)
    rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (pred_p >= a) & (pred_p < b + (1e-9 if b == 1 else 0))
        rel.append({"lo": float(a), "hi": float(b), "n": int(m.sum()), "mean_pred": float(pred_p[m].mean()) if m.any() else None,
                    "freq": float(real_e[m].mean()) if m.any() else None})
    pit = np.array(pit_all)  # (rep, H, n)
    metrics = {
        "coverage68_by_horizon_var": (cov[0.68] / n_rep),
        "coverage90_by_horizon_var": (cov[0.90] / n_rep),
        "pit_mean": pit.mean(axis=0),
        "brier": float(np.mean((pred_p - real_e) ** 2)),
        "brier_climatology": float(np.mean((0.2 - real_e) ** 2)),
        "event_base_rate": float(real_e.mean()),
        "reliability": rel,
        "n_rep": n_rep,
        "var_names": sysm["names"],
        "threshold": thr,
        "se_cov68": float(np.sqrt(0.68 * 0.32 / n_rep)),
    }
    cfg = {"quick": quick, "T": T, "H": H, "prior": "Minnesota lam=1, p=2", "event": "rate at H above DGP 80% quantile"}
    return record_run("var_family_esg_sim", cfg, metrics, PROV(BASE_SEED, "Scenario generator calibration on simulated data"))


# =============================================================================================== REAL DATA
def monthly(series_id: str) -> pd.Series:
    s = fred.series(series_id)
    if series_id == "DGS10":  # daily -> calendar-month average of available days (months with no data stay NaN)
        s = s.resample("MS").mean()
    s.index = s.index.to_period("M").to_timestamp()
    return s


def _ds(ids):
    return [fred.dataset_id(i) for i in ids]


def us_panel(extra: bool = False) -> tuple[pd.DataFrame, list[str]]:
    ids = ["FEDFUNDS", "CPIAUCSL", "INDPRO", "DGS10", "PPIACO"]
    if extra:
        ids += ["UNRATE", "PCEPI", "PAYEMS"]
    raw = {i: monthly(i) for i in ids}
    df = pd.DataFrame(
        {
            "lppi": 100 * np.log(raw["PPIACO"]),
            "lip": 100 * np.log(raw["INDPRO"]),
            "lcpi": 100 * np.log(raw["CPIAUCSL"]),
            "ffr": raw["FEDFUNDS"],
            "y10": raw["DGS10"],
        }
    )
    if extra:
        df["unrate"] = raw["UNRATE"]
        df["lpce"] = 100 * np.log(raw["PCEPI"])
        df["lpay"] = 100 * np.log(raw["PAYEMS"])
    return df, ids


def _window(df: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    """First contiguous block of complete rows inside [start, end]. A hole (missing month) ends the block: NaN are never
    filled and never skipped (skipping would break the lag structure), so estimation stops before the first hole."""
    d = df.loc[start:end] if end else df.loc[start:]
    ok = d.notna().all(axis=1).to_numpy()
    first = int(np.argmax(ok))
    stop = len(ok)
    bad = np.where(~ok[first:])[0]
    if len(bad):
        stop = first + int(bad[0])
    d = d.iloc[first:stop]
    full = pd.date_range(d.index[0], d.index[-1], freq="MS")
    assert len(full) == len(d)
    return d


def _summ_band(arr, lo, hi, h_max=24):
    """price-puzzle statistics for a response path over h = 1..h_max."""
    return {
        "max_resp_h1_24": float(np.max(arr[1 : h_max + 1])),
        "argmax_h": int(1 + np.argmax(arr[1 : h_max + 1])),
        "band_above_zero_any_h1_24": bool(np.any(lo[1 : h_max + 1] > 0)),
        "band_above_zero_h_list": [int(h) for h in range(1, h_max + 1) if lo[h] > 0],
        "resp_h12": float(arr[12]),
        "resp_h24": float(arr[24]),
        "resp_h48": float(arr[min(48, len(arr) - 1)]),
        "trough_h1_48": float(np.min(arr[1:])),
        "trough_h": int(1 + np.argmin(arr[1:])),
    }


def monetary_transmission(df: pd.DataFrame, label: str, order: list[str], sample: tuple[str, str | None], quick: bool,
                          p: int = 12, H: int = 48) -> dict:
    d = _window(df[order], sample[0], sample[1])
    Y = d.to_numpy()
    names = list(d.columns)
    iff, icpi = names.index("ffr"), names.index("lcpi")
    rng = _rng(50, zlib.crc32(label.encode()) % 1000)
    out: dict = {"label": label, "names": names, "n_obs": int(len(d)), "start": str(d.index[0].date()), "end": str(d.index[-1].date()),
                 "p": p, "H": H}
    sel = V.select_lag(Y, 12)
    out["ic_lags"] = sel["best"]
    res = V.fit_var(Y, p)
    out["stable"] = bool(res.is_stable())
    out["largest_root"] = float(np.max(np.abs(res.eigenvalues())))
    # OLS VAR Cholesky + bootstrap
    n_boot = 99 if quick else 299
    bt = V.bootstrap_irf(res, H, n_boot, rng, level=0.68)
    bt90 = V.bootstrap_irf(res, H, n_boot, rng, level=0.90)
    ch = {"point": bt["point"][:, :, iff], "lo": bt["lo"][:, :, iff], "hi": bt["hi"][:, :, iff],
          "lo90": bt90["lo"][:, :, iff], "hi90": bt90["hi"][:, :, iff],
          "frac_positive_cpi": (bt["draws"][:, :, icpi, iff] > 0).mean(0)}
    ch["price_puzzle"] = _summ_band(ch["point"][:, icpi], ch["lo"][:, icpi], ch["hi"][:, icpi])
    ch["price_puzzle90"] = _summ_band(ch["point"][:, icpi], ch["lo90"][:, icpi], ch["hi90"][:, icpi])
    # FEVD of the ordering
    fe = V.fevd(res.coefs, V.cholesky_impact(res.sigma), H)
    out["fevd_ffr_shock"] = {str(h): fe[h, :, iff] for h in (1, 12, 24, 48)}
    out["cholesky_ols"] = ch
    # BVAR (Cholesky) posterior bands with ML-chosen tightness
    # sum-of-coefs-free Minnesota with RW prior: delta=1 for all variables (levels data)
    lam_grid = np.exp(np.linspace(np.log(0.02), np.log(2.0), 25))
    ml = Bv.choose_lambda_ml(Y, p, grid=lam_grid)
    post = Bv.fit_bvar(Y, p, ml["best"])
    n_post = 300 if quick else 1000
    pi = Bv.posterior_irf(post, H, n_post, rng, level=0.68)
    bv = {"lambda": ml["best"], "lambda_at_boundary": ml["at_boundary"], "log_ml_grid": ml["log_ml"], "lambda_grid": ml["grid"],
          "point": pi["point"][:, :, iff], "median": pi["median"][:, :, iff], "lo": pi["lo"][:, :, iff], "hi": pi["hi"][:, :, iff],
          "frac_positive_cpi": (pi["draws"][:, :, icpi, iff] > 0).mean(0), "log_ml": post.log_ml}
    bv["price_puzzle"] = _summ_band(bv["median"][:, icpi], bv["lo"][:, icpi], bv["hi"][:, icpi])
    out["cholesky_bvar"] = bv
    # sign restrictions (posterior over reduced form from the BVAR; monetary shock = shock 0 of the Haar rotation)
    hor = tuple(range(0, 6))
    rest = [S.SignRestriction(0, iff, +1, hor), S.SignRestriction(0, icpi, -1, hor)]
    if "lppi" in names:
        rest.append(S.SignRestriction(0, names.index("lppi"), -1, hor))
    cd, _, sd = post.draw(150 if quick else 400, rng)
    sg = S.sign_restricted_posterior(cd, sd, rest, H, rng, rot_per_draw=2, tries_per_draw=3000)
    if sg["irfs"].shape[0] > 0:
        bs = S.band_summary(sg["irfs"], 0.68)
        sgn = {"accept_rate": sg["accept_rate"], "frac_draws_nonempty": sg["frac_draws_nonempty"], "n_accepted": int(sg["irfs"].shape[0]),
               "median": bs["median"][:, :, 0], "lo": bs["lo"][:, :, 0], "hi": bs["hi"][:, :, 0],
               "frac_positive_cpi": (sg["irfs"][:, :, icpi, 0] > 0).mean(0),
               "restrictions": "monetary shock: FFR >= 0 and CPI <= 0 (and commodity PPI <= 0 if included) for h=0..5; activity/10Y unrestricted"}
        sgn["price_puzzle"] = _summ_band(sgn["median"][:, icpi], sgn["lo"][:, icpi], sgn["hi"][:, icpi])
        jj = S.fry_pagan_median_target(sg["irfs"], 0)
        sgn["fry_pagan"] = sg["irfs"][jj][:, :, 0]
    else:
        sgn = {"accept_rate": sg["accept_rate"], "n_accepted": 0, "note": "no admissible rotation found"}
    out["sign"] = sgn
    # local projections (Cholesky scheme, same controls p), HAC
    lp = LP.local_projection(Y, iff, p, H, level=0.68)
    lp90 = LP.local_projection(Y, iff, p, H, level=0.90)
    lpo = {"irf": lp["irf"], "lo": lp["lo"], "hi": lp["hi"], "lo90": lp90["lo"], "hi90": lp90["hi"], "scale": lp["scale"]}
    lpo["price_puzzle"] = _summ_band(lp["irf"][:, icpi], lp["lo"][:, icpi], lp["hi"][:, icpi])
    lpo["price_puzzle90"] = _summ_band(lp["irf"][:, icpi], lp90["lo"][:, icpi], lp90["hi"][:, icpi])
    sm = LP.smooth_local_projection(Y, iff, p, H, lam=1.0, n_basis=8, n_boot=0 if quick else 100, rng=rng)
    lpo["smooth_irf"] = sm["irf"]
    if "lo" in sm:
        lpo["smooth_lo"], lpo["smooth_hi"] = sm["lo"], sm["hi"]
    out["lp"] = lpo
    # identification-free summary: impact size of the shock (1 s.d. of the FFR innovation, in percentage points)
    out["ffr_shock_sd_pp"] = float(V.cholesky_impact(res.sigma)[iff, iff])
    out["ffr_at_zlb_months"] = int(np.sum(d["ffr"].to_numpy() < 0.25))
    return out


def run_us_monetary(quick: bool) -> list[dict]:
    t0 = time.time()
    df4, ids = us_panel()
    recs = []
    spec = {
        "full": ("1962-01-01", None),
        "post1990": ("1990-01-01", None),
        "prezlb": ("1990-01-01", "2008-08-01"),
    }
    for key, (a, b) in spec.items():
        res = {}
        for variant, order in (("4var", ["lip", "lcpi", "ffr", "y10"]), ("5var_commodity", ["lppi", "lip", "lcpi", "ffr", "y10"])):
            res[variant] = monetary_transmission(df4, f"{key}_{variant}", order, (a, b), quick)
            _t(f"monetary {key} {variant}", t0)
        cfg = {"quick": quick, "window": [a, b], "variants": {"4var": "[lip, lcpi, ffr, y10]", "5var_commodity": "[lppi, lip, lcpi, ffr, y10]"},
               "series": ids, "transform": "100*log for PPIACO, INDPRO, CPIAUCSL; FFR and 10Y in percent; DGS10 = monthly mean of daily values",
               "ZLB_note": "FFR < 0.25% months are counted in the record; the FFR shock is not meaningful while the rate is pinned at the bound",
               "p": 12, "leakage": "none (no forecasting); full-sample estimation, final-vintage data"}
        recs.append(record_run(f"var_family_us_monetary_{key}", cfg, res, store.provenance_for(_ds(ids), "US monetary transmission VAR/BVAR/SVAR/LP")))
    return recs


# ---------------------------------------------------------------------------------- real-data forecasting
def _dm_stat(e1: np.ndarray, e2: np.ndarray, h: int) -> float:
    """Diebold-Mariano t-statistic of squared errors e1 vs e2 (negative = model 1 better), Newey-West lag h-1 (+Harvey correction)."""
    d = e1**2 - e2**2
    n = len(d)
    dm = d.mean()
    lag = max(h - 1, 0)
    g0 = np.mean((d - dm) ** 2)
    v = g0 + 2 * sum((1 - k / (lag + 1)) * np.mean((d[k:] - dm) * (d[:-k] - dm)) for k in range(1, lag + 1))
    t = dm / np.sqrt(max(v, 1e-18) / n)
    return float(t * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))  # Harvey-Leybourne-Newbold small-sample factor


def run_us_forecast(quick: bool) -> list[dict]:
    t0 = time.time()
    df, ids = us_panel(extra=True)
    sets = {
        "n5": ["lppi", "lip", "lcpi", "ffr", "y10"],
        "n8": ["lppi", "lip", "lcpi", "lpce", "unrate", "lpay", "ffr", "y10"],
    }
    first_origin = "2005-01-01" if quick else "2000-01-01"
    p = 12
    hs = [1, 3, 12]
    out = {}
    for key, cols in sets.items():
        d = _window(df[cols], "1962-01-01", None)
        Y = d.to_numpy()
        names = list(d.columns)
        idx = d.index
        t_first = int(np.searchsorted(idx, pd.Timestamp(first_origin)))
        origins = list(range(t_first, len(Y) - 1, 1 if not quick else 6))
        errs = {m: {h: [] for h in hs} for m in ("ols", "bvar", "rw")}
        when = {h: [] for h in hs}
        ls_b, ls_o, ls_when = [], [], []
        lam = None
        lam_hist = []
        grid = np.exp(np.linspace(np.log(0.02), np.log(2.0), 14))
        for k, t in enumerate(origins):
            hist = Y[:t]
            if lam is None or k % 12 == 0:
                lam = Bv.choose_lambda_ml(hist, p, grid=grid)["best"]
                lam_hist.append((str(idx[t].date()), lam))
            ro = V.fit_var(hist, p)
            post = Bv.fit_bvar(hist, p, lam)
            c, kk = post.mean_coefs()
            rb = V.VARResult(c, kk, ro.sigma, ro.sigma_mle, ro.resid, p, len(names), ro.nobs, ro.XtX_inv, hist, "c")
            hmax = max(hs)
            fo, fb = V.forecast_mean(ro, hmax), V.forecast_mean(rb, hmax)
            for h in hs:
                if t + h - 1 < len(Y):
                    act = Y[t + h - 1]
                    errs["ols"][h].append(act - fo[h - 1])
                    errs["bvar"][h].append(act - fb[h - 1])
                    errs["rw"][h].append(act - hist[-1])
                    when[h].append(str(idx[t + h - 1].date()))
            x = np.concatenate([hist[-p:][::-1].reshape(-1), [1.0]])
            ls_b.append(post.predictive_logpdf(Y[t], x))
            ls_o.append(stats.multivariate_normal.logpdf(Y[t], mean=fo[0], cov=ro.sigma))
            ls_when.append(str(idx[t].date()))
        covid = lambda ds: np.array([("2020-03-01" <= x <= "2021-12-31") for x in ds])  # noqa: E731
        res_h = {}
        for h in hs:
            eo, eb, er = (np.array(errs[m][h]) for m in ("ols", "bvar", "rw"))
            ex = ~covid(when[h])
            row = {"n": len(eo), "rmsfe": {m: np.sqrt((np.array(errs[m][h]) ** 2).mean(0)) for m in errs},
                   "rmsfe_ex_covid": {m: np.sqrt((np.array(errs[m][h])[ex] ** 2).mean(0)) for m in errs},
                   "dm_bvar_vs_ols": [_dm_stat(eb[:, j], eo[:, j], h) for j in range(len(names))],
                   "dm_bvar_vs_rw": [_dm_stat(eb[:, j], er[:, j], h) for j in range(len(names))],
                   "dm_bvar_vs_ols_ex_covid": [_dm_stat(eb[ex, j], eo[ex, j], h) for j in range(len(names))]}
            row["total_msfe_ratio_bvar_over_ols"] = float(np.mean(np.sum(eb**2, 1)) / np.mean(np.sum(eo**2, 1)))
            row["total_msfe_ratio_bvar_over_ols_ex_covid"] = float(np.mean(np.sum(eb[ex] ** 2, 1)) / np.mean(np.sum(eo[ex] ** 2, 1)))
            row["total_msfe_ratio_bvar_over_rw"] = float(np.mean(np.sum(eb**2, 1)) / np.mean(np.sum(er**2, 1)))
            res_h[str(h)] = row
        ex1 = ~covid(ls_when)
        out[key] = {"names": names, "n_origins": len(origins), "first_origin": str(idx[origins[0]].date()), "last_origin": str(idx[origins[-1]].date()),
                    "regressors_per_equation": len(names) * p + 1, "by_horizon": res_h,
                    "logscore_1step": {"bvar": float(np.mean(ls_b)), "ols_plugin_gaussian": float(np.mean(ls_o)),
                                       "bvar_ex_covid": float(np.mean(np.array(ls_b)[ex1])), "ols_ex_covid": float(np.mean(np.array(ls_o)[ex1])),
                                       "median_bvar_minus_ols": float(np.median(np.array(ls_b) - np.array(ls_o)))},
                    "lambda_history": lam_hist}
        _t(f"forecast {key}", t0)
    cfg = {"quick": quick, "p": p, "horizons": hs, "first_origin": first_origin, "series": ids, "scheme": "expanding window, lambda re-chosen by marginal likelihood every 12 origins",
           "leakage": "uses FINAL-vintage (revised) data for estimation AND evaluation: this is pseudo-out-of-sample, not real-time. No look-ahead in the model fit itself (data up to the origin only)."}
    return [record_run("var_family_us_forecast", cfg, out, store.provenance_for(_ds(ids), "pseudo-OOS BVAR vs OLS VAR vs random walk, final vintage"))]


# ------------------------------------------------------------------------------------- real-time vintage
def run_us_vintage(quick: bool) -> list[dict]:
    t0 = time.time()
    vintages = ["2008-06-30", "2012-06-29", "2019-12-31"] if not quick else ["2008-06-30"]
    ids_used = {"FEDFUNDS", "DGS10"}
    latest = {s: monthly(s) for s in ("CPIAUCSL", "INDPRO", "UNRATE", "FEDFUNDS", "DGS10")}
    ids_used |= {"CPIAUCSL", "INDPRO", "UNRATE"}
    ds = [fred.dataset_id("FEDFUNDS"), fred.dataset_id("DGS10"), fred.dataset_id("CPIAUCSL"), fred.dataset_id("INDPRO"), fred.dataset_id("UNRATE")]
    rows = []
    H, p = 12, 12
    for vd in vintages:
        try:
            vint = {s: fred.vintage(s, vd) for s in ("CPIAUCSL", "INDPRO", "UNRATE")}
        except store.DataUnavailableError as e:  # report, never substitute
            rows.append({"vintage": vd, "error": str(e)[:200]})
            continue
        for s in vint:
            ds.append(fred.dataset_id(s, vd))
            vint[s].index = vint[s].index.to_period("M").to_timestamp()
        last = min(vint[s].dropna().index[-1] for s in vint)
        def mk(src, last=last):
            sl = lambda ser: ser.loc[:last]  # noqa: E731
            return pd.DataFrame({"lip": 100 * np.log(sl(src["INDPRO"])), "lcpi": 100 * np.log(sl(src["CPIAUCSL"])), "unrate": sl(src["UNRATE"]),
                                 "ffr": sl(latest["FEDFUNDS"]), "y10": sl(latest["DGS10"])}).loc["1962-01-01":].dropna()
        dv = mk(vint)
        dl = mk({"INDPRO": latest["INDPRO"], "CPIAUCSL": latest["CPIAUCSL"], "UNRATE": latest["UNRATE"]})
        res = {"vintage": vd, "last_obs": str(last.date()), "n_obs_vintage": int(len(dv))}
        fcs = {}
        for tag, d in (("as_published", dv), ("revised_data_same_window", dl)):
            Y = d.to_numpy()
            ml = Bv.choose_lambda_ml(Y, p, grid=np.exp(np.linspace(np.log(0.02), np.log(2.0), 14)))
            post = Bv.fit_bvar(Y, p, ml["best"])
            c, k = post.mean_coefs()
            r = V.VARResult(c, k, post.posterior_mean_sigma(), post.posterior_mean_sigma(), np.zeros((1, 5)), p, 5, post.T, np.eye(p * 5 + 1), Y, "c")
            fcs[tag] = V.forecast_mean(r, H)
            res[f"lambda_{tag}"] = ml["best"]
        names = list(dv.columns)
        # NOTE on units: INDPRO/CPI vintages are re-based over time (index = 100 in a different base year), so LEVELS of an old vintage and of
        # the latest vintage are not comparable. Everything below is therefore measured as the CHANGE since the last published observation.
        fut_idx = pd.date_range(last + pd.offsets.MonthBegin(1), periods=H, freq="MS")
        lat = pd.DataFrame({"lip": 100 * np.log(latest["INDPRO"]), "lcpi": 100 * np.log(latest["CPIAUCSL"]), "unrate": latest["UNRATE"],
                            "ffr": latest["FEDFUNDS"], "y10": latest["DGS10"]})
        real = lat.reindex(fut_idx).to_numpy() - lat.loc[last].to_numpy()[None, :]
        chg = {tag: fcs[tag] - d.to_numpy()[-1][None, :] for tag, d in (("as_published", dv), ("revised_data_same_window", dl))}
        res["names"] = names
        res["forecast_change_as_published"] = chg["as_published"]
        res["forecast_change_revised_same_window"] = chg["revised_data_same_window"]
        res["realized_change_latest_vintage"] = real
        res["forecast_dates"] = [str(x.date()) for x in fut_idx]
        err = real - chg["as_published"]
        res["rmse_change_as_published_by_var"] = np.sqrt(np.nanmean(err**2, axis=0))
        res["rmse_change_revised_window_by_var"] = np.sqrt(np.nanmean((real - chg["revised_data_same_window"]) ** 2, axis=0))
        # revision size of the last 12 monthly growth rates (100 dlog for IP and CPI, change in pp for the unemployment rate)
        rv = {}
        for s_, nm in (("INDPRO", "lip"), ("CPIAUCSL", "lcpi"), ("UNRATE", "unrate")):
            a_ = vint[s_].dropna().iloc[-13:]
            b_ = latest[s_].reindex(a_.index)
            if s_ == "UNRATE":
                da, db = a_.diff().iloc[1:], b_.diff().iloc[1:]
            else:
                da, db = (100 * np.log(a_)).diff().iloc[1:], (100 * np.log(b_)).diff().iloc[1:]
            rv[nm] = {"mean_abs_revision_last12_monthly_change": float(np.nanmean(np.abs(db - da))), "last_month_revision": float(db.iloc[-1] - da.iloc[-1]),
                      "mean_abs_monthly_change_latest": float(np.nanmean(np.abs(db)))}
        res["revision_last12"] = rv
        res["forecast_diff_as_pub_vs_revised_h12"] = chg["as_published"][-1] - chg["revised_data_same_window"][-1]
        rows.append(res)
        _t(f"vintage {vd}", t0)
    cfg = {"quick": quick, "vintages": vintages, "H": H, "p": p,
           "note": "CPI, INDPRO, UNRATE from ALFRED as published on the vintage date; FFR and 10Y are not revised and are taken from the latest series truncated at the same last date. "
                   "Realised values are the LATEST vintage (i.e. revised), not the first release; the vintage date may be later than the series' last observation by the publication lag."}
    return [record_run("var_family_us_vintage", cfg, {"vintages": rows}, store.provenance_for(ds, "ALFRED real-time vintage forecasting"))]


# ----------------------------------------------------------------------------------------------- US ESG
def run_us_esg(quick: bool) -> list[dict]:
    t0 = time.time()
    ids = ["FEDFUNDS", "CPIAUCSL", "UNRATE", "DGS10"]
    raw = {i: monthly(i) for i in ids}
    d = pd.DataFrame({"lcpi": 100 * np.log(raw["CPIAUCSL"]), "unrate": raw["UNRATE"], "ffr": raw["FEDFUNDS"], "spread": raw["DGS10"] - raw["FEDFUNDS"]})
    d_all = d.copy()  # un-trimmed: realised values after a data hole stay NaN (never filled) for the overlay
    d = _window(d, "1962-01-01", None)
    names = list(d.columns)
    p = 12
    n_paths = 1500 if quick else 6000
    grid = np.exp(np.linspace(np.log(0.02), np.log(2.0), 20))
    out = {}
    for tag, origin, H in (("covid_origin_2019-12", "2019-12-01", 24), ("recent_origin_2025-09", "2025-09-01", 12)):
        o = pd.Timestamp(origin)
        hist = d.loc[:o]
        Y = hist.to_numpy()
        rng = _rng(60, int(o.year * 100 + o.month))
        ml = Bv.choose_lambda_ml(Y, p, grid=grid)
        post = Bv.fit_bvar(Y, p, ml["best"])
        sc = SC.generate(post, Y, names, H, n_paths, rng, meta={"origin": origin, "sample_start": str(hist.index[0].date())})
        qs = (0.05, 0.16, 0.5, 0.84, 0.95)
        fut_idx = pd.date_range(o + pd.offsets.MonthBegin(1), periods=H, freq="MS")
        real = d_all.reindex(fut_idx)
        # inflation (yoy, %) from level paths + history
        lc_hist = hist["lcpi"].to_numpy()
        full = np.concatenate([np.repeat(lc_hist[None, -12:], len(sc.paths), 0), sc.paths[:, :, 0]], axis=1)
        yoy = full[:, 12:] - full[:, :-12]
        yoy_real = (d_all["lcpi"].reindex(pd.date_range(o - pd.DateOffset(months=11), periods=H + 12, freq="MS")).to_numpy())
        yoy_real = yoy_real[12:] - yoy_real[:-12]
        un0, ff0 = float(hist["unrate"].iloc[-1]), float(hist["ffr"].iloc[-1])
        events = {
            "unrate_exceeds_last_plus_1pp_any": SC.event_probability(sc.paths, 1, ">", un0 + 1.0, "any"),
            "unrate_exceeds_last_plus_2pp_any": SC.event_probability(sc.paths, 1, ">", un0 + 2.0, "any"),
            "ffr_below_last_minus_1pp_end": SC.event_probability(sc.paths, 2, "<", ff0 - 1.0, "end"),
            "ffr_below_0.25_any": SC.event_probability(sc.paths, 2, "<", 0.25, "any"),
            "spread_negative_any": SC.event_probability(sc.paths, 3, "<", 0.0, "any"),
            "yoy_inflation_above_4pct_end": {"prob": float((yoy[:, -1] > 4.0).mean()), "mc_se": float(np.sqrt((yoy[:, -1] > 4).mean() * (yoy[:, -1] <= 4).mean() / len(yoy))), "n": len(yoy)},
        }
        realized_events = {
            "unrate_max_minus_last": float(np.nanmax(real["unrate"].to_numpy()) - un0) if real["unrate"].notna().any() else None,
            "ffr_end_minus_last": float(real["ffr"].iloc[-1] - ff0) if np.isfinite(real["ffr"].iloc[-1]) else None,
            "yoy_inflation_end": float(yoy_real[-1]) if np.isfinite(yoy_real[-1]) else None,
            "ffr_min": float(np.nanmin(real["ffr"].to_numpy())) if real["ffr"].notna().any() else None,
        }
        # pit of realized path (marginal)
        rr = real.to_numpy()
        pit = np.where(np.isfinite(rr), (sc.paths < rr[None]).mean(0), np.nan)
        # conditional: policy-rate path +100bp over 6 months then flat (hard path), policy-shock attribution and all-shock WZ
        ff_path = np.full(H, np.nan)
        ff_path[:6] = ff0 + np.linspace(1 / 6, 1.0, 6)
        ff_path[6:] = ff0 + 1.0
        cond_pol = SC.conditional_forecast(post, Y, names, H, {2: ff_path}, 1500 if quick else 3000, rng, free_shocks=[2])
        cond_all = SC.conditional_forecast(post, Y, names, H, {2: ff_path}, 1500 if quick else 3000, rng)
        def yoy_of(paths, lc_hist=lc_hist):
            f = np.concatenate([np.repeat(lc_hist[None, -12:], len(paths), 0), paths[:, :, 0]], axis=1)
            return f[:, 12:] - f[:, :-12]
        out[tag] = {
            "origin": origin, "H": H, "lambda": ml["best"], "lambda_at_boundary": ml["at_boundary"], "sample_start": str(hist.index[0].date()), "n_obs": len(hist),
            "dates": [str(x.date()) for x in fut_idx], "names": names, "quantile_levels": qs,
            "fan": sc.quantiles(qs), "mean": sc.mean(), "yoy_fan": np.quantile(yoy, qs, axis=0), "yoy_real": yoy_real, "realized": real.to_numpy(),
            "history_tail": hist.iloc[-36:].to_numpy(), "history_tail_dates": [str(x.date()) for x in hist.index[-36:]],
            "last_values": {"unrate": un0, "ffr": ff0, "spread": float(hist["spread"].iloc[-1])}, "events": events, "realized_events": realized_events,
            "pit_realized_marginal": pit, "n_paths": n_paths,
            "cond_policy_shocks": {"fan": cond_pol.quantiles(qs), "yoy_fan": np.quantile(yoy_of(cond_pol.paths), qs, axis=0), "target_ffr": ff_path,
                                    "max_abs_constraint_error": float(np.nanmax(np.abs(cond_pol.paths[:, :, 2] - ff_path[None]))),
                                    "unrate_exceeds_last_plus_1pp_any": SC.event_probability(cond_pol.paths, 1, ">", un0 + 1.0, "any")},
            "cond_all_shocks": {"fan": cond_all.quantiles(qs), "yoy_fan": np.quantile(yoy_of(cond_all.paths), qs, axis=0),
                                 "unrate_exceeds_last_plus_1pp_any": SC.event_probability(cond_all.paths, 1, ">", un0 + 1.0, "any")},
        }
        _t(f"esg {tag}", t0)
    cfg = {"quick": quick, "p": p, "model": "Minnesota BVAR on [100 log CPI, UNRATE, FFR, 10Y-FFR spread], lambda by marginal likelihood",
           "series": ids, "leakage": "model sees data up to the origin only; realised values after the origin are used only for the overlay/PIT. Final-vintage data (CPI/UNRATE revised) are used.",
           "caveat": "ZLB: linear-Gaussian model has no lower bound on FFR; Gaussian errors; constant parameters"}
    return [record_run("var_family_us_esg", cfg, out, store.provenance_for(_ds(ids), "scenario generator on US macro data"))]


# --------------------------------------------------------------------------------------------------- Sweden
def run_sweden(quick: bool) -> list[dict]:
    t0 = time.time()
    ids = ["IR3TIB01SEM156N", "CCUSMA02SEM618N", "SWECPIALLMINMEI", "LRHUTTTTSEM156S", "FEDFUNDS"]
    try:
        raw = {i: monthly(i) for i in ids}
    except store.DataUnavailableError as e:
        return [record_run("var_family_sweden", {"quick": quick, "status": "data unavailable"}, {"status": f"not estimated: {e}"[:300]},
                           Provenance(synthetic=False, source="FRED (unavailable)", note="download failed; nothing substituted"))]
    avail = {i: [str(raw[i].dropna().index[0].date()), str(raw[i].dropna().index[-1].date()), int(raw[i].notna().sum())] for i in ids}
    df = pd.DataFrame({"ffr": raw["FEDFUNDS"], "unemp": raw["LRHUTTTTSEM156S"], "lcpi": 100 * np.log(raw["SWECPIALLMINMEI"]),
                       "rate": raw["IR3TIB01SEM156N"], "lsek": 100 * np.log(raw["CCUSMA02SEM618N"])})
    d = _window(df, "1993-01-01", None)
    names = list(d.columns)
    Y = d.to_numpy()
    p = 6
    out: dict = {"series_available": avail, "names": names, "start": str(d.index[0].date()), "end": str(d.index[-1].date()), "n_obs": int(len(d)), "p": p, "H": 36}
    irate, icpi, isek = names.index("rate"), names.index("lcpi"), names.index("lsek")
    H = 36
    rng = _rng(70)
    res = V.fit_var(Y, p)
    out["ic_lags"] = V.select_lag(Y, 12)["best"]
    out["stable"] = bool(res.is_stable())
    bt = V.bootstrap_irf(res, H, 99 if quick else 299, rng, level=0.68)
    bt90 = V.bootstrap_irf(res, H, 99 if quick else 299, rng, level=0.90)
    chol = {"point": bt["point"][:, :, irate], "lo": bt["lo"][:, :, irate], "hi": bt["hi"][:, :, irate], "lo90": bt90["lo"][:, :, irate], "hi90": bt90["hi"][:, :, irate],
            "frac_positive_sek_usd": (bt["draws"][:, :, isek, irate] > 0).mean(0), "frac_positive_cpi": (bt["draws"][:, :, icpi, irate] > 0).mean(0)}
    chol["exchange_rate_puzzle"] = {"sek_per_usd_rises_h1_24_band68_above_zero": bool(np.any(bt["lo"][1:25, isek, irate] > 0)),
                                     "sek_per_usd_rises_h1_24_band90_above_zero": bool(np.any(bt90["lo"][1:25, isek, irate] > 0)),
                                     "resp_h1_12_24_36": [float(bt["point"][h, isek, irate]) for h in (1, 12, 24, 36)]}
    chol["price_puzzle"] = _summ_band(bt["point"][:, icpi, irate], bt["lo"][:, icpi, irate], bt["hi"][:, icpi, irate], 24)
    out["cholesky_ols"] = chol
    # BVAR
    ml = Bv.choose_lambda_ml(Y, p, grid=np.exp(np.linspace(np.log(0.02), np.log(2.0), 25)))
    post = Bv.fit_bvar(Y, p, ml["best"])
    pi = Bv.posterior_irf(post, H, 300 if quick else 1000, rng, level=0.68)
    out["cholesky_bvar"] = {"lambda": ml["best"], "median": pi["median"][:, :, irate], "lo": pi["lo"][:, :, irate], "hi": pi["hi"][:, :, irate],
                            "frac_positive_sek_usd": (pi["draws"][:, :, isek, irate] > 0).mean(0)}
    # sign: Swedish rate up and CPI down h=0..5, exchange rate and unemployment unrestricted -> tests the exchange-rate puzzle
    hor = tuple(range(0, 6))
    rest = [S.SignRestriction(0, irate, +1, hor), S.SignRestriction(0, icpi, -1, hor)]
    cd, _, sd = post.draw(150 if quick else 400, rng)
    sg = S.sign_restricted_posterior(cd, sd, rest, H, rng, rot_per_draw=2, tries_per_draw=3000)
    if sg["irfs"].shape[0]:
        bs = S.band_summary(sg["irfs"], 0.68)
        out["sign"] = {"accept_rate": sg["accept_rate"], "frac_draws_nonempty": sg["frac_draws_nonempty"], "n_accepted": int(sg["irfs"].shape[0]),
                       "median": bs["median"][:, :, 0], "lo": bs["lo"][:, :, 0], "hi": bs["hi"][:, :, 0],
                       "frac_positive_sek_usd": (sg["irfs"][:, :, isek, 0] > 0).mean(0),
                       "restrictions": "Swedish 3M rate >= 0 and CPI <= 0 for h=0..5; exchange rate, unemployment and Fed funds unrestricted"}
    else:
        out["sign"] = {"accept_rate": sg["accept_rate"], "n_accepted": 0}
    lp = LP.local_projection(Y, irate, p, H, level=0.68)
    out["lp"] = {"irf": lp["irf"], "lo": lp["lo"], "hi": lp["hi"], "scale": lp["scale"]}
    out["rate_shock_sd_pp"] = float(V.cholesky_impact(res.sigma)[irate, irate])
    out["neg_rate_months"] = int(np.sum(d["rate"].to_numpy() < 0))
    _t("sweden", t0)
    cfg = {"quick": quick, "window": [out["start"], out["end"]], "series": ids,
           "ordering": "[Fed funds (foreign, ordered first, not block-exogenous), SE unemployment (SA), 100 log SE CPI, SE 3M interbank rate, 100 log SEK per USD]",
           "caveats": "OECD main-economic-indicator mirrors on FRED; monthly industrial production stops 2023-12 and CPI stops 2025-03, so activity = unemployment and the sample ends 2025-03; "
                      "SEK/USD (not a trade-weighted rate); inflation-targeting regime from 1993 and floating krona from Nov 1992 -> window starts 1993-01; negative policy rates 2015-2019 occur in the sample",
           "leakage": "no forecasting; final-vintage data"}
    return [record_run("var_family_sweden", cfg, out, store.provenance_for(_ds(ids), "Sweden small open economy VAR"))]


# ======================================================================================================= main
def run(quick: bool = False) -> list[dict]:
    t0 = time.time()
    recs = []
    for name, fn in (("var_sim", run_var_sim), ("bvar_sim", run_bvar_sim), ("svar_sim", run_svar_sim), ("lp_var_sim", run_lp_var_sim), ("esg_sim", run_esg_sim)):
        r = fn(quick)
        recs.append(r)
        _t(name, t0)
    for name, fn in (("us_monetary", run_us_monetary), ("us_forecast", run_us_forecast), ("us_vintage", run_us_vintage), ("us_esg", run_us_esg), ("sweden", run_sweden)):
        try:
            r = fn(quick)
        except store.DataUnavailableError as e:
            print(f"  REAL-DATA STEP {name} SKIPPED (data unavailable): {e}")
            continue
        recs.extend(r if isinstance(r, list) else [r])
        _t(name, t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(a.quick)
    print(f"wrote {len(out)} records")
