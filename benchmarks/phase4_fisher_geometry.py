"""Phase 4 / Fisher information, information geometry and a Fisher-information ABSTAIN trigger.

SYNTHETIC records (synthetic=True; simulators with known truth):
  fisher_validation      - jax likelihoods vs numpy modules; analytic Fisher information (Gaussian, exponential family, AR(1))
  fisher_cramer_rao      - inverse Fisher information vs simulated covariance of the MLE (Gaussian, AR(1), GARCH, Hawkes, 2-regime MS)
  fisher_identification  - near-critical Hawkes, weakly separated regimes, persistent GARCH: spectrum, condition number, sloppiness
  fisher_geometry        - Fisher-Rao geodesics of the Gaussian family (closed form vs ODE), local KL, Jeffreys prior
  fisher_natural_gradient- natural vs ordinary gradient on ill-conditioned logistic MLE
  fisher_trigger_synthetic - rolling GARCH-information trigger: detection, delay, false alarms under known changes
REAL-DATA record (synthetic=False; axiom.data only, pinned by SHA-256):
  fisher_real_trigger    - the same trigger on the daily US market excess return (Fama-French, 1926-2026): does it predict
                           worse GARCH variance-forecast loss / larger forward volatility and drawdown, beyond trailing volatility?

The trigger definition is documented in ``axiom.geometry.fisher`` (module docstring) and was fixed before looking at real data.
Research only; nothing here is investment advice. Usage: PYTHONPATH=. python benchmarks/phase4_fisher_geometry.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import time

import jax.numpy as jnp
import numpy as np

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred, french
from axiom.data.store import provenance_for
from axiom.econometrics import garch as G
from axiom.econometrics import regime_switching as MS
from axiom.geometry import fisher as fi
from axiom.stochastic import hawkes as H


def _syn(seed: int, note: str) -> Provenance:
    return Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy/jax)", seed=seed, note=note)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# =============================================================================================== SYNTHETIC
def validation(quick: bool) -> dict:
    rng = np.random.default_rng(1)
    out: dict = {}
    # likelihood cross-checks (max relative differences over several parameter points)
    y = np.asarray(fi.MODELS["garch"].simulate(np.array([0.03, 0.05, 0.1, 0.85]), 2000, rng)[0])
    pts = [[0.03, 0.05, 0.1, 0.85], [0.0, 0.2, 0.05, 0.9], [-0.01, 0.01, 0.2, 0.7]]
    out["garch_ll_max_rel_diff"] = max(
        abs(float(fi.garch_ll(np.array(p), y)) - G._total_ll("garch", "normal", np.array(p), y)) / abs(G._total_ll("garch", "normal", np.array(p), y))
        for p in pts
    )
    T = 150.0
    t = H.simulate_thinning(0.5, 0.6, 1.0, T, rng)
    d = fi.pad_times(t, T)
    pts = [(0.5, 0.6, 1.0), (0.3, 0.9, 2.5), (1.0, 0.1, 0.4)]
    out["hawkes_ll_max_rel_diff"] = max(abs(float(fi.hawkes_ll(np.array(p), *d)) - H.loglik(p, t, T)) / abs(H.loglik(p, t, T)) for p in pts)
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    ym, _ = MS.simulate_ms(1500, [0.0, 1.0], [1.0, 3.0], P, rng)
    th = np.array([0.1, 0.9, 1.1, 2.5, 0.94, 0.88])
    ref = MS.hamilton_filter(ym, th[:2], th[2:4], np.array([[0.94, 0.06], [0.12, 0.88]]))["loglik"]
    out["ms_ll_max_rel_diff"] = abs(float(fi.ms_ll(th, jnp.asarray(ym))) - ref) / abs(ref)
    # Gaussian: autodiff observed information at the MLE vs analytic, MC expected information vs analytic
    yg = jnp.asarray(rng.normal(0.3, 1.7, 500))
    mu, s2 = float(yg.mean()), float(yg.var())
    J = fi.observed_information(fi.gaussian_ll, [mu, s2], yg)
    Fa0 = fi.gaussian_fisher([mu, s2], 500.0)
    out["gaussian_observed_vs_analytic_max_rel"] = float(np.max(np.abs(J - Fa0)) / np.max(np.abs(Fa0)))
    th = np.array([0.5, 2.0])
    r = fi.expected_information_mc(fi.MODELS["gaussian"], th, 50, 2000 if quick else 20000, rng)
    Fa = fi.gaussian_fisher(th, 50.0)
    out["gaussian_mc"] = {"F_mc": r["F"], "F_analytic": Fa, "z_scores": (r["F"] - Fa) / r["F_se"], "score_mean_z": r["score_mean"] / r["score_mean_se"]}
    # exponential family: observed information at the MLE vs closed form
    ex = rng.exponential(1 / 2.5, 400)
    lam = 1 / ex.mean()
    po = rng.poisson(4.0, 400).astype(float)
    be = (rng.random(400) < 0.3).astype(float)
    out["expfam"] = {
        "exponential": [fi.observed_information(fi.exponential_ll, [lam], jnp.asarray(ex))[0, 0], 400 / lam**2],
        "poisson": [fi.observed_information(fi.poisson_ll, [po.mean()], jnp.asarray(po))[0, 0], 400 / po.mean()],
        "bernoulli": [fi.observed_information(fi.bernoulli_ll, [be.mean()], jnp.asarray(be))[0, 0], 400 / (be.mean() * (1 - be.mean()))],
    }
    th = np.array([0.2, 0.6, 1.5])
    r = fi.expected_information_mc(fi.MODELS["ar1"], th, 300, 500 if quick else 4000, rng)
    Fa = fi.ar1_fisher(th, 300.0)
    out["ar1_mc"] = {"F_mc": r["F"], "F_analytic": Fa, "z_scores": (r["F"] - Fa) / r["F_se"]}
    th = np.array([0.0, 0.05, 0.08, 0.90])
    r = fi.expected_information_mc(fi.MODELS["garch"], th, 600, 60 if quick else 400, rng)
    out["garch_information_equality"] = {"F_mc": r["F"], "J_mean": r["J_mean"], "z_scores": (r["F"] - r["J_mean"]) / np.sqrt(r["F_se"] ** 2 + r["J_se"] ** 2)}
    return record_run("fisher_validation", {"quick": quick}, out, _syn(1, "likelihood validation and analytic information checks"))


def cramer_rao(quick: bool) -> dict:
    rng = np.random.default_rng(2)
    R = 60 if quick else 200
    M = 40 if quick else 120
    cases = {
        "gaussian_n100": ("gaussian", [0.0, 1.0], 100, R * 3),
        "ar1_n500": ("ar1", [0.1, 0.6, 1.0], 500, R),
        "garch_n1000": ("garch", [0.0, 0.05, 0.08, 0.90], 1000, R),
        "hawkes_T300": ("hawkes", [0.5, 0.5, 1.0], 300.0, R),
        "ms2_n1500": ("ms2", [0.0, 1.5, 1.0, 2.0, 0.95, 0.90], 1500, R),
    }
    out = {}
    for k, (m, th, n, nr) in cases.items():
        t0 = time.time()
        res = fi.cramer_rao_study(fi.MODELS[m], th, n, nr, rng, n_mc_info=M)
        res["seconds"] = time.time() - t0
        out[k] = res
    return record_run("fisher_cramer_rao", {"quick": quick, "reps": R, "mc_info_reps": M, "start": "MLE started at the true value (no global search)"}, out, _syn(2, "Cramer-Rao efficiency study"))


def identification(quick: bool) -> dict:
    rng = np.random.default_rng(3)
    M = 30 if quick else 60
    out: dict = {"hawkes": [], "ms2": [], "garch": []}
    T = 150.0 if quick else 200.0
    for nb in (0.3, 0.6, 0.9, 0.97, 0.995):
        th = np.array([0.2, nb * 1.0, 1.0])  # (mu, alpha, beta), branching ratio alpha/beta
        F = fi.expected_information_mc(fi.MODELS["hawkes"], th, T, M, rng)["F"] / T
        sp_raw, sp_log = fi.information_spectrum(F), fi.information_spectrum(fi.log_param_information(F, th))
        inv = np.linalg.inv(F * T)
        # sd of the branching ratio n = alpha / beta by the delta method (gradient (0, 1/beta, -alpha/beta^2))
        g = np.array([0.0, 1.0 / th[2], -th[1] / th[2] ** 2])
        out["hawkes"].append({"branching": nb, "theta": th, "F_per_time": F, "raw": sp_raw, "log": sp_log, "sd_branching_T": float(math.sqrt(g @ inv @ g)), "T": T})
    n = 1500
    for dm in (0.25, 0.5, 1.0, 2.0, 3.0):
        th = np.array([0.0, dm, 1.0, 1.0, 0.95, 0.90])  # equal variances: regimes differ only in the mean by dm sigma
        F = fi.expected_information_mc(fi.MODELS["ms2"], th, n, M, rng)["F"]
        keep = [0, 1, 2, 3, 4, 5]
        sp = fi.information_spectrum(F[np.ix_(keep, keep)])
        out["ms2"].append({"separation": dm, "theta": th, "n": n, "spectrum": sp, "crb_sd": np.sqrt(np.diag(np.linalg.inv(F)))})
    for pers in (0.5, 0.9, 0.98, 0.995, 0.999):
        al = 0.08
        th = np.array([0.0, 1.0 - pers, al, pers - al])
        F = fi.expected_information_mc(fi.MODELS["garch"], th, 1000, M, rng)["F"]
        sub = F[1:, 1:]
        out["garch"].append({"persistence": pers, "theta": th, "log": fi.information_spectrum(fi.log_param_information(sub, th[1:])), "raw": fi.information_spectrum(sub),
                             "crb_sd_persistence": float(math.sqrt(np.array([0, 1.0, 1.0]) @ np.linalg.inv(sub) @ np.array([0, 1.0, 1.0])))})
    return record_run("fisher_identification", {"quick": quick, "mc_reps": M}, out, _syn(3, "information spectrum near identification failure"))


def geometry(quick: bool) -> dict:
    out: dict = {}
    rng = np.random.default_rng(4)
    base_pts = [(0.0, 0.4), (0.0, 1.0), (0.0, 2.5)]
    fans = []
    worst = 0.0
    for p in base_pts:
        for ang in np.linspace(0.0, 2 * math.pi, 13)[:-1]:
            u = np.array([math.cos(ang), math.sin(ang)])
            g = np.asarray(fi.gaussian_metric(jnp.asarray(p)))
            v = u / math.sqrt(u @ g @ u)  # unit Fisher speed: reaches Fisher-Rao distance 1 at t = 1
            _, X, length, speed = fi.integrate_geodesic(fi.gaussian_metric, np.array(p), v, 1.0, 60)
            dcf = fi.gaussian_fisher_rao(p, X[-1])
            worst = max(worst, abs(dcf - 1.0), abs(length - 1.0))
            fans.append({"base": p, "angle": float(ang), "mu": X[:, 0], "sigma": X[:, 1], "ode_length": length, "closed_form_to_end": dcf})
    out["fans"] = fans
    out["geodesic_max_abs_error"] = worst
    # same Euclidean displacement, very different Fisher-Rao length
    out["scale_vs_location"] = {"d_mu_at_sigma_0.1": fi.gaussian_fisher_rao((0.0, 0.1), (0.5, 0.1)), "d_mu_at_sigma_2": fi.gaussian_fisher_rao((0.0, 2.0), (0.5, 2.0))}
    # local KL = 0.5 d' F d
    th = np.array([0.4, 1.3])
    g = np.asarray(fi.gaussian_metric(jnp.asarray(th)))
    kl = []
    for h in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4):
        d = h * np.array([0.6, -0.8])
        k = fi.kl_gaussian(tuple(th), tuple(th + d))
        q = 0.5 * d @ g @ d
        lam = 2.0
        ke, qe = fi.kl_exponential(lam, lam + h), 0.5 * h * h / lam**2
        kl.append({"h": h, "gauss_ratio": k / q, "gauss_rel_err": abs(k / q - 1), "exp_ratio": ke / qe, "exp_rel_err": abs(ke / qe - 1)})
    out["local_kl"] = kl
    sl = np.polyfit(np.log([r["h"] for r in kl]), np.log([r["gauss_rel_err"] for r in kl]), 1)[0]
    out["local_kl_order"] = float(sl)
    # Jeffreys prior
    s = 1.7
    j_s2 = math.exp(fi.jeffreys_log_density(fi.gaussian_fisher([0.0, s * s])))
    j_s = math.exp(fi.jeffreys_log_density(np.asarray(fi.gaussian_metric(jnp.array([0.0, s])))))
    from scipy import integrate

    nrm, _ = integrate.quad(lambda p: math.exp(fi.jeffreys_log_density(np.array([[1.0 / (p * (1 - p))]]))), 0, 1)
    out["jeffreys"] = {"gauss_sigma2_density": j_s2, "closed_form": 1 / (math.sqrt(2) * s**3), "gauss_sigma_density": j_s, "transformed": j_s2 * 2 * s, "bernoulli_normaliser": nrm, "pi": math.pi}
    del rng
    return record_run("fisher_geometry", {"quick": quick}, out, _syn(4, "Fisher-Rao geometry of the Gaussian family"))


def natural_gradient(quick: bool) -> dict:
    rng = np.random.default_rng(5)
    res = []
    for cond in (1e1, 1e2, 1e3, 1e4):
        X, y = fi.make_logistic_problem(1000, 6, cond, rng)
        r = fi.natural_vs_ordinary_gradient(X, y, tol=1e-6, max_iter=4000 if quick else 20000)
        r["cond_target"] = cond
        res.append(r)
    return record_run("fisher_natural_gradient", {"quick": quick, "tol": 1e-6, "gd_step": "1/L", "gd_cap": 4000 if quick else 20000}, {"runs": res}, _syn(5, "logistic regression MLE"))


SCENARIOS = ("null", "level_shift", "param_shift", "drift_critical")


def trigger_synthetic(quick: bool) -> dict:
    cfg = fi.TriggerConfig()
    n, change = 3200, 2000
    reps = 4 if quick else 12
    rng = np.random.default_rng(6)
    out: dict = {}
    keep = {}
    for sc in SCENARIOS:
        agg: dict = {k: [] for k in ("T1", "T2", "T3", "vol")}
        for r in range(reps):
            y = fi.simulate_garch_path(n, fi.scenario_theta_fn(sc, change), rng)
            info = fi.rolling_garch_information(y, cfg)
            stats = {"T1": info["T1"], "T2": info["T2"], "T3": info["T3"], "vol": fi.realized_variance_stat(y, cfg)}
            for k, s in stats.items():
                z = fi.robust_z(s, cfg)
                agg[k].append(fi.detection_summary(z, info["end_idx"], change, cfg.z_threshold))
                if r == 0 and k in ("T1", "vol"):
                    keep.setdefault(sc, {})[k] = {"stat": s, "z": z}
            if r == 0:
                keep[sc]["end_idx"] = info["end_idx"]
                keep[sc]["alpha"], keep[sc]["beta"] = info["alpha"], info["beta"]
        out[sc] = {}
        for k, lst in agg.items():
            det = np.array([d["detected"] for d in lst])
            delay = np.array([d["delay"] for d in lst])
            out[sc][k] = {
                "detection_rate": float(det.mean()),
                "median_delay": float(np.nanmedian(delay)) if det.any() else None,
                "pre_alarm_rate": float(np.nanmean([d["pre_alarm_rate"] for d in lst])),
                "pre_any_alarm_rate": float(np.mean([d["pre_any_alarm"] for d in lst])),
                "post_alarm_rate": float(np.nanmean([d["post_alarm_rate"] for d in lst])),
            }
    out["example_paths"] = keep
    cfgd = {"quick": quick, "n": n, "change_at": change, "reps": reps, "window": cfg.window, "step": cfg.step, "ref_len": cfg.ref_len, "z_threshold": cfg.z_threshold,
            "scenarios": list(SCENARIOS), "vol_baseline": "log trailing 100-day realized variance on the same grid, same robust-z rule"}
    return record_run("fisher_trigger_synthetic", cfgd, out, _syn(6, "detection of known changes by the Fisher-information trigger"))


# =============================================================================================== REAL DATA
PRIMARY = {"score": "T1", "loss": "qlike", "frac": 0.2}


def real_trigger(quick: bool) -> dict:
    t0 = time.time()
    f = french.daily_factors()
    r_all = f["Mkt-RF"]
    assert r_all.notna().all()
    if quick:
        r_all = r_all.iloc[-3500:]
    r = r_all.to_numpy(float)
    dates = r_all.index
    n = len(r)
    cfg = fi.TriggerConfig()
    _t(f"market excess return {dates[0].date()}..{dates[-1].date()}  n={n}", t0)
    info = fi.rolling_garch_information(r, cfg, progress=lambda k, m: _t(f"trigger fits {k}/{m}", t0))
    ends = info["end_idx"]
    z = {k: fi.robust_z(info[k], cfg) for k in ("T1", "T2", "T3")}
    volstat = np.array([math.log(max(float(np.mean(r[t - 99 : t + 1] ** 2)), 1e-12)) for t in ends])
    z["volz"] = fi.robust_z(volstat, cfg)
    _t("trigger done; expanding GARCH forecasts", t0)
    ex = fi.expanding_garch_variance(r, ends, min_obs=750)
    h = ex["h"]
    _t("forecasts done", t0)
    # day-level panel at origin t (information at the close of t); the target is day t+1
    k_of = np.searchsorted(ends, np.arange(n), side="right") - 1
    sc = {}
    for k, zz in z.items():
        v = np.full(n, np.nan)
        ok = k_of >= 0
        v[ok] = zz[k_of[ok]]
        sc[k] = v
    vol21 = fi.trailing_vol(r, 21)
    loss_q = np.full(n, np.nan)
    loss_q[:-1] = fi.qlike_loss(r[1:], h[1:])
    garchvol = np.full(n, np.nan)
    garchvol[:-1] = np.sqrt(h[1:])
    fo = fi.forward_outcomes(r, 21)
    scores = {"T1": sc["T1"], "T2": sc["T2"], "T3": sc["T3"], "volz": sc["volz"], "vol21": vol21, "garchvol": garchvol}
    losses = {"qlike": loss_q, "fwd_vol": fo["fwd_vol"], "fwd_dd": fo["fwd_dd"]}
    ok = np.ones(n, bool)
    for v in list(scores.values()) + list(losses.values()):
        ok &= np.isfinite(v)
    idx = np.where(ok)[0]
    _t(f"evaluation origins: {len(idx)} days ({dates[idx[0]].date()}..{dates[idx[-1]].date()})", t0)
    S = {k: v[idx] for k, v in scores.items()}
    Ls = {k: v[idx] for k, v in losses.items()}
    fracs = np.round(np.arange(0.0, 0.5001, 0.05), 2)
    B = 40 if quick else 300
    rng = np.random.default_rng(7)
    block = 60
    rc = {lk: fi.risk_coverage_study(S, lv, "vol21", fracs, B, block, rng) for lk, lv in Ls.items()}
    _t("risk-coverage done", t0)
    corr = {}
    for lk, lv in Ls.items():
        corr[lk] = {sk: fi.correlation_study(S[sk], lv, S["vol21"], min(B, 100), block, rng) for sk in ("T1", "T2", "T3", "volz", "garchvol")}
    # subperiods (primary cell only: T1, qlike)
    sub = {}
    cut = np.searchsorted(dates[idx].to_numpy(), np.datetime64("1990-01-01"))
    for name, sl in (("pre1990", slice(0, cut)), ("post1990", slice(cut, None))):
        if len(S["T1"][sl]) > 1000:
            sub[name] = fi.risk_coverage_study({k: v[sl] for k, v in S.items() if k in ("T1", "vol21", "garchvol")}, Ls["qlike"][sl], "vol21", fracs, B, block, rng)
    # drawdown episodes derived from the data and whether the trigger fired before their onset
    eps = fi.drawdown_episodes(r, dates, min_depth=0.2, onset_depth=0.1)
    alarm = {k: (sc[k] > cfg.z_threshold) for k in ("T1", "T2", "T3", "volz")}
    look = 63
    ev = []
    for e in eps:
        o = e["onset_idx"]
        if o - look < idx[0]:
            continue
        ev.append({**e, **{f"fired_{k}": bool(np.any(a[o - look : o + 1])) for k, a in alarm.items()}})
    base = {}
    for k, a in alarm.items():
        av = a[idx]
        wins = np.lib.stride_tricks.sliding_window_view(av, look + 1).any(1)
        base[k] = {"alarm_day_fraction": float(av.mean()), "any_alarm_in_63d_window_fraction": float(wins.mean())}
    # descriptive: relation to VIX (1990+), NaN rows dropped for this statistic only
    vix = fred.series("VIXCLS").reindex(dates)
    m = np.isfinite(vix.to_numpy()) & ok
    from scipy.stats import spearmanr

    vixc = {"n": int(m.sum()), "spearman_T1_vs_logVIX": float(spearmanr(scores["T1"][m], np.log(vix.to_numpy()[m]))[0]), "spearman_vol21_vs_logVIX": float(spearmanr(vol21[m], np.log(vix.to_numpy()[m]))[0])}
    wealth = np.cumprod(1.0 + r / 100.0)
    ddser = wealth / np.maximum.accumulate(wealth) - 1.0
    series = {
        "dates": [str(d.date()) for d in dates[ends]],
        "end_idx": ends,
        "T1": info["T1"], "T2": info["T2"], "T3": info["T3"],
        "z_T1": z["T1"], "z_T2": z["T2"], "z_T3": z["T3"], "z_volz": z["volz"],
        "vol21_at_grid": vol21[ends],
        "alpha": info["alpha"], "beta": info["beta"], "fit_ok_fraction": float(np.nanmean(info["ok"])),
        "drawdown_at_grid": ddser[ends],
    }
    cfgd = {
        "dataset": "Fama-French daily market excess return Mkt-RF (percent), US",
        "sample": f"{dates[0].date()} .. {dates[-1].date()}", "n_days": n, "eval_origin_days": int(len(idx)),
        "eval_window": f"{dates[idx[0]].date()} .. {dates[idx[-1]].date()}",
        "trigger": {"window": cfg.window, "step": cfg.step, "ref_len": cfg.ref_len, "min_ref": cfg.min_ref, "z_threshold": cfg.z_threshold},
        "primary_cell": PRIMARY, "bootstrap": {"n_boot": B, "block_days": block, "interval": "90% percentile"},
        "fracs": fracs,
        "multiple_comparisons": "3 trigger definitions (T1,T2,T3) + 1 like-for-like vol z-score detector, 3 outcomes, 2 non-random baselines; "
                                "only the primary cell (T1, qlike, abstain 20%, gain minus vol21 gain) was declared in advance; all others exploratory, uncorrected",
        "leakage": "no pretrained model; the trigger uses a trailing 500-day window, reference statistics and thresholds from the past only; "
                   "GARCH forecast parameters are fitted on y[:g+1] (expanding window) and used from day g+1; target day is t+1. "
                   "Residual risks: the Fama-French series is a revised research dataset; the 20-day refit grid holds statistics up to 19 days stale.",
        "qlike": "p/h - log(p/h) - 1, proxy p = max(r^2, 1e-4 %^2) (daily returns are published to 0.01 percent; 162 zero-return days)",
        "outcomes": "qlike = next-day loss; fwd_vol = RMS return over the next 21 days; fwd_dd = max drawdown of the cumulative sum of returns over the next 21 days (percent)",
        "baselines": {"vol21": "trailing 21-day realised vol (daily)", "garchvol": "the GARCH forecast sqrt(h_{t+1}) itself", "volz": "robust-z of log trailing-100d realised variance, same grid/rule as the trigger", "random": "random subset of equal size (50 shuffles)"},
        "drawdown_episodes_rule": "peak-to-recovery episodes of prod(1 + r/100) with trough depth >= 20%; onset = first day depth >= 10%; trigger 'fired before' = alarm (z>3) within the 63 days up to onset",
    }
    metrics = {"risk_coverage": rc, "correlations": corr, "subperiods": sub, "drawdown_events": ev, "all_drawdown_episodes": eps, "alarm_base_rates": base,
               "vix_descriptive": vixc, "series": series, "forecast_fit_converged_fraction": float(np.mean(ex["params"][:, -1])),
               "garch_forecast_mean_qlike": float(np.nanmean(loss_q))}
    return record_run("fisher_real_trigger", cfgd, metrics, provenance_for(["french_F-F_Research_Data_Factors_daily.zip", "fred_VIXCLS.csv"], "trigger evaluation on the US market excess return; research only"))


# =============================================================================================== driver
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    for name, fn in (("validation", validation), ("cramer_rao", cramer_rao), ("identification", identification), ("geometry", geometry),
                     ("natural_gradient", natural_gradient), ("trigger_synthetic", trigger_synthetic), ("real_trigger", real_trigger)):
        recs.append(fn(quick))
        _t(name, t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
