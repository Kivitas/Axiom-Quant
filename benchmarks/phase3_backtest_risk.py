"""Phase 3 / backtest + validation + tail risk. Synthetic validation records AND real-data experiments.

SYNTHETIC records (synthetic=True; simulators with known truth):
  btr_engine_validation, btr_validation_sharpe, btr_validation_cv, btr_validation_evt, btr_validation_varbt,
  btr_validation_copula
REAL-DATA records (synthetic=False; axiom.data only, pinned by SHA-256):
  btr_real_multiple_testing  - a library of ~390 rule-based strategies: raw best Sharpe vs Deflated Sharpe, PBO, honest OOS
  btr_real_classic_strategies - 12-1 time-series trend, 200d trend and volatility targeting on the US market, with costs
  btr_real_evt_market        - peaks-over-threshold analysis of US market daily losses
  btr_real_var_backtest      - rolling VaR/ES backtests: historical, normal, GARCH-normal, FHS, GARCH-EVT (incl. 2008, 2020)
  btr_real_tail_dependence   - market vs broad-dollar (and HY spread) tail dependence vs Gaussian/t/Clayton copulas

Everything is research on a finite, revised historical sample; nothing here is investment advice.
Usage: PYTHONPATH=. python benchmarks/phase3_backtest_risk.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import signal, stats

from axiom.backtest import engine as E
from axiom.backtest import validation as BV
from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred, french
from axiom.data.store import provenance_for
from axiom.risk import copulas as C
from axiom.risk import evt
from axiom.risk import var_es as V

OMP = {"OMP_NUM_THREADS": "1"}


def _syn(seed: int, note: str) -> Provenance:
    return Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=seed, note=note)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# =============================================================================================== SYNTHETIC
def engine_validation(quick: bool) -> dict:
    import pandas as pd

    rng = np.random.default_rng(1)
    T = 800
    R = pd.DataFrame(rng.normal(4e-4, 0.01, (T, 3)), index=pd.bdate_range("2010-01-01", periods=T), columns=list("ABC"))
    w = np.array([0.5, 0.3, 0.2])
    const = lambda p: pd.DataFrame(np.tile(w, (len(p), 1)), index=p.index, columns=p.columns)  # noqa: E731
    res = E.run_backtest(R, const)
    err_const = float(np.abs(res.net.to_numpy()[1:] - R.to_numpy()[1:] @ w).max())
    alt = lambda p: pd.DataFrame(np.where(np.arange(len(p)) % 2 == 0, 1.0, -0.5)[:, None] * np.ones((1, p.shape[1])) / 3, index=p.index, columns=p.columns)  # noqa: E731
    free, paid = E.run_backtest(R, alt), E.run_backtest(R, alt, costs=E.CostModel(cost_bps=10.0))
    err_cost = float(np.abs((paid.gross - paid.net).to_numpy()[1:] - 1e-3 * free.turnover.to_numpy()[:-1]).max())
    zero = lambda p: pd.DataFrame(np.zeros(p.shape), index=p.index, columns=p.columns)  # noqa: E731
    err_zero = float(np.abs(E.run_backtest(R, zero, rf=1e-4).net - 1e-4).max())
    caught = {}
    for nm, fn in {"shift(-1)": lambda p: np.sign(p.shift(-1)).fillna(0.0),
                   "centred rolling mean": lambda p: np.sign(p.rolling(5, center=True, min_periods=1).mean()),
                   "full-sample scaling": lambda p: p / p.std()}.items():
        try:
            E.run_backtest(R, fn)
            caught[nm] = False
        except E.LookAheadError:
            caught[nm] = True
    peek_sharpe = E.performance_stats(E.run_backtest(R, lambda p: np.sign(p.shift(-1)).fillna(0.0), check_causal=False).net)["sharpe"]
    # HAC SE vs sampling sd of the Sharpe estimator
    reps, Tn = (150 if quick else 600), 1000
    hac = {}
    for phi in (0.0, 0.25):
        srs, ses = [], []
        for _ in range(reps):
            e = rng.standard_normal(Tn + 100)
            x = signal.lfilter([1.0], [1.0, -phi], e)[100:] + 0.04
            sr, se = E.sharpe_hac_se(x)
            srs.append(sr); ses.append(se)
        hac[str(phi)] = {"mean_hac_se": float(np.mean(ses)), "mc_sd_sr": float(np.std(srs, ddof=1)),
                         "naive_se_iid": float(np.sqrt((1 + np.mean(srs) ** 2 / 2) / Tn))}
    m = {"max_err_constant_weights": err_const, "max_err_cost_identity": err_cost, "max_err_zero_signal_rf": err_zero,
         "lookahead_caught": caught, "sharpe_of_uncaught_peeker_annualised": float(peek_sharpe), "hac_vs_sampling_sd": hac,
         "hac_reps": reps, "hac_T": Tn}
    return record_run("btr_engine_validation", {"quick": quick, "T": T}, m, _syn(1, "engine analytic checks"))


def validation_sharpe(quick: bool) -> dict:
    rng = np.random.default_rng(2)
    T = 500
    Ns = [2, 5, 10, 30, 100, 300, 1000]
    reps = 60 if quick else 300
    em = []
    for N in Ns:
        mx = np.array([(lambda X: (X.mean(0) / X.std(0, ddof=1)).max())(rng.standard_normal((T, N))) for _ in range(reps)])
        em.append({"N": N, "mc_mean": float(mx.mean()), "mc_se": float(mx.std(ddof=1) / np.sqrt(reps)),
                   "formula": BV.expected_max_sharpe(N, 1.0 / T), "exact_normal": BV.exact_expected_max_normal(N) / np.sqrt(T)})
    # PSR / DSR calibration
    R = 1000 if quick else 4000
    cal = {}
    bigt = rng.standard_t(5, 2_000_000) / np.sqrt(5 / 3)
    bigt = np.where(bigt < 0, bigt * 1.3, bigt * 0.8)
    mu_skew = bigt.mean()
    gens = {"normal": lambda T_: rng.standard_normal(T_),
            "student_t5": lambda T_: rng.standard_t(5, T_) / np.sqrt(5 / 3),
            "skewed_t5": lambda T_: (lambda z: np.where(z < 0, z * 1.3, z * 0.8) - mu_skew)(rng.standard_t(5, T_) / np.sqrt(5 / 3))}
    for dist, g in gens.items():
        for Tn in (250, 1000):
            rej_est = rej_norm = 0
            for _ in range(R):
                mm = BV.sharpe_moments(g(Tn))
                rej_est += BV.psr(mm["sr"], Tn, mm["skew"], mm["kurt"], 0.0) > 0.95
                rej_norm += BV.psr(mm["sr"], Tn, 0.0, 3.0, 0.0) > 0.95
            cal[f"{dist}_T{Tn}"] = {"rej_psr_estimated_moments": rej_est / R, "rej_psr_assuming_normal": rej_norm / R, "R": R}
    # DSR: select best of N null strategies
    dsr = {}
    for N in (10, 100):
        Rr = 300 if quick else 800
        raw = dd = 0
        for _ in range(Rr):
            X = rng.standard_normal((T, N))
            srs = X.mean(0) / X.std(0, ddof=1)
            b = srs.argmax()
            mm = BV.sharpe_moments(X[:, b])
            raw += BV.psr(mm["sr"], T, mm["skew"], mm["kurt"], 0.0) > 0.95
            dd += BV.deflated_sharpe(mm["sr"], T, N, srs.var(ddof=1), mm["skew"], mm["kurt"])["dsr"] > 0.95
        dsr[str(N)] = {"rej_best_raw_psr": raw / Rr, "rej_best_dsr": dd / Rr, "R": Rr}
    # PBO
    Tn, N, S = 1600, 60, 12
    nr = 30 if quick else 100
    noise = [BV.pbo_cscv(rng.standard_normal((Tn, N)), S)["pbo"] for _ in range(nr)]
    edges = {}
    for edge in (0.05, 0.10, 0.15):
        vals = []
        for _ in range(nr):
            M = rng.standard_normal((Tn, N)); M[:, 0] += edge
            vals.append(BV.pbo_cscv(M, S)["pbo"])
        edges[str(edge)] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))}
    one = BV.pbo_cscv(rng.standard_normal((Tn, N)), S)
    M = rng.standard_normal((Tn, N)); M[:, 0] += 0.15
    one_edge = BV.pbo_cscv(M, S)
    # MinTRL
    mtl = [{"sr_annual": s, "min_trl_years_normal": BV.min_track_record_length(s / np.sqrt(252)) / 252,
            "min_trl_years_skew-0.8_kurt9": BV.min_track_record_length(s / np.sqrt(252), 0.0, -0.8, 9.0) / 252} for s in (0.25, 0.5, 1.0, 2.0)]
    # bootstrap CI coverage
    Rc, Tb = (80 if quick else 250), 500
    cov = {}
    for phi in (0.0, 0.2):
        c = 0
        true = 0.05 / (1 / np.sqrt(1 - phi**2))
        for r in range(Rc):
            x = signal.lfilter([1.0], [1.0, -phi], rng.standard_normal(Tb + 100))[100:] + 0.05
            ci = BV.bootstrap_sharpe_ci(x, B=400, seed=r)
            c += ci["lo"] <= true <= ci["hi"]
        cov[str(phi)] = c / Rc
    m = {"expected_max": em, "T_expected_max": T, "psr_calibration": cal, "dsr_selection": dsr,
         "pbo_noise": {"values": noise, "mean": float(np.mean(noise)), "sd": float(np.std(noise, ddof=1)), "T": Tn, "N": N, "S": S},
         "pbo_edge": edges, "pbo_logits_noise": one["logits"], "pbo_logits_edge": one_edge["logits"],
         "pbo_single_noise": one["pbo"], "pbo_single_edge": one_edge["pbo"], "min_trl": mtl,
         "bootstrap_coverage_95": cov, "bootstrap_reps": Rc}
    return record_run("btr_validation_sharpe", {"quick": quick}, m, _syn(2, "Sharpe-ratio validation formulas vs Monte Carlo"))


def validation_cv(quick: bool) -> dict:
    from sklearn.neighbors import KNeighborsRegressor

    n, H, K = 3000, 20, 100
    res = []
    for seed in range(4 if quick else 10):
        rng = np.random.default_rng(100 + seed)
        W = np.cumsum(rng.standard_normal(n + H))
        y = W[H: H + n] - W[:n]
        x = np.arange(n, dtype=float)
        t1 = np.minimum(np.arange(n) + H, n - 1)
        row = {}
        for name, tt, emb in [("naive", np.arange(n), 0), ("purged", t1, 0), ("purged_embargo", t1, H)]:
            sse = sst = 0.0
            for tr, te in BV.purged_kfold_splits(n, tt, K, embargo=emb):
                p = KNeighborsRegressor(1).fit(x[tr, None], y[tr]).predict(x[te, None])
                sse += np.sum((y[te] - p) ** 2); sst += np.sum((y[te] - y[tr].mean()) ** 2)
            row[name] = 1 - sse / sst
        res.append(row)
    N, k = 6, 2
    splits = list(BV.cpcv_splits(600, np.minimum(np.arange(600) + 10, 599), N, k, embargo=5))
    paths = BV.cpcv_paths(N, k)
    m = {"r2_oos": {nm: [r[nm] for r in res] for nm in res[0]}, "H": H, "n": n, "folds": K,
         "cpcv": {"N": N, "k": k, "n_splits": len(splits), "n_paths": len(paths)}}
    return record_run("btr_validation_cv", {"quick": quick}, m, _syn(100, "kNN on a time-index feature with a pure-noise overlapping label"))


def validation_evt(quick: bool) -> dict:
    rng = np.random.default_rng(3)
    R = 100 if quick else 400
    xi0, b0, n = 0.25, 1.5, 800
    est, cover = [], 0
    for _ in range(R):
        g = evt.fit_gpd(stats.genpareto.rvs(c=xi0, scale=b0, size=n, random_state=rng))
        est.append((g["xi"], g["beta"])); cover += abs(g["xi"] - xi0) < 1.96 * g["se_xi"]
    est = np.array(est)
    gpd = {"truth": {"xi": xi0, "beta": b0}, "n": n, "R": R, "xi_mean": est[:, 0].mean(), "xi_sd": est[:, 0].std(ddof=1),
           "xi_sd_theory": (1 + xi0) / np.sqrt(n), "beta_mean": est[:, 1].mean(), "beta_sd": est[:, 1].std(ddof=1),
           "xi_wald_coverage": cover / R}
    nu, nn, p = 4, 5000, 0.005
    q = stats.t.ppf(1 - p, nu)
    es_true = stats.t.pdf(q, nu) / p * (nu + q**2) / (nu - 1)
    Rt = 60 if quick else 200
    rows = {"var": [], "es": [], "xi": [], "cover": 0, "hist_var": [], "hist_es": [], "norm_var": [], "norm_es": []}
    for _ in range(Rt):
        x = rng.standard_t(nu, nn)
        f = evt.fit_pot(x, quantile=0.95)
        rows["var"].append(f.var(p)); rows["es"].append(f.es(p)); rows["xi"].append(f.xi)
        lo, hi = f.var_ci(p); rows["cover"] += lo <= q <= hi
        hv, he = V.hist_var_es(x, p); rows["hist_var"].append(hv); rows["hist_es"].append(he)
        nv, ne = V.normal_var_es(x.mean(), x.std(ddof=1), p); rows["norm_var"].append(nv); rows["norm_es"].append(ne)
    tdist = {"nu": nu, "n": nn, "p": p, "R": Rt, "true_var": q, "true_es": es_true, "true_xi": 1 / nu,
             "xi_mean": float(np.mean(rows["xi"])), "pot_var_mean": float(np.mean(rows["var"])), "pot_var_rmse": float(np.sqrt(np.mean((np.array(rows["var"]) - q) ** 2))),
             "pot_es_mean": float(np.mean(rows["es"])), "pot_es_rmse": float(np.sqrt(np.mean((np.array(rows["es"]) - es_true) ** 2))),
             "hist_var_rmse": float(np.sqrt(np.mean((np.array(rows["hist_var"]) - q) ** 2))),
             "hist_es_rmse": float(np.sqrt(np.mean((np.array(rows["hist_es"]) - es_true) ** 2))),
             "normal_var_mean": float(np.mean(rows["norm_var"])), "normal_es_mean": float(np.mean(rows["norm_es"])),
             "var_ci_coverage_95": rows["cover"] / Rt}
    # Hill
    a, nh, k = 3.0, 20000, 500
    hh = np.array([evt.hill_estimator(rng.pareto(a, nh) + 1.0, k) for _ in range(Rt)])
    hill = {"alpha": a, "xi_true": 1 / a, "k": k, "n": nh, "xi_mean": hh[:, 0].mean(), "xi_sd": hh[:, 0].std(ddof=1), "se_reported": hh[:, 1].mean()}
    # one example dataset for the diagnostic plots (t(4) losses, truth known)
    x = rng.standard_t(nu, 10000)
    me = evt.mean_excess(x)
    ts = evt.threshold_stability(x)
    f = evt.fit_pot(x, quantile=0.95)
    qx, qy = evt.gpd_qq(x[x > f.u] - f.u, f.xi, f.beta)
    ex = {"mean_excess": me, "stability": ts, "qq_model": qx, "qq_emp": qy, "fit": f.to_dict(), "xi_true": 1 / nu}
    m = {"gpd_recovery": gpd, "student_t_pot": tdist, "hill": hill, "example_t4": ex}
    return record_run("btr_validation_evt", {"quick": quick}, m, _syn(3, "GPD / t(4) / Pareto simulations with known tail"))


def _garch_sim_backtest(seed: int, n: int, window: int, step: int, p: float, z2_sims: int):
    rng = np.random.default_rng(seed)
    r = V.simulate_garch(n, 3e-4, 2e-6, 0.08, 0.90, rng, innov="t", df=5.0)
    cache: dict = {}
    out = {}
    for meth in ("hist", "normal", "garch_n", "fhs", "garch_evt"):
        fc = V.rolling_forecasts(r, p, meth, window=window, step=step, cache=cache)
        out[meth] = V.backtest_summary(fc, r, z2_sims=z2_sims, seed=seed)
    return out


def validation_varbt(quick: bool) -> dict:
    rng = np.random.default_rng(4)
    # sizes / power of the hit-sequence tests
    R, n, p = (1000 if quick else 4000), 1000, 0.05
    size = np.zeros(3)
    for _ in range(R):
        h = rng.random(n) < p
        size += [V.kupiec_pof(h, p)["pvalue"] < 0.05, V.christoffersen_ind(h)["pvalue"] < 0.05, V.christoffersen_cc(h, p)["pvalue"] < 0.05]
    size /= R
    Rp = 200 if quick else 600
    pw_rate = np.mean([V.kupiec_pof(rng.random(n) < 0.08, p)["pvalue"] < 0.05 for _ in range(Rp)])
    pi_, pk_, pc_ = [], [], []
    for _ in range(Rp):
        e = rng.random(n)
        h = np.zeros(n, dtype=bool)
        for t in range(1, n):
            h[t] = e[t] < (0.3 if h[t - 1] else 0.05 * 0.7 / 0.95)
        pi_.append(V.christoffersen_ind(h)["pvalue"] < 0.05); pk_.append(V.kupiec_pof(h, p)["pvalue"] < 0.05)
        pc_.append(V.christoffersen_cc(h, p)["pvalue"] < 0.05)
    # Z2 size / power
    nu, p2, T2 = 4, 0.05, 400
    qq = stats.t.ppf(1 - p2, nu)
    es = stats.t.pdf(qq, nu) / p2 * (nu + qq**2) / (nu - 1)
    sc = np.sqrt((nu - 2) / nu)
    fc = V.Forecasts("t", p2, np.arange(T2), np.full(T2, sc * qq), np.full(T2, sc * es), lambda k, u: sc * stats.t.ppf(u, nu))
    Rz = 40 if quick else 150
    z2_size = np.mean([V.z2_pvalue_mc(fc, 400, seed=r, losses=sc * rng.standard_t(nu, T2))["pvalue"] < 0.05 for r in range(Rz)])
    p3, T3 = 0.01, 1000
    vn, en = V.normal_var_es(0, 1, p3)
    fn = V.Forecasts("normal", p3, np.arange(T3), np.full(T3, vn), np.full(T3, en), lambda k, u: stats.norm.ppf(u))
    z2_pow = np.mean([V.z2_pvalue_mc(fn, 400, seed=r, losses=np.sqrt(1 / 3) * rng.standard_t(3, T3))["pvalue"] < 0.05 for r in range(Rz)])
    # full pipeline on simulated GARCH-t(5) returns: all five estimators, p=1%
    reps = 3 if quick else 10
    runs = [_garch_sim_backtest(1000 + s, 3000, 1000, 63, 0.01, 200 if quick else 400) for s in range(reps)]
    meths = list(runs[0])
    pipe = {}
    for mth in meths:
        v = np.array([r[mth]["violations"] for r in runs]); nn = np.array([r[mth]["n"] for r in runs])
        pipe[mth] = {"mean_violation_rate": float((v / nn).mean()), "target": 0.01,
                     "kupiec_reject_rate_5pct": float(np.mean([r[mth]["kupiec_p"] < 0.05 for r in runs])),
                     "cc_reject_rate_5pct": float(np.mean([r[mth]["christoffersen_cc_p"] < 0.05 for r in runs])),
                     "z2_reject_rate_5pct": float(np.mean([r[mth]["z2_pvalue"] < 0.05 for r in runs])),
                     "mean_z2": float(np.mean([r[mth]["z2"] for r in runs]))}
    m = {"hit_tests": {"n": n, "p": p, "R": R, "size_kupiec_ind_cc": size, "power_kupiec_true_rate_0.08": float(pw_rate),
                       "markov_clustering": {"ind_reject": float(np.mean(pi_)), "kupiec_reject": float(np.mean(pk_)), "cc_reject": float(np.mean(pc_))}},
         "z2": {"size_t4_p5pct": float(z2_size), "power_normal_vs_t3_p1pct": float(z2_pow), "R": Rz},
         "garch_t5_pipeline": pipe, "pipeline_reps": reps, "pipeline_forecasts_per_rep": runs[0]["hist"]["n"]}
    return record_run("btr_validation_varbt", {"quick": quick}, m, _syn(4, "VaR backtest tests: size/power on simulated hits and GARCH-t data"))


def validation_copula(quick: bool) -> dict:
    rng = np.random.default_rng(5)
    n = 2000
    Rr = 8 if quick else 30
    rec = {}
    for fam, p in [("gaussian", {"rho": 0.6}), ("t", {"rho": 0.5, "nu": 5.0}), ("clayton", {"theta": 1.5})]:
        ests = [C.FITTERS[fam](C.simulate(fam, n, rng, **p)).params for _ in range(Rr)]
        rec[fam] = {"truth": p, **{k: {"mean": float(np.mean([e[k] for e in ests])), "sd": float(np.std([e[k] for e in ests], ddof=1))} for k in p}}
    # tail dependence: model vs simulated finite-q
    td = []
    for fam, p in [("t", {"rho": 0.5, "nu": 4.0}), ("clayton", {"theta": 2.0}), ("gaussian", {"rho": 0.5})]:
        u = C.simulate(fam, 300000, rng, **p)
        td.append({"family": fam, "params": p, "lambda_L_theory": C.tail_dependence(fam, **p)[0],
                   "empirical_q": {"q": [0.005, 0.01, 0.05], "lower": C.empirical_tail_dependence(u, [0.005, 0.01, 0.05])["lower"]}})
    # LR test Gaussian vs t and AIC selection
    Rl = 20 if quick else 50
    size = np.mean([C.lr_test_gaussian_vs_t(C.simulate("gaussian", 800, rng, rho=0.5))["pvalue"] < 0.05 for _ in range(Rl)])
    power = np.mean([C.lr_test_gaussian_vs_t(C.simulate("t", 800, rng, rho=0.5, nu=4.0))["pvalue"] < 0.05 for _ in range(Rl)])
    conf = {}
    Ra = 6 if quick else 15
    for fam, p in [("gaussian", {"rho": 0.5}), ("t", {"rho": 0.5, "nu": 4.0}), ("clayton", {"theta": 1.5})]:
        picks = [C.compare_fits(C.simulate(fam, 1500, rng, **p))["best_aic"] for _ in range(Ra)]
        conf[fam] = {k: picks.count(k) / Ra for k in ("gaussian", "t", "clayton")}
    m = {"recovery": rec, "n": n, "reps": Rr, "tail_dependence_check": td,
         "lr_gaussian_vs_t": {"n": 800, "reps": Rl, "size_5pct": float(size), "power_t4": float(power)}, "aic_selection": conf, "aic_reps": Ra}
    return record_run("btr_validation_copula", {"quick": quick}, m, _syn(5, "copula recovery and tests on simulated data"))


# =============================================================================================== REAL DATA
def _load_market():
    f = french.daily_factors()
    return f


def _clean_panel(series: dict[str, pd.Series], start: str) -> pd.DataFrame:
    """Intersection of dates where every series is observed (NaN rows dropped, never filled)."""
    df = pd.concat(series, axis=1).loc[start:].dropna()
    return df


def _sig_trend(L, ls):
    def fn(p):
        r = p.iloc[:, 0]
        P = (1 + r).cumprod()
        sma = P.rolling(L).mean()
        w = np.where(P > sma, 1.0, -1.0 if ls else 0.0)
        w = np.where(sma.isna(), 0.0, w)
        return pd.DataFrame(w, index=p.index, columns=p.columns)
    return fn


def _sig_mom(n, skip, ls):
    def fn(p):
        r = np.log1p(p.iloc[:, 0])
        past = r.rolling(n - skip).sum().shift(skip)
        w = np.where(past > 0, 1.0, -1.0 if ls else 0.0)
        w = np.where(past.isna(), 0.0, w)
        return pd.DataFrame(w, index=p.index, columns=p.columns)
    return fn


def _sig_mr(n, prop):
    def fn(p):
        r = p.iloc[:, 0]
        z = r.rolling(n).sum() / (r.rolling(63).std() * np.sqrt(n))
        w = -np.clip(z / 2.0, -1, 1) if prop else -np.sign(z)
        return pd.DataFrame(np.nan_to_num(w.to_numpy()), index=p.index, columns=p.columns)
    return fn


def _sig_vt(L, target):
    def fn(p):
        s = p.iloc[:, 0].rolling(L).std() * np.sqrt(252)
        w = np.clip(target / s, 0, 2.0)
        return pd.DataFrame(np.nan_to_num(w.to_numpy()), index=p.index, columns=p.columns)
    return fn


def build_library(assets):
    lib = []
    for a in assets:
        for L in (10, 20, 50, 100, 150, 200, 250):
            for ls in (False, True):
                lib.append((f"{a}/trend{L}/{'LS' if ls else 'LF'}", "trend", a, _sig_trend(L, ls)))
        for n in (5, 10, 21, 42, 63, 126, 252):
            for ls in (False, True):
                lib.append((f"{a}/mom{n}/{'LS' if ls else 'LF'}", "momentum", a, _sig_mom(n, 0, ls)))
        for n in (126, 252):
            for ls in (False, True):
                lib.append((f"{a}/mom{n}-21/{'LS' if ls else 'LF'}", "momentum_skip", a, _sig_mom(n, 21, ls)))
        for n in (1, 2, 3, 5, 10, 21):
            for prop in (True, False):
                lib.append((f"{a}/meanrev{n}/{'prop' if prop else 'sign'}", "meanrev", a, _sig_mr(n, prop)))
        for L in (10, 21, 63, 126):
            for tg in (0.05, 0.10, 0.15):
                lib.append((f"{a}/voltarget{L}/{int(tg * 100)}", "voltarget", a, _sig_vt(L, tg)))
    return lib


def real_multiple_testing(quick: bool) -> dict:
    ids = ["french_F-F_Research_Data_Factors_daily.zip", "fred_DEXUSEU.csv", "fred_DEXJPUS.csv", "fred_DEXUSUK.csv", "fred_DTWEXBGS.csv"]
    f = french.daily_factors()
    fx_eur, fx_jpy, fx_gbp, dxy = (fred.series(s) for s in ("DEXUSEU", "DEXJPUS", "DEXUSUK", "DTWEXBGS"))
    lev = {"MKT": f["Mkt-RF"] / 100, "SMB": f["SMB"] / 100, "HML": f["HML"] / 100}  # percent -> decimal; excess/zero-cost portfolios
    lv = pd.concat({"MKT_lv": (1 + lev["MKT"]).cumprod(), "EUR_lv": fx_eur, "JPY_lv": 1.0 / fx_jpy, "GBP_lv": fx_gbp, "USD_lv": dxy}, axis=1, sort=True)
    both = pd.concat([lv, pd.concat({"SMB": lev["SMB"], "HML": lev["HML"]}, axis=1)], axis=1, sort=True).loc["2006-01-02":]
    both = both.dropna()
    # returns between consecutive common observation dates (spot FX excludes carry; Mkt-RF/SMB/HML are given as returns)
    lvl = both[["MKT_lv", "EUR_lv", "JPY_lv", "GBP_lv", "USD_lv"]]
    R = lvl.pct_change().iloc[1:]
    R.columns = ["MKT", "EUR", "JPY", "GBP", "USD"]
    R["SMB"] = both["SMB"].iloc[1:]
    R["HML"] = both["HML"].iloc[1:]
    assets = list(R.columns)
    lib = build_library(assets)
    cost = E.CostModel(cost_bps=2.0)
    if quick:
        lib = lib[::6]
    names, fams, cols, tos = [], [], [], []
    for nm, fam, a, fn in lib:
        res = E.run_backtest(R[[a]], fn, costs=cost, check_causal=True, n_causal_checks=3)
        names.append(nm); fams.append(fam); cols.append(res.net.to_numpy()); tos.append(float(res.turnover.mean() * 252))
    X = np.column_stack(cols)
    idx = R.index
    N = X.shape[1]
    split_dates = ["2012-01-01", "2015-01-01", "2018-01-01", "2021-01-01"]
    main_split = "2021-01-01"

    def analyse(split):
        is_m = idx < split
        Xi, Xo = X[is_m], X[~is_m]
        Ti, To = len(Xi), len(Xo)
        sr_i = Xi.mean(0) / Xi.std(0, ddof=1)
        sr_o = Xo.mean(0) / Xo.std(0, ddof=1)
        best = int(sr_i.argmax())
        mm = BV.sharpe_moments(Xi[:, best])
        v = sr_i.var(ddof=1)
        dsr = BV.deflated_sharpe(mm["sr"], Ti, N, v, mm["skew"], mm["kurt"])
        corr = np.corrcoef(Xi.T)
        lam = np.clip(np.linalg.eigvalsh(corr), 0, None)
        n_eff = float(lam.sum() ** 2 / (lam**2).sum())
        dsr_eff = BV.deflated_sharpe(mm["sr"], Ti, max(2, int(round(n_eff))), v, mm["skew"], mm["kurt"])
        sehac = np.array([E.sharpe_hac_se(Xi[:, j])[1] for j in range(N)])
        pv = 1 - stats.norm.cdf(sr_i / sehac)
        order = np.argsort(pv)
        bh = pv[order] <= (np.arange(1, N + 1) / N) * 0.05
        n_bh = int(np.max(np.flatnonzero(bh)) + 1) if bh.any() else 0
        top = np.argsort(-sr_i)[:10]
        dec = np.argsort(-sr_i)[: max(1, N // 10)]
        psr_each = np.array([BV.psr(sr_i[j], Ti, *(lambda q: (q["skew"], q["kurt"]))(BV.sharpe_moments(Xi[:, j])), BV.expected_max_sharpe(N, v)) for j in range(N)])
        pbo = BV.pbo_cscv(Xi, S=16, max_combos=3000)
        ann = np.sqrt(252)
        return {"split": split, "T_is": Ti, "T_oos": To, "is_start": str(idx[0].date()), "oos_end": str(idx[-1].date()),
                "best": {"name": names[best], "is_sharpe": sr_i[best] * ann, "oos_sharpe": sr_o[best] * ann,
                         "is_sharpe_hac_se": sehac[best] * ann, "psr_vs_0": BV.psr(mm["sr"], Ti, mm["skew"], mm["kurt"], 0.0),
                         "expected_max_sharpe_null_annual": dsr["sr0"] * ann, "dsr": dsr["dsr"],
                         "n_eff": n_eff, "dsr_with_n_eff": dsr_eff["dsr"], "sr0_n_eff_annual": dsr_eff["sr0"] * ann,
                         "min_trl_years_vs_0": BV.min_track_record_length(mm["sr"], 0.0, mm["skew"], mm["kurt"]) / 252},
                "n_strategies": N, "var_trials_sr_annual": v * 252, "mean_is_sharpe": sr_i.mean() * ann, "mean_oos_sharpe": sr_o.mean() * ann,
                "frac_positive_is": float((sr_i > 0).mean()), "frac_positive_oos": float((sr_o > 0).mean()),
                "frac_psr_deflated_gt_95": float((psr_each > 0.95).mean()), "n_bh_fdr5_significant_is": n_bh,
                "n_raw_p_lt_5pct": int((pv < 0.05).sum()), "expected_false_positives_if_all_null": 0.05 * N,
                "top10": [{"name": names[j], "is_sharpe": sr_i[j] * ann, "oos_sharpe": sr_o[j] * ann} for j in top],
                "top_decile_mean_is": sr_i[dec].mean() * ann, "top_decile_mean_oos": sr_o[dec].mean() * ann,
                "spearman_is_oos": float(stats.spearmanr(sr_i, sr_o)[0]),
                "pbo": pbo["pbo"], "pbo_n_combos": pbo["n_combos"], "pbo_logits": pbo["logits"],
                "sr_is_annual": sr_i * ann, "sr_oos_annual": sr_o * ann, "psr_deflated_each": psr_each}

    main = analyse(main_split)
    sens = []
    for sd in split_dates[:-1]:
        a = analyse(sd)
        sens.append({k: a[k] for k in ("split", "T_is", "T_oos", "best", "pbo", "spearman_is_oos", "top_decile_mean_is", "top_decile_mean_oos",
                                       "mean_oos_sharpe", "n_bh_fdr5_significant_is")})
    fam_stats = {fm: {"n": int(sum(1 for x in fams if x == fm)),
                      "mean_is": float(np.mean([main["sr_is_annual"][j] for j, x in enumerate(fams) if x == fm])),
                      "mean_oos": float(np.mean([main["sr_oos_annual"][j] for j, x in enumerate(fams) if x == fm]))} for fm in sorted(set(fams))}
    cfg = {"quick": quick, "assets": assets, "n_strategies_tried": N, "families": sorted(set(fams)), "cost_bps": 2.0,
           "data_window": [str(idx[0].date()), str(idx[-1].date())], "n_days": len(idx), "main_split": main_split,
           "return_basis": "Mkt-RF, SMB, HML (Fama-French daily, percent->decimal, excess/zero-cost) and spot FX / broad dollar index returns "
                           "(FRED, no carry, rf=0); returns are between consecutive dates observed in ALL series (multi-day across holiday mismatches)",
           "leakage_note": "no model pretraining; signals are causal (enforced by the engine). BUT the library, parameter grids and split date were chosen by the "
                           "author after looking at long-run results elsewhere; the 'OOS' period 2021+ is a single sample path.",
           "research_only": True, "datasets": ids}
    m = {"main": main, "other_splits": sens, "family_stats": fam_stats, "strategy_names": names, "strategy_family": fams,
         "mean_annual_turnover": float(np.mean(tos))}
    return record_run("btr_real_multiple_testing", cfg, m, provenance_for(ids, "multiple-testing demo on a rule-based library; research only"))


def _stats_window(res: E.BacktestResult, a: str, b: str, boot: bool = True) -> dict:
    sl = slice(a, b)
    net, rf = res.net.loc[sl], res.rf.loc[sl]
    s = E.performance_stats(net.to_numpy(), rf.to_numpy())
    ex = (net - rf).to_numpy()
    ci = BV.bootstrap_sharpe_ci(ex, B=400, seed=1) if boot else {"lo": np.nan, "hi": np.nan}
    mm = BV.sharpe_moments(ex)
    s.update({"sharpe_boot_lo": ci["lo"] * np.sqrt(252), "sharpe_boot_hi": ci["hi"] * np.sqrt(252),
              "psr_vs_0": BV.psr(mm["sr"], len(ex), mm["skew"], mm["kurt"], 0.0),
              "ann_turnover": float(res.turnover.loc[sl].mean() * 252), "mean_gross_exposure": float(res.held.loc[sl].abs().sum(axis=1).mean()),
              "start": str(net.index[0].date()), "end": str(net.index[-1].date())})
    return s


def real_classic(quick: bool) -> dict:
    ids = ["french_F-F_Research_Data_Factors_daily.zip"]
    f = french.daily_factors()
    rf = f["RF"] / 100
    mkt = f["Mkt-RF"] / 100 + rf  # total market return (CRSP value-weighted, as published by French)
    if quick:
        mkt, rf = mkt.loc["1990":], rf.loc["1990":]
    panel = mkt.to_frame("MKT")

    def pick(every):
        return lambda w, k=every: w.where((np.arange(len(w)) % k == 0)[:, None]).ffill().fillna(0.0)

    def mom12_1(p):
        r = np.log1p(p.iloc[:, 0])
        sig = (r.rolling(231).sum().shift(21) > 0).astype(float)
        return pick(21)(sig.to_frame("MKT"))

    def sma200(p):
        P = (1 + p.iloc[:, 0]).cumprod()
        return (P > P.rolling(200).mean()).astype(float).to_frame("MKT")

    def voltgt(p):
        s = p.iloc[:, 0].rolling(21).std() * np.sqrt(252)
        w = (0.10 / s).clip(0, 1.5).to_frame("MKT")
        return pick(5)(w.fillna(0.0))

    bh = lambda p: pd.DataFrame(np.ones((len(p), 1)), index=p.index, columns=p.columns)  # noqa: E731
    strategies = {"buy_and_hold": bh, "trend_12_1_monthly": mom12_1, "sma200_daily": sma200, "voltarget_10pct_weekly": voltgt}
    windows = {"full": (str(mkt.index[0].date()), "2026-12-31"), "1927-1989": ("1927-01-01", "1989-12-31"),
               "1990-2026": ("1990-01-01", "2026-12-31"), "2000-2026": ("2000-01-01", "2026-12-31")}
    windows = {k: w for k, w in windows.items() if len(mkt.loc[w[0]:w[1]]) > 500}
    costs = {"gross_0bps": E.CostModel(0.0), "net_10bps": E.CostModel(cost_bps=10.0, borrow_spread=0.005)}
    out, curves = {}, {}
    results = {}
    for sn, fn in strategies.items():
        for cn, cm in costs.items():
            res = E.run_backtest(panel, fn, rf=rf.to_numpy(), costs=cm, constraints=E.Constraints(allow_short=False, max_leverage=1.5), n_causal_checks=2)
            results[(sn, cn)] = res
            out[f"{sn}|{cn}"] = {wn: _stats_window(res, *w, boot=cn.startswith("net")) for wn, w in windows.items()}
    # difference in Sharpe vs buy and hold (paired stationary bootstrap) on the net 10 bps results
    diffs = {}
    for sn in ("trend_12_1_monthly", "sma200_daily", "voltarget_10pct_weekly"):
        diffs[sn] = {}
        for wn, w in windows.items():
            a = (results[(sn, "net_10bps")].net - rf).loc[w[0]:w[1]].to_numpy()
            b = (results[("buy_and_hold", "net_10bps")].net - rf).loc[w[0]:w[1]].to_numpy()
            d = BV.bootstrap_sharpe_diff_ci(a, b, B=400, seed=2)
            diffs[sn][wn] = {"diff_annual": d["diff"] * np.sqrt(252), "lo": d["lo"] * np.sqrt(252), "hi": d["hi"] * np.sqrt(252)}
    for (sn, cn), res in results.items():
        eq = (1 + res.net).cumprod()
        sub = eq.iloc[::21]
        curves[f"{sn}|{cn}"] = {"dates": [str(d.date()) for d in sub.index], "equity": sub.to_numpy()}
    cfg = {"quick": quick, "windows": windows, "costs": {k: v.to_dict() for k, v in costs.items()}, "datasets": ids,
           "constraints": {"allow_short": False, "max_leverage": 1.5},
           "n_strategies_specified_in_advance": 3,
           "note": "Strategies were fixed from textbook definitions before looking at results (12-1 trend, 200d SMA, 10% vol target) but "
                   "the author knows their long-run reputation; Fama-French Mkt is gross of trading frictions of the index itself.",
           "rf": "French RF column (daily, percent->decimal) earned on cash; leverage above 1 financed at rf+0.5%/yr in the net scenario",
           "research_only": True}
    m = {"stats": out, "sharpe_diff_vs_buy_and_hold_net10": diffs, "equity_curves": curves}
    return record_run("btr_real_classic_strategies", cfg, m, provenance_for(ids, "classic transparent strategies on the US market factor; research only"))


def real_evt_and_var(quick: bool) -> tuple[dict, dict]:
    ids = ["french_F-F_Research_Data_Factors_daily.zip"]
    f = french.daily_factors()
    mkt = (f["Mkt-RF"] + f["RF"]) / 100
    mkt = mkt.loc["1990-01-01":]
    r = mkt.to_numpy()
    losses = -r
    # ---------------- EVT on the raw daily losses
    qu = 0.95
    fit = evt.fit_pot(losses, quantile=qu)
    me = evt.mean_excess(losses)
    ts = evt.threshold_stability(losses)
    ks = np.unique(np.linspace(20, 600, 30).astype(int))
    hc = evt.hill_curve(losses, ks)
    qx, qy = evt.gpd_qq(losses[losses > fit.u] - fit.u, fit.xi, fit.beta)
    years = np.array([0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30])
    rl = []
    for y in years:
        mdays = y * 252
        if 1 / mdays < fit.zeta:
            lo, hi = fit.var_ci(1 / mdays)
            rl.append({"years": float(y), "level": fit.return_level(mdays), "lo": lo, "hi": hi,
                       "empirical": float(np.quantile(losses, 1 - 1 / mdays)) if mdays < len(losses) / 2 else None})
    garch = V.Garch11().fit(r)
    z = -(r - garch.mu) / np.sqrt(garch.sigma2(r)[:-1])
    fit_z = evt.fit_pot(z, quantile=0.90)
    varp = {}
    for p in (0.01, 0.005):
        hv, he = V.hist_var_es(losses, p)
        nv, ne = V.normal_var_es(losses.mean(), losses.std(ddof=1), p)
        varp[str(p)] = {"pot_var": fit.var(p), "pot_es": fit.es(p), "hist_var": hv, "hist_es": he, "normal_var": nv, "normal_es": ne,
                        "pot_var_ci": fit.var_ci(p)}
    worst = np.argsort(-losses)[:10]
    evt_m = {"fit": fit.to_dict(), "threshold_quantile": qu, "mean_excess": me, "stability": ts, "hill": {"k": hc[:, 0], "xi": hc[:, 1], "se": hc[:, 2]},
             "qq_model": qx, "qq_emp": qy, "return_levels": rl, "var_es_unconditional": varp,
             "garch_standardised": {"garch_params": garch.params(), "xi_residual_tail": fit_z.xi, "se_xi": fit_z.se_xi, "n_u": fit_z.n_u, "threshold_quantile": 0.90},
             "worst_days": [{"date": str(mkt.index[j].date()), "loss": float(losses[j])} for j in worst], "n_obs": len(losses),
             "sample": [str(mkt.index[0].date()), str(mkt.index[-1].date())],
             "xi_raw_vs_filtered_note": "raw-loss tail index mixes volatility clustering with conditional tails; the GARCH-standardised residual tail is the one used by GARCH-EVT"}
    evt_rec = record_run("btr_real_evt_market", {"quick": quick, "datasets": ids, "series": "Mkt-RF + RF (US market total return), daily, from 1990",
                                                 "research_only": True}, evt_m,
                         provenance_for(ids, "POT/GPD on US market daily losses; exceedances are NOT declustered; research only"))
    # ---------------- rolling VaR/ES backtests
    dates = mkt.index
    first = int(np.searchsorted(dates, pd.Timestamp("2003-01-01" if quick else "1995-01-01")))
    first = max(first, 1000)
    step = 126 if quick else 63
    cache: dict = {}
    methods = ["hist", "normal", "garch_n", "fhs", "garch_evt"]
    wins = {"full": (None, None), "GFC 2007-07..2009-06": ("2007-07-01", "2009-06-30"), "COVID 2020-02..2020-06": ("2020-02-15", "2020-06-30"),
            "calm 2013-2019": ("2013-01-01", "2019-12-31")}
    res: dict = {}
    series = {}
    t0 = time.time()
    for p in (0.01, 0.05):
        for mth in methods:
            fc = V.rolling_forecasts(r, p, mth, window=1000, step=step, first=first, cache=cache)
            d = dates[fc.pos]
            row = {}
            for wn, (a, b) in wins.items():
                msk = None if a is None else np.asarray((d >= a) & (d <= b))
                row[wn] = V.backtest_summary(fc, r, mask=msk, z2_sims=300 if quick else 1000, seed=7)
            row["meta"] = fc.meta
            res[f"{mth}|{p}"] = row
            if p == 0.01:
                series[mth] = np.round(fc.var, 5)
        print(f"    var p={p} done {time.time() - t0:.0f}s", flush=True)
    d = dates[np.arange(first, len(r))]
    series_rec = {"dates": [str(x.date()) for x in d], "loss": np.round(-r[first:], 5), "var_p1": series}
    cfg = {"quick": quick, "datasets": ids, "window": 1000, "refit_step": step, "p_levels": [0.01, 0.05], "forecast_window": [str(d[0].date()), str(d[-1].date())],
           "n_forecasts": len(d), "crisis_windows": {k: v for k, v in wins.items() if v[0]}, "methods": methods,
           "series": "Mkt-RF + RF (US value-weighted market total return, daily), 1990+",
           "leakage_note": "all forecasts use only returns before the forecast day; GARCH parameters refit on the last 1000 days every 63 days",
           "es_test": "Acerbi-Szekely Z2 with one-sided MC p-value from the forecast tail (1000 sims); ES level equals the VaR level p",
           "research_only": True}
    var_rec = record_run("btr_real_var_backtest", cfg, {"results": res, "series": series_rec},
                         provenance_for(ids, "GARCH/EVT/historical VaR-ES backtests on US market returns; research only"))
    return evt_rec, var_rec


def real_tail_dependence(quick: bool) -> dict:
    ids = ["french_F-F_Research_Data_Factors_daily.zip", "fred_DTWEXBGS.csv", "fred_BAMLH0A0HYM2.csv"]
    f = french.daily_factors()
    mkt = ((f["Mkt-RF"] + f["RF"]) / 100).rename("MKT")
    usd = fred.series("DTWEXBGS")
    hy = fred.series("BAMLH0A0HYM2")
    qs = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20]
    out = {}
    rng = np.random.default_rng(0)

    def one(name, a, b, label_b):
        df = pd.concat([a, b], axis=1).dropna()
        df.columns = ["x", "y"]
        n = len(df)
        res = {"n": n, "start": str(df.index[0].date()), "end": str(df.index[-1].date()), "y_definition": label_b}
        for filt in ("raw", "garch_filtered"):
            x = df.to_numpy()
            if filt == "garch_filtered":
                zs = []
                for j in range(2):
                    g = V.Garch11().fit(x[:, j])
                    zs.append((x[:, j] - g.mu) / np.sqrt(g.sigma2(x[:, j])[:-1]))
                x = np.column_stack(zs)
            u = C.pseudo_obs(x)
            fits = {k: ff(u) for k, ff in C.FITTERS.items()}
            ur = 1 - u
            fits_surv = C.fit_clayton(ur)  # survival (rotated 180 degrees) Clayton: upper-tail dependence
            emp = C.empirical_tail_dependence(u, qs)
            curves = {k: C.model_tail_curve(fit, qs, 200_000 if not quick else 50_000, seed=1) for k, fit in fits.items()}
            sc = C.model_tail_curve(fits_surv, qs, 200_000 if not quick else 50_000, seed=1)
            # bootstrap (iid pairs) CI of the empirical finite-q coefficients
            B = 100 if quick else 300
            bl, bu = [], []
            for _ in range(B):
                ub = u[rng.integers(0, n, n)]
                e = C.empirical_tail_dependence(ub, qs)
                bl.append(e["lower"]); bu.append(e["upper"])
            bl, bu = np.array(bl), np.array(bu)
            res[filt] = {"tau": float(stats.kendalltau(u[:, 0], u[:, 1])[0]), "spearman": float(stats.spearmanr(u[:, 0], u[:, 1])[0]),
                         "fits": {k: v.to_dict() for k, v in fits.items()},
                         "fit_survival_clayton": {"theta": fits_surv.params["theta"], "loglik": fits_surv.loglik, "aic": fits_surv.aic,
                                                  "lambda_U": float(2 ** (-1 / fits_surv.params["theta"]))},
                         "best_aic": min(list(fits) + ["survival_clayton"], key=lambda k: (fits_surv.aic if k == "survival_clayton" else fits[k].aic)),
                         "lr_gaussian_vs_t": C.lr_test_gaussian_vs_t(u),
                         "q": qs, "empirical_lower": emp["lower"], "empirical_upper": emp["upper"],
                         "empirical_lower_ci": [np.quantile(bl, 0.025, axis=0), np.quantile(bl, 0.975, axis=0)],
                         "empirical_upper_ci": [np.quantile(bu, 0.025, axis=0), np.quantile(bu, 0.975, axis=0)],
                         "model_lower": {k: v["lower"] for k, v in curves.items()}, "model_upper": {k: v["upper"] for k, v in curves.items()},
                         "scatter": np.round(u[:: max(1, n // 3000)], 4) if filt == "raw" else None}
            res[filt]["model_upper_survival_clayton"] = sc["lower"]  # lower tail of the Clayton fitted to (1-u) = upper tail of the data
        return res

    out["MKT_vs_negUSD"] = one("MKT_vs_negUSD", mkt, -usd.pct_change().rename("USD").dropna(), "minus the daily % change of the broad trade-weighted dollar index (so joint lower tail = equities fall while the dollar rises)")
    d_hy = (-hy.diff()).dropna().rename("HY")
    out["MKT_vs_negHYspread"] = one("MKT_vs_negHYspread", mkt, d_hy, "minus the daily change of the ICE BofA US High Yield OAS (FRED); joint lower tail = equities fall while HY spreads widen. only ~3 years are available from FRED")
    cfg = {"quick": quick, "datasets": ids, "q_grid": qs, "research_only": True,
           "note": "pseudo-observations are ranks/(n+1) (stationarity assumed; 'garch_filtered' removes volatility clustering by in-sample Gaussian-QML GARCH(1,1) standardisation). "
                   "Dates in the pair are the intersection of observation dates; the dollar index and equity close have different timing conventions (non-synchronous), "
                   "which biases measured dependence downward. The HY-spread pair has a short sample, so tail estimates are very noisy.",
           "pairs": {k: {"n": v["n"], "start": v["start"], "end": v["end"]} for k, v in out.items()}}
    return record_run("btr_real_tail_dependence", cfg, out, provenance_for(ids, "empirical vs copula tail dependence; research only"))


# =============================================================================================== driver
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    for fn in (engine_validation, validation_sharpe, validation_cv, validation_evt, validation_varbt, validation_copula):
        recs.append(fn(quick)); _t(recs[-1]["name"], t0)
    recs.append(real_multiple_testing(quick)); _t(recs[-1]["name"], t0)
    recs.append(real_classic(quick)); _t(recs[-1]["name"], t0)
    evt_rec, var_rec = real_evt_and_var(quick)
    recs += [evt_rec, var_rec]; _t("evt+var", t0)
    recs.append(real_tail_dependence(quick)); _t(recs[-1]["name"], t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(a.quick)
    print(f"wrote {len(out)} records: " + ", ".join(r["name"] for r in out))
