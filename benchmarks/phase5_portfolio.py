"""Phase 5 / portfolio construction: optimisers, HRP/HERC, Black-Litterman, regime allocation, real-data out-of-sample study.

SYNTHETIC record (synthetic=True):
  p5pf_synthetic_validation - known-answer checks of every optimiser (risk-contribution error, CVaR LP duality and brute force, BL form
                              agreement, Kelly, Garleanu-Pedersen rate, HRP structure, regime-signal causality) and a simulation with a KNOWN
                              covariance measuring the out-of-sample variance of minimum-variance portfolios by estimator and window.
REAL-DATA records (synthetic=False; axiom.data only, pinned by SHA-256):
  p5pf_real_snapshot - in-sample illustration on the last 500 days of the 25 Fama-French portfolios (frontier, risk contributions, HRP tree,
                       Black-Litterman prior vs posterior). NOT out-of-sample evidence.
  p5pf_real_oos_25   - rolling OUT-OF-SAMPLE study on the 25 size/book-to-market portfolios (primary, 1928-2026)
  p5pf_real_oos_48   - the same on the 48 industry portfolios (robustness, complete-data window 1969-2026)

Out-of-sample protocol: monthly rebalance at the close of the first trading day of each month using the last 500 days (including that
day); weights held from the next day; engine = ``axiom.backtest.engine`` (causal check + cost accounting). Cost: proportional cost of
5 bps (primary) of traded notional per unit |dw| (sensitivity 0 and 20 bps), no market impact, no short-borrow fee, cash earns the
French RF. All 23 candidate strategies and the 1/N benchmark are fixed in advance in ``StudyConfig`` and were run once (no tuning).
Leakage: weights at row t use rows <= t only (unit-tested prefix invariance + an uncached audit recorded here). Research, not advice.
Usage: PYTHONPATH=. python benchmarks/phase5_portfolio.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import optimize

from axiom.backtest import validation as BV
from axiom.backtest.engine import CostModel, performance_stats, run_backtest
from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import french
from axiom.data.store import provenance_for
from axiom.portfolio import hrp as H
from axiom.portfolio import optimizers as O
from axiom.portfolio import study as ST
from axiom.portfolio import views as V

DS = ["french_25_Portfolios_5x5_Daily.zip", "french_48_Industry_Portfolios_daily.zip", "french_F-F_Research_Data_Factors_daily.zip"]
COSTS = (5.0, 0.0, 20.0)  # first = primary
SUBPERIODS = {"full": (None, None), "pre1990": (None, "1989-12-31"), "post1990": ("1990-01-01", None), "post2000": ("2000-01-01", None)}
SQ = np.sqrt(252.0)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _r(x, nd=5):
    a = np.asarray(x, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


# =============================================================================================== SYNTHETIC
def _rand_cov(n, seed, cond=30.0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.exp(rng.uniform(0, np.log(cond), n))
    return (Q * ev) @ Q.T / ev.mean() * 1e-4


def synthetic_validation(quick: bool) -> dict:
    out: dict = {}
    # risk parity: contributions equal to machine precision
    out["rp_max_rc_error"] = {str(n): float(np.abs(O.risk_contributions(O.risk_parity(_rand_cov(n, n, 200)), _rand_cov(n, n, 200)) - 1 / n).max())
                              for n in (5, 25, 48, 100)}
    # QP vs SLSQP
    rng = np.random.default_rng(1)
    gaps = []
    for n in (8, 25, 48):
        S, mu = _rand_cov(n, n), rng.normal(2e-4, 3e-4, n)
        w = O.mean_variance(mu, S, 3.0)
        ref = optimize.minimize(lambda x, S=S, mu=mu: 0.5 * 3.0 * x @ S @ x - mu @ x, np.full(n, 1 / n), jac=lambda x, S=S, mu=mu: 3.0 * S @ x - mu,
                                bounds=[(0, None)] * n, constraints={"type": "eq", "fun": lambda x: x.sum() - 1}, method="SLSQP",
                                options={"ftol": 1e-16, "maxiter": 500})
        gaps.append({"n": n, "obj_ours_minus_slsqp": float((0.5 * 3.0 * w @ S @ w - mu @ w) - ref.fun), "max_abs_weight_diff": float(np.abs(w - ref.x).max())})
    out["qp_vs_slsqp"] = gaps
    # CVaR LP
    rng = np.random.default_rng(11)
    R = rng.standard_t(5, (400, 3)) * np.array([0.010, 0.015, 0.008]) + np.array([4e-4, 6e-4, 2e-4])
    cv = O.cvar_min(R, 0.9)
    lp = cv["lp"]
    dual = cv["b_ub"] @ lp.ineqlin.marginals + lp.eqlin.marginals[0]
    g = np.linspace(0, 1, 201)
    best = min(O.cvar_ru(-R @ np.array([a, b, 1 - a - b]), 0.9)[1] for a in g for b in g[g <= 1 - a + 1e-12])
    out["cvar_lp"] = {"lp_obj": float(lp.fun), "cvar_of_optimum": O.cvar_ru(-R @ cv["w"], 0.9)[1], "dual_obj": float(dual), "duality_gap": float(abs(dual - lp.fun)),
                      "brute_force_grid_best": float(best), "weights": _r(cv["w"], 6), "var": cv["var"]}
    # Black-Litterman
    errs = {"master_vs_standard": 0.0, "master_vs_gls": 0.0, "prior_limit": 0.0, "exact_views": 0.0}
    for seed in range(5):
        r = np.random.default_rng(seed)
        S = _rand_cov(6, seed)
        pi = V.implied_equilibrium_returns(S, r.dirichlet(np.ones(6)), 2.5)
        P, Q = r.standard_normal((2, 6)), r.normal(0, 5e-4, 2)
        Om = V.view_uncertainty(S, P, 0.05, 0.7) + 1e-9 * np.eye(2)
        a, b = V.black_litterman(S, pi, P, Q, Om, 0.05), V.black_litterman(S, pi, P, Q, Om, 0.05, "standard")
        mg, _ = V.gls_posterior(S, pi, P, Q, Om, 0.05)
        errs["master_vs_standard"] = max(errs["master_vs_standard"], float(np.abs(a["mu"] - b["mu"]).max() / np.abs(a["mu"]).max()))
        errs["master_vs_gls"] = max(errs["master_vs_gls"], float(np.abs(a["mu"] - mg).max() / np.abs(a["mu"]).max()))
        errs["prior_limit"] = max(errs["prior_limit"], float(np.abs(V.black_litterman(S, pi, P, Q, np.eye(2) * 1e12, 0.05)["mu"] - pi).max() / np.abs(pi).max()))
        errs["exact_views"] = max(errs["exact_views"], float(np.abs(P @ V.black_litterman(S, pi, P, Q, np.zeros((2, 2)), 0.05)["mu"] - Q).max()))
    out["black_litterman"] = errs
    # Kelly
    mu_, Sg = np.array([0.06, 0.04]), np.array([[0.04, 0.01], [0.01, 0.0225]])
    g1 = O.kelly_growth(O.kelly_weights(mu_, Sg), mu_, Sg)
    out["kelly"] = {"w_star": _r(O.kelly_weights(mu_, Sg), 8),
                    "growth_ratio_error": {str(f): float(abs(O.kelly_growth(O.kelly_weights(mu_, Sg, f), mu_, Sg) / g1 - f * (2 - f))) for f in (0.25, 0.5, 1.5)}}
    # Garleanu-Pedersen deterministic single-asset rate vs finite-horizon exact minimiser
    gp = []
    for a, lam, rho in ((1.0, 1.0, 1.0), (0.3, 2.0, 0.98), (5.0, 0.5, 0.9)):
        Tn = 400
        Hm, c = np.zeros((Tn, Tn)), np.zeros(Tn)
        for t in range(1, Tn + 1):
            d, i = rho**t, t - 1
            Hm[i, i] += d * (a + lam) + (rho * d * lam if t < Tn else 0.0)
            c[i] += -d * a
            if t > 1:
                Hm[i, i - 1] += -d * lam
                Hm[i - 1, i] += -d * lam
        x = np.concatenate([[0.0], np.linalg.solve(Hm, -c)])
        phi = 1 - O.gp_rate(a, lam, rho)
        gp.append({"a": a, "lam": lam, "rho": rho, "rate": O.gp_rate(a, lam, rho), "max_path_error": float(np.abs((1 - x[:40]) - phi ** np.arange(40)).max())})
    out["gp"] = gp
    # HRP structure over random block covariances with scrambled labels
    ok = 0
    reps = 40
    for s in range(reps):
        r = np.random.default_rng(s)
        n, rho_in = 12, r.uniform(0.5, 0.8)
        C = np.full((n, n), 0.05)
        for i in range(0, n, 4):
            C[i:i + 4, i:i + 4] = rho_in
        np.fill_diagonal(C, 1.0)
        sd = r.uniform(0.01, 0.03, n)
        perm = r.permutation(n)
        cov = (C * np.outer(sd, sd))[np.ix_(perm, perm)] * (1 + 0.02 * r.standard_normal((n, n)) @ np.eye(n))
        cov = (cov + cov.T) / 2
        o = H.hrp_weights(cov)["order"]
        ok += int((np.diff((perm // 4)[o]) != 0).sum() == 2)
    out["hrp"] = {"block_recovery_rate": ok / reps, "reps": reps,
                  "diag_inverse_variance_error": float(np.abs(H.hrp_weights(np.diag([1., 2, 4, 8, 3]))["w"] - (1 / np.array([1., 2, 4, 8, 3])) / (1 / np.array([1., 2, 4, 8, 3])).sum()).max())}
    # regime signal prefix invariance
    r = np.random.default_rng(0)
    x = np.concatenate([r.normal(0, 0.005, 1500), r.normal(0, 0.02, 100), r.normal(0, 0.005, 400)])
    f = V.regime_flags(x)
    out["regime_prefix_mismatches"] = int(sum((V.regime_flags(x[: k + 1]) != f[: k + 1]).sum() for k in (700, 1500, 1700)))
    # estimation error with KNOWN covariance: realised variance of min-variance portfolios relative to the oracle
    N = 25
    rng = np.random.default_rng(7)
    B = rng.normal(1.0, 0.3, (N, 1))
    true = 0.02**2 * (B @ B.T) + np.diag(rng.uniform(0.008, 0.02, N) ** 2)
    L = np.linalg.cholesky(true)
    w_or = O.min_variance(true, True)
    v_or = w_or @ true @ w_or
    w_or_ls = O.min_variance(true, False)
    v_or_ls = w_or_ls @ true @ w_or_ls  # unconstrained oracle, the right yardstick for the long/short rules
    reps = 30 if quick else 120
    res = {}
    for T in (125, 250, 500, 1000, 2500):
        acc = {k: [] for k in ("sample_lo", "lw_lo", "clip_lo", "sample_ls", "lw_ls", "rp_lw", "hrp_lw", "ew")}
        for _ in range(reps):
            X = rng.standard_normal((T, N)) @ L.T
            S = {k: O.cov_estimate(X, k) for k in ("sample", "lw", "clip")}
            ws = {"sample_lo": O.min_variance(S["sample"]), "lw_lo": O.min_variance(S["lw"]), "clip_lo": O.min_variance(S["clip"]),
                  "sample_ls": O.min_variance(S["sample"], False), "lw_ls": O.min_variance(S["lw"], False), "rp_lw": O.risk_parity(S["lw"]),
                  "hrp_lw": H.hrp_weights(S["lw"])["w"], "ew": np.full(N, 1.0 / N)}
            for k, w in ws.items():
                acc[k].append(w @ true @ w / (v_or_ls if k.endswith('_ls') else v_or))
        res[str(T)] = {k: {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(reps))} for k, v in acc.items()}
    out["oracle_ratio"] = {"N": N, "reps": reps, "oracle_variance": float(v_or), "oracle_variance_ls": float(v_or_ls), "by_T": res,
                           "note": "realised variance under the TRUE covariance / oracle minimum variance; *_ls rules are divided by the unconstrained oracle, all others by the long-only oracle (so every ratio is >= 1)"}
    return out


# =============================================================================================== REAL DATA
def load_real(quick: bool):
    P25 = french.daily_table("25_Portfolios_5x5_Daily")
    P48 = french.daily_table("48_Industry_Portfolios_daily")
    fac = french.daily_factors()
    assert P25.index.equals(P48.index)
    miss = P25.index[P25.isna().any(axis=1)]
    P25c = P25.drop(index=miss)  # the engine forbids NaN; missing days are DROPPED (all assets), never filled; recorded in config
    P48c = P48.loc[P48.dropna().index[0]:]
    assert not P48c.isna().any().any()
    if quick:
        P25c, P48c = P25c.iloc[-3500:], P48c.iloc[-3500:]
    rf = (fac["RF"] / 100.0)
    out = {}
    for k, P in (("25", P25c), ("48", P48c)):
        out[k] = ((P / 100.0), rf.reindex(P.index))
        assert not out[k][1].isna().any()
    return out, [str(d.date()) for d in miss]


def _monthly_positions(idx: pd.DatetimeIndex) -> np.ndarray:
    ym = idx.year * 12 + idx.month
    last = np.ones(len(idx), dtype=bool)
    last[:-1] = ym[1:] != ym[:-1]
    return np.flatnonzero(last)


def oos_study(label: str, R: pd.DataFrame, rf: pd.Series, quick: bool, t0: float) -> dict:
    cfg = ST.StudyConfig()
    names = list(ST.STRATEGIES)
    st = ST.Study(rf, cfg)
    reb = ST.rebalance_positions(R.index, cfg.window)
    start = int(reb[0]) + 1  # first day with a held (non-cash) position
    runs = {c: {} for c in COSTS}
    t1 = time.time()
    for bps in COSTS:
        for n in names:
            runs[bps][n] = run_backtest(R, st.weights_fn(n), rf=rf.to_numpy(), costs=CostModel(cost_bps=bps),
                                        check_causal=(bps == COSTS[0] and n == "gp_mv_lw"))
        _t(f"{label}: engine runs at {bps} bps done ({time.time() - t1:.0f}s)", t0)
    # uncached prefix audit: fresh Study (no cached targets), truncated panel, ALL strategies
    k = start + 1500
    audit = ST.Study(rf, cfg).build_all(R.iloc[: k + 1], use_cache=False)
    full = st.build_all(R)
    audit_err = float(max(np.abs(audit[n] - full[n][: k + 1]).max() for n in names))
    _t(f"{label}: prefix audit max |dW| = {audit_err:.2e}", t0)

    idx = R.index[start:]
    rfv = rf.to_numpy()[start:]
    net = {bps: np.column_stack([runs[bps][n].net.to_numpy()[start:] for n in names]) for bps in COSTS}
    turn = np.array([runs[COSTS[0]][n].turnover.to_numpy()[start:].mean() * 252 for n in names])  # annual sum |dw| (two-sided)
    ex5 = net[COSTS[0]] - rfv[:, None]
    T = len(idx)
    iew = names.index("ew")
    cand = [i for i, n in enumerate(names) if n != "ew"]

    # bootstrap (paired) of the Sharpe ratios and of the difference to 1/N
    B = 200 if quick else 1000
    mb = max(2.0, T ** (1 / 3))
    srb = ST.paired_bootstrap_sharpes(ex5, B, mb, seed=2024)
    _t(f"{label}: bootstrap {B} resamples done", t0)
    # per-period Sharpe moments, DSR
    sr_d = ex5.mean(0) / ex5.std(0, ddof=1)
    var_trials = float(np.var(sr_d[cand], ddof=1))
    n_cand = len(cand)
    trials_list = {"candidates": n_cand, "candidates_x_cost_levels": n_cand * len(COSTS)}
    rows = {}
    pvals = []
    for i, n in enumerate(names):
        mo = BV.sharpe_moments(ex5[:, i])
        ps = performance_stats(net[COSTS[0]][:, i], rfv)
        lo, hi = np.quantile(srb[:, i], [0.025, 0.975]) * SQ
        row = {"stats": {k: _f(v) for k, v in ps.items()}, "sharpe_boot_ci": [float(lo), float(hi)], "sharpe_boot_se": float(srb[:, i].std(ddof=1) * SQ),
               "turnover_annual": float(turn[i]), "skew": mo["skew"], "kurt": mo["kurt"]}
        if i != iew:
            d = ST.sharpe_diff_hac(ex5[:, i], ex5[:, iew])
            dd = srb[:, i] - srb[:, iew]
            row["vs_ew"] = {"diff_sharpe_ann": d["diff"] * SQ, "se_ann": d["se"] * SQ, "z": d["z"], "p": d["p"],
                            "boot_ci": [float(np.quantile(dd, 0.025) * SQ), float(np.quantile(dd, 0.975) * SQ)]}
            pvals.append(d["p"])
            for key, N_ in (("dsr", n_cand), ("dsr_x_costs", n_cand * len(COSTS)), ("dsr_both_universes", 2 * n_cand)):
                dsr = BV.deflated_sharpe(mo["sr"], T, N_, var_trials, mo["skew"], mo["kurt"])
                row[key] = {"sr0_ann": dsr["sr0"] * SQ, "dsr": _f(dsr["dsr"]), "n_trials": N_}
            row["psr0"] = _f(BV.psr(mo["sr"], T, mo["skew"], mo["kurt"], 0.0))
        rows[n] = row
    # DSR of the ACTIVE return over 1/N (the question "does it beat 1/N after deflation?"; the plain DSR above only tests SR > 0,
    # which 1/N itself passes over a century of data)
    act = ex5[:, cand] - ex5[:, [iew]]
    sr_act = act.mean(0) / act.std(0, ddof=1)
    var_act = float(np.var(sr_act, ddof=1))
    for j, i in enumerate(cand):
        mo = BV.sharpe_moments(act[:, j])
        rows[names[i]]["dsr_active"] = {"sr_active_ann": float(mo["sr"] * SQ), "var_trials": var_act, **{
            key: {"sr0_ann": float(BV.deflated_sharpe(mo["sr"], T, N_, var_act, mo["skew"], mo["kurt"])["sr0"] * SQ),
                  "dsr": _f(BV.deflated_sharpe(mo["sr"], T, N_, var_act, mo["skew"], mo["kurt"])["dsr"]), "n_trials": N_}
            for key, N_ in (("n", n_cand), ("n_x_costs", n_cand * len(COSTS)), ("n_both_universes", 2 * n_cand))}}
    adj = ST.holm(np.array(pvals))
    for j, i in enumerate(cand):
        rows[names[i]]["vs_ew"]["p_holm"] = float(adj[j])
    # cost sensitivity
    for i, n in enumerate(names):
        rows[n]["cost_sensitivity"] = {str(int(bps)): {k: _f(v) for k, v in performance_stats(net[bps][:, i], rfv).items() if k in ("sharpe", "ann_return_arith", "cagr", "max_drawdown")}
                                       for bps in COSTS}
    # PBO (CSCV) across the strategy set (1/N + 23 candidates) and across candidates only
    pb = BV.pbo_cscv(ex5, S=16, max_combos=3000, seed=5)
    pb_c = BV.pbo_cscv(ex5[:, cand], S=16, max_combos=3000, seed=5)
    # sub-periods
    subs = {}
    for sp, (a, b) in SUBPERIODS.items():
        m = np.ones(T, dtype=bool)
        if a:
            m &= idx >= pd.Timestamp(a)
        if b:
            m &= idx <= pd.Timestamp(b)
        if m.sum() < 250:  # sub-period absent from the (quick) sample
            continue
        sub = {"n": int(m.sum()), "first": str(idx[m][0].date()), "last": str(idx[m][-1].date()), "by_strategy": {}}
        for i, n in enumerate(names):
            ps = performance_stats(net[COSTS[0]][m, i], rfv[m])
            e = {"sharpe": _f(ps["sharpe"]), "se": _f(ps["sharpe_se_hac"]), "ann_return_arith": _f(ps["ann_return_arith"]), "max_drawdown": _f(ps["max_drawdown"])}
            if i != iew:
                d = ST.sharpe_diff_hac(ex5[m, i], ex5[m, iew])
                e["diff_vs_ew_ann"], e["z_vs_ew"] = d["diff"] * SQ, d["z"]
            sub["by_strategy"][n] = e
        subs[sp] = sub
    # curves for figures: monthly samples of net wealth (5 bps) and worst drawdown in the month
    mp = _monthly_positions(idx)
    wealth = np.cumprod(1.0 + net[COSTS[0]], axis=0)
    dd = 1.0 - wealth / np.maximum.accumulate(np.vstack([np.ones((1, len(names))), wealth]), axis=0)[1:]
    ddm = pd.DataFrame(dd, index=idx).groupby([idx.year, idx.month]).max().to_numpy()
    curves = {"dates": [str(idx[p].date()) for p in mp], "log10_wealth": {n: _r(np.log10(wealth[mp, i]), 4) for i, n in enumerate(names)},
              "max_dd_in_month": {n: _r(ddm[:, i], 4) for i, n in enumerate(names)}}
    # regime diagnostics (past-only signal vs FUTURE realised vol)
    ewr = R.to_numpy().mean(1)
    flags = V.regime_flags(ewr, cfg.regime_window, cfg.regime_threshold, cfg.regime_min_periods)
    fwd = pd.Series(ewr).rolling(21).std().shift(-21).to_numpy()
    ok = np.isfinite(fwd) & np.isfinite(V.expanding_percentile(V.trailing_vol(ewr, cfg.regime_window), cfg.regime_min_periods))
    regime = {"frac_risk_off": float(flags[ok].mean()), "mean_fwd21_vol_risk_off_ann": float(fwd[ok & flags].mean() * SQ),
              "mean_fwd21_vol_risk_on_ann": float(fwd[ok & ~flags].mean() * SQ)}
    ranked = sorted(cand, key=lambda i: -sr_d[i])
    best = names[ranked[0]]
    metrics = {
        "strategies": rows, "order": names, "candidates": [names[i] for i in cand], "n_trials": trials_list, "var_sr_trials_per_period": var_trials,
        "pbo_all": {"pbo": pb["pbo"], "n_combos": pb["n_combos"], "S": pb["S"], "n_strategies": pb["n_strategies"], "median_oos_logit": float(np.median(pb["logits"]))},
        "pbo_candidates": {"pbo": pb_c["pbo"], "n_combos": pb_c["n_combos"], "n_strategies": pb_c["n_strategies"]},
        "pbo_logits": _r(pb["logits"][:2000], 3), "subperiods": subs, "curves": curves, "regime": regime,
        "best_candidate_by_net_sharpe": best, "prefix_audit": {"cutoff_row": int(k), "max_abs_weight_diff": audit_err, "strategies_checked": len(names)},
        "solver_fallbacks": dict(st.stats), "n_rebalances": int(len(reb)), "bootstrap": {"B": B, "mean_block": mb, "type": "stationary, paired across strategies"},
        "sample": {"first": str(idx[0].date()), "last": str(idx[-1].date()), "n_days": T, "universe_first": str(R.index[0].date())},
        "engine_causal_check": "run_backtest(check_causal=True) on gp_mv_lw (path-dependent); unit tests check all strategies uncached; audit above",
    }
    return metrics


def real_snapshot(R25: pd.DataFrame, rf: pd.Series) -> dict:
    cfg = ST.StudyConfig()
    X = (R25.iloc[-cfg.window:].to_numpy() - rf.iloc[-cfg.window:].to_numpy()[:, None])
    N = X.shape[1]
    mu = X.mean(0)
    S = O.cov_estimate(X, "lw")
    Ss = O.cov_estimate(X, "sample")
    ann = lambda w: (float(w @ mu * 252), float(np.sqrt(w @ S @ w) * SQ))  # noqa: E731
    tg = ST.window_targets(X, cfg)
    pts = {n: ann(tg[n]) for n in ("ew", "minvar_lo_lw", "maxsharpe_lo_lw", "rp_lw", "hrp_lw", "herc_lw", "cvar_lo", "mv_lo_lw", "bl_lw", "kelly_half_lw")}
    front = []
    for lam in np.geomspace(0.05, 2000, 80):
        w = O.mean_variance(mu, S, lam, True)
        front.append(ann(w))
    front_ls = [ann(O.mean_variance(mu, S, lam, False)) for lam in np.geomspace(1.0, 2000, 60)]
    hr = H.hrp_weights(S)
    # BL
    pi = V.implied_equilibrium_returns(S, np.full(N, 1 / N), cfg.bl_delta)
    mom = np.prod(1.0 + X[-252:-21], axis=0) - 1.0
    P = V.momentum_view(mom, max(1, int(round(cfg.bl_leg_frac * N))))
    Om = V.view_uncertainty(S, P, cfg.bl_tau)
    bl = V.black_litterman(S, pi, P, np.array([cfg.bl_q_annual / 252]), Om, cfg.bl_tau)
    rc = {n: _r(O.risk_contributions(tg[n], S), 6) for n in ("ew", "minvar_lo_lw", "rp_lw", "hrp_lw")}
    return {"assets": list(R25.columns), "window": [str(R25.index[-cfg.window].date()), str(R25.index[-1].date())], "n": cfg.window,
            "frontier_long_only": front, "frontier_long_short": front_ls, "points": pts, "weights": {n: _r(tg[n], 6) for n in tg},
            "risk_contrib": rc, "hrp_link": hr["link"].tolist(), "hrp_order": hr["order"],
            "bl": {"pi_ann": _r(pi * 252), "mu_post_ann": _r(bl["mu"] * 252), "mu_sample_ann": _r(mu * 252), "P": _r(P[0], 4), "q_ann": cfg.bl_q_annual,
                   "w_prior": _r(np.full(N, 1 / N), 6), "w_post": _r(tg["bl_lw"], 6), "w_eq_from_pi": _r(O.mean_variance(pi, S, cfg.bl_delta, True), 6)},
            "cond_sample": float(np.linalg.cond(Ss)), "cond_lw": float(np.linalg.cond(S)), "cfg": cfg.to_dict()}


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    _t("synthetic validation", t0)
    recs.append(record_run("p5pf_synthetic_validation", {"quick": quick}, synthetic_validation(quick),
                           Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=7, note="random covariances, t(5) scenarios, block-structured covariances")))
    _t("loading real data", t0)
    data, dropped = load_real(quick)
    R25, rf25 = data["25"]
    R48, rf48 = data["48"]
    cfg = ST.StudyConfig()
    base_cfg = {"quick": quick, "study": cfg.to_dict(), "costs_bps": list(COSTS), "cost_model": "proportional bps of traded notional, no impact, no borrow fee; cash earns French RF",
                "rebalance": "close of first trading day of each month", "dropped_days_with_missing_values": dropped,
                "data_window": {"25": [str(R25.index[0].date()), str(R25.index[-1].date())], "48": [str(R48.index[0].date()), str(R48.index[-1].date())]},
                "leakage": "weights at t use returns <= t; one-day execution lag in the engine; no parameter tuned on results"}
    recs.append(record_run("p5pf_real_snapshot", {**base_cfg, "universe": "25 portfolios", "kind": "in-sample illustration"},
                           real_snapshot(R25, rf25), provenance_for(DS[::2], "in-sample illustration on the final 500 days; not out-of-sample")))
    _t("snapshot done", t0)
    for key, (R, rf) in (("25", (R25, rf25)), ("48", (R48, rf48))):
        m = oos_study(key, R, rf, quick, t0)
        recs.append(record_run(f"p5pf_real_oos_{key}", {**base_cfg, "universe": f"{key} portfolios", "n_assets": R.shape[1]}, m,
                               provenance_for(DS[:2] if key == "25" else [DS[1], DS[2]], f"rolling out-of-sample portfolio study, {key} assets")))
        _t(f"oos {key} done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.quick)
