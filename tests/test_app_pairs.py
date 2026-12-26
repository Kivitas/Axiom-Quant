"""Pairs / stat-arb analyses (axiom/app/analyses_pairs.py) and the ``pairs_tester`` simulator (axiom/app/simlab_pairs.py).
Every estimator is validated against a planted truth (VAR, cointegrated pair, OU path with known half-life, known betas) or first
principles; statsmodels is used as an independent cross-check where installed.  All series are seeded TEST DATA made here.

NOTE: import ``axiom.app.analyses`` / ``axiom.app.simlab`` first (they auto-discover the packs; a pack imported first would
register nothing because of the circular import)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import analyses, simlab  # noqa: I001  (must come before the pack imports)
from axiom.app import analyses_pairs as A
from axiom.app import simlab_pairs as SP
from axiom.app.analyses import Resolved, clean, validate_params
from axiom.app.server import create_app
from axiom.app.state import InsufficientDataError, InvalidInputError

IDS = ["rolling_beta", "lead_lag", "granger", "cointegration", "kalman_hedge", "ou_fit", "pairs_spread"]


def call(aid, frame, **params):
    a = analyses.ANALYSES[aid]
    p = validate_params(a.params, params)
    res = Resolved(list(frame.columns), frame, [], [], isinstance(frame.index, pd.DatetimeIndex))
    return clean(a.fn(res, p))


def table(out, title_start):
    return next(t for t in out["tables"] if t["title"].startswith(title_start))


def kv(out, title_start):
    return {r[0]: r[1] for r in table(out, title_start)["rows"]}


def ar1(n, phi, rng, sd=1.0):
    e = sd * rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def rw(n, rng):
    return np.cumsum(rng.standard_normal(n))


# ------------------------------------------------------------------------------------------------------------ registry
def test_packs_load_through_the_registries():
    for i in IDS:
        assert i in analyses.ANALYSES
        d = analyses.ANALYSES[i].description
        assert "Limits" in d, i  # honest limitation text in every description
    assert "pairs_tester" in simlab.SIMULATORS
    sim = simlab.SIMULATORS["pairs_tester"]
    assert sim.needs_dataset and "no real orders" in sim.description and "Limits" in sim.description
    c = TestClient(create_app())
    assert {a["id"] for a in c.get("/api/analyses").json()} >= set(IDS)
    meta = next(s for s in c.get("/api/simlab/simulators").json() if s["id"] == "pairs_tester")
    assert meta["needs_dataset"] is True
    # empty state
    r = c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": "ds_x"})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"
    assert c.post("/api/analyses/granger/run", json={}).status_code == 409


# ------------------------------------------------------------------------------------------------------------ rolling beta
def test_rolling_beta_matches_direct_computation_and_recovers_planted_beta():
    rng = np.random.default_rng(1)
    n, w = 3000, 60
    b = 0.01 * rng.standard_normal(n)
    y = 1.5 * b + 0.005 * rng.standard_normal(n)
    beta, corr = A.rolling_beta_corr(y, b, w)
    assert np.isnan(beta[: w - 1]).all()
    for t in (w - 1, 500, 2999):
        sl = slice(t - w + 1, t + 1)
        assert beta[t] == pytest.approx(np.cov(y[sl], b[sl])[0, 1] / np.var(b[sl], ddof=1), rel=1e-10)
        assert corr[t] == pytest.approx(np.corrcoef(y[sl], b[sl])[0, 1], rel=1e-10)
    # window-60 betas scatter around 1.5 with s.e. sigma_e / (sigma_b sqrt(w))
    se = 0.005 / (0.01 * math.sqrt(w))
    assert abs(np.nanmean(beta) - 1.5) < 0.02 and 0.7 * se < np.nanstd(beta) < 1.3 * se
    frame = pd.DataFrame({"B": b, "Y": y})
    out = call("rolling_beta", frame, input_kind="return", benchmark="B", window=w)
    row = table(out, "Beta")["rows"][0]
    assert abs(row[1] - 1.5) < 3.5 * row[2] and row[3] > 0
    assert abs(row[3] - row[2]) < 0.2 * row[2]  # iid errors: HAC s.e. close to the OLS one
    assert len(out["series"][0]["columns"]["Y"]) == n
    with pytest.raises(InvalidInputError):
        call("rolling_beta", frame, input_kind="return", benchmark="nope")
    with pytest.raises(InvalidInputError):
        call("rolling_beta", frame, input_kind="return")


def test_rolling_beta_tracks_a_planted_step_after_one_window():
    rng = np.random.default_rng(2)
    n, w = 2000, 100
    b = 0.01 * rng.standard_normal(n)
    true = np.where(np.arange(n) < 1000, 0.5, 1.5)
    y = true * b + 0.003 * rng.standard_normal(n)
    beta, _ = A.rolling_beta_corr(y, b, w)
    assert abs(np.nanmean(beta[w:1000]) - 0.5) < 0.05 and abs(np.mean(beta[1000 + w:]) - 1.5) < 0.05
    assert abs(beta[1000 + w // 2] - 1.0) < 0.35  # half a window in, the estimate is in between (stated lag)


def test_rolling_beta_from_prices_uses_simple_returns():
    rng = np.random.default_rng(3)
    n = 400
    pb = 100 * np.cumprod(1 + 0.01 * rng.standard_normal(n))
    py = 50 * np.cumprod(1 + 1.2 * np.diff(np.concatenate([[100], pb])) / np.concatenate([[100], pb])[:-1])
    out = call("rolling_beta", pd.DataFrame({"B": pb, "Y": py}), input_kind="price", benchmark="B", window=50)
    assert table(out, "Beta")["rows"][0][1] == pytest.approx(1.2, abs=1e-9)  # exact: y returns are 1.2 x benchmark returns


# ------------------------------------------------------------------------------------------------------------ lead-lag
def test_lead_lag_finds_planted_lag_and_prewhitening_removes_spurious_ccf():
    rng = np.random.default_rng(4)
    n, L = 4000, 3
    x = ar1(n, 0.7, rng)
    y = np.zeros(n)
    y[L:] = 0.5 * x[:-L]
    y += 0.5 * rng.standard_normal(n)
    out = call("lead_lag", pd.DataFrame({"x": x, "y": y}), input_kind="return", max_lag=10)
    s = kv(out, "Summary")
    assert s["largest pre-whitened |ccf| at lag"] == L  # x leads y by 3
    rows = {r[0]: r for r in table(out, "Cross-correlation")["rows"]}
    assert rows[L][6] is True and rows[-L][6] is False
    # truth: corr(x_t, y_{t+3}) = 0.5 sd(x) / sd(y) with sd(x)^2 = 1/(1-0.49), var(y) = 0.25 var(x) + 0.25
    vx = 1 / (1 - 0.49)
    truth = 0.5 * vx / math.sqrt(vx * (0.25 * vx + 0.25))
    assert abs(rows[L][1] - truth) < 3 * 1 / math.sqrt(n)
    # independent persistent series: the raw band is far too narrow, the pre-whitened band holds
    raw = pw = 0
    reps = 20
    for k in range(reps):
        r2 = np.random.default_rng(100 + k)
        o = call("lead_lag", pd.DataFrame({"a": ar1(500, 0.9, r2), "b": ar1(500, 0.9, r2)}), input_kind="return", max_lag=20)
        t = kv(o, "Summary")
        raw += t["lags with |ccf| outside the raw band"]
        pw += t["lags with |ccf| outside the pre-whitened band"]
    assert raw / (reps * 41) > 0.3 and pw / (reps * 41) < 0.12
    with pytest.raises(InvalidInputError):
        call("lead_lag", pd.DataFrame({"a": x, "b": y, "c": x}), input_kind="return")


# ------------------------------------------------------------------------------------------------------------ Granger
def _var2(n, rng):
    x, y = np.zeros(n), np.zeros(n)
    for t in range(2, n):
        x[t] = 0.4 * x[t - 1] + rng.standard_normal()
        y[t] = 0.3 * y[t - 1] + 0.25 * x[t - 1] + 0.2 * x[t - 2] + rng.standard_normal()
    return x, y


def test_granger_recovers_planted_var_and_selects_lag_by_bic():
    rng = np.random.default_rng(5)
    x, y = _var2(3000, rng)
    assert A.select_var_lag(x, y, 6) == 2
    out = call("granger", pd.DataFrame({"x": x, "y": y}), input_kind="return", max_lag=6)
    rows = {r[0]: r for r in table(out, "Granger")["rows"]}
    assert rows["x -> y"][1] == 2 and rows["x -> y"][3] < 1e-10 and rows["x -> y"][5] < 1e-10
    assert rows["y -> x"][3] > 0.01  # y does not cause x in the planted system (seeded; p ~ U(0,1) under H0)
    assert rows["x -> y"][6] == pytest.approx(0.45, abs=0.08)  # sum of the cause coefficients 0.25 + 0.2
    sens = table(out, "Sensitivity")["rows"]
    assert len(sens) == 6 and min(sens, key=lambda r: r[1])[0] == 2
    fixed = call("granger", pd.DataFrame({"x": x, "y": y}), input_kind="return", max_lag=6, lag=3)
    assert table(fixed, "Granger")["rows"][0][1] == 3


def test_granger_f_matches_statsmodels_and_has_correct_size():
    rng = np.random.default_rng(6)
    x, y = _var2(800, rng)
    g = A.granger_f(y, x, 2)  # does x help predict y?
    sm = pytest.importorskip("statsmodels.tsa.stattools")
    ref = sm.grangercausalitytests(np.column_stack([y, x]), maxlag=2)[2][0]["ssr_ftest"]
    assert g["F"] == pytest.approx(ref[0], rel=1e-8) and g["p"] == pytest.approx(ref[1], rel=1e-6, abs=1e-300)
    reps = 400
    rej = rej_w = 0
    for _ in range(reps):
        a, b = rng.standard_normal(300), rng.standard_normal(300)
        gg = A.granger_f(a, b, 2)
        rej += gg["p"] < 0.05
        rej_w += gg["p_wald"] < 0.05
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(rej / reps - 0.05) < 3.5 * se and abs(rej_w / reps - 0.05) < 4 * se


# ------------------------------------------------------------------------------------------------------------ Engle-Granger
def test_eg_matches_statsmodels_statistic_and_critical_values():
    rng = np.random.default_rng(7)
    n = 800
    x = rw(n, rng)
    y = 2 * x + ar1(n, 0.9, rng)
    e = A.eg_test(y, x[:, None])
    sm = pytest.importorskip("statsmodels.tsa.stattools")
    t_sm, p_sm, crit_sm = sm.coint(y, x, trend="c", autolag="bic")
    assert e["stat"] == pytest.approx(t_sm, rel=1e-9)  # same OLS, same ADF, same BIC lag
    assert e["beta"][0] == pytest.approx(2.0, abs=0.1) and e["p"] < 0.01 and p_sm < 0.01
    # Monte-Carlo critical values vs MacKinnon's (statsmodels' response surface; ~sampling error of 2000 draws, sd ~ 0.04)
    null = A.eg_null(800, 1, 0, 4000)
    c = A._crit(null)
    for k, lab in enumerate(("1%", "5%", "10%")):
        assert abs(c[lab] - crit_sm[k]) < 0.12
    # two regressors: the null moves to the left (MacKinnon: about -3.74 at 5% for k=2 regressors, UNVERIFIED from memory)
    assert A._crit(A.eg_null(800, 2, 0, 3000))["5%"] < c["5%"] - 0.25
    with pytest.raises(InsufficientDataError):
        A.eg_test(y[:10], x[:10, None])


def test_eg_false_positive_rate_on_independent_random_walks_and_the_naive_alternatives():
    rng = np.random.default_rng(8)
    n, reps = 250, 300
    eg = df_ = tt = 0
    for _ in range(reps):
        y, x = rw(n, rng), rw(n, rng)
        e = A.eg_test(y, x[:, None], n_sim=1500)
        eg += e["p"] < 0.05
        df_ += e["stat"] < -2.86  # the ordinary Dickey-Fuller 5% value: wrong for regression residuals
        b, _, cov = A._ols(y, np.column_stack([np.ones(n), x]))
        tt += abs(b[1] / math.sqrt(cov[1, 1])) > 1.96
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(eg / reps - 0.05) < 4 * se + 0.01  # BIC lag selection and bucketed n leave a small size distortion (measured ~0.07)
    assert df_ / reps > 0.10  # naive Dickey-Fuller critical values: far above the nominal 5%
    assert tt / reps > 0.6  # spurious regression: the slope "t-test" finds a relationship in most independent pairs


def test_eg_power_is_low_for_slow_mean_reversion_documented_limit():
    rng = np.random.default_rng(9)
    n, reps = 250, 60
    rate = {}
    for phi in (0.98, 0.8):
        c = 0
        for _ in range(reps):
            x = rw(n, rng)
            y = x + ar1(n, phi, rng)
            c += A.eg_test(y, x[:, None], n_sim=1000)["p"] < 0.05
        rate[phi] = c / reps
    assert rate[0.98] < 0.35 and rate[0.8] > 0.9  # half-life 34 bars: mostly missed; half-life 3 bars: found


def test_cointegration_analysis_and_validation():
    rng = np.random.default_rng(10)
    n = 700
    x = rw(n, rng)
    y = 1.5 * x + ar1(n, 0.85, rng)
    f = pd.DataFrame({"y": np.exp(0.01 * y + 4), "x": np.exp(0.01 * x + 4)})
    out = call("cointegration", f, log=True, n_sim=500)
    eg = table(out, "Engle-Granger")["rows"]
    assert len(eg) == 2 and eg[0][3] < 0.01  # both orderings reported
    jo = table(out, "Johansen trace")["rows"]
    assert jo[0][4] < 0.01 and jo[1][4] > 0.05  # rank 1
    vec = table(out, "Johansen cointegrating")["rows"]
    assert vec[1][1] == pytest.approx(-1.5, abs=0.15)  # beta_1 = (1, -1.5)
    with pytest.raises(InvalidInputError):
        call("cointegration", pd.DataFrame({"a": np.arange(100.0) - 5, "b": np.arange(100.0) + 1}), log=True)
    with pytest.raises(InvalidInputError):
        call("cointegration", pd.DataFrame(np.exp(rng.standard_normal((200, 5))), columns=list("abcde")))


# ------------------------------------------------------------------------------------------------------------ Johansen
def _johansen_reference(Y):
    """Independent implementation (no lagged differences): eigenvalues of S11^-1 S10 S00^-1 S01 with np.linalg.eig."""
    dY = np.diff(Y, axis=0)
    n = len(dY)
    t = np.arange(n, dtype=float)
    Xd = np.column_stack([np.ones(n), t])
    R0 = dY - dY.mean(0)
    Y1 = Y[:-1]
    R1 = Y1 - Xd @ np.linalg.lstsq(Xd, Y1, rcond=None)[0]
    S00, S01, S11 = R0.T @ R0 / n, R0.T @ R1 / n, R1.T @ R1 / n
    lam = np.sort(np.linalg.eig(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01)))[0].real)[::-1]
    return lam


def test_johansen_eigenvalues_trace_and_rank_against_reference_and_planted_rank():
    rng = np.random.default_rng(11)
    n = 600
    x1, x2 = rw(n, rng), rw(n, rng)
    y = x1 + 1.0 * x2 + ar1(n, 0.7, rng)  # one cointegrating relation among (y, x1, x2): (1, -1, -1)
    Y = np.column_stack([y, x1, x2])
    j = A.johansen(Y, k_ar_diff=0, n_sim=800)
    ref = _johansen_reference(Y)
    assert j["eig"] == pytest.approx(ref, rel=1e-8)
    T = len(Y) - 1
    assert j["trace"][0] == pytest.approx(-T * np.log(1 - ref).sum(), rel=1e-8)
    assert j["rank"] == 1
    b = j["beta"][:, 0]
    assert b == pytest.approx([1.0, -1.0, -1.0], abs=0.15)
    jl = A.johansen(Y, k_ar_diff=2, n_sim=800)
    assert jl["rank"] == 1 and jl["T"] == T - 2
    # independent random walks: rank 0 in most draws (rejection rate ~5% by the Monte-Carlo critical value, small-sample slack)
    rej = sum(A.johansen(np.column_stack([rw(250, rng), rw(250, rng)]), 0, 800)["rank"] > 0 for _ in range(150))
    assert rej / 150 < 0.14


def test_johansen_monte_carlo_critical_values_against_dickey_fuller_first_principles():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.adfvalues import mackinnoncrit

    # one common trend: the trace statistic of the detrended (constant + trend) VECM is the square of the Dickey-Fuller t with
    # constant and trend, so its 95% point is mackinnoncrit('ct')[5%]^2 (asymptotic); finite-sample n = 500 and 1500 draws -> 6%
    nl = A.johansen_null(500, 1, 1500)
    crit = mackinnoncrit(N=1, regression="ct", nobs=500)[1]
    assert np.quantile(nl, 0.95) == pytest.approx(crit**2, rel=0.08)
    # the null grows with the number of common trends
    assert np.quantile(A.johansen_null(500, 2, 800), 0.95) > np.quantile(nl, 0.95) + 8


# ------------------------------------------------------------------------------------------------------------ Kalman
def _dense_kalman(y, x, qa, qb, r, th0, P0, start):
    th, P = np.array(th0, float), np.array(P0, float)
    Q = np.diag([qa, qb])
    ll, e_all, S_all, a_all, b_all = 0.0, [], [], [], []
    for t in range(start, len(y)):
        P = P + Q
        h = np.array([1.0, x[t]])
        S = float(h @ P @ h + r)
        e = float(y[t] - h @ th)
        a_all.append(th[0])
        b_all.append(th[1])
        e_all.append(e)
        S_all.append(S)
        ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
        K = P @ h / S
        th = th + K * e
        P = (np.eye(2) - np.outer(K, h)) @ P
    return ll, np.array(e_all), np.array(S_all), np.array(a_all), np.array(b_all)


def test_kalman_filter_matches_dense_matrix_implementation():
    rng = np.random.default_rng(12)
    n = 300
    x = rw(n, rng) * 0.3
    y = 0.2 + 1.3 * x + 0.1 * rng.standard_normal(n)
    th0, P0, s2 = A.kalman_init(y, x, 25)
    f = A.kalman_hedge_filter(y, x, 1e-5, 1e-4, 0.01, th0, P0, 25)
    ll, e, S, a, b = _dense_kalman(y, x, 1e-5, 1e-4, 0.01, th0, P0, 25)
    assert f["loglik"] == pytest.approx(ll, rel=1e-10)
    for k, ref in (("e", e), ("S", S), ("a", a), ("b", b)):
        assert f[k] == pytest.approx(ref, rel=1e-8, abs=1e-12)


def test_kalman_tracks_planted_step_in_hedge_ratio_better_than_static_ols():
    rng = np.random.default_rng(13)
    n = 1500
    x = np.cumsum(0.05 * rng.standard_normal(n))
    bt = np.where(np.arange(n) < 750, 1.0, 1.8)
    y = 0.3 + bt * x + 0.05 * rng.standard_normal(n)
    h = A.hedge_signals(y, x, "kalman", q_rel=1e-4, warmup=30)
    ok = ~np.isnan(h["beta"])
    rmse_k = math.sqrt(np.mean((h["beta"][ok] - bt[ok]) ** 2))
    b_static = A._ols(y, np.column_stack([np.ones(n), x]))[0][1]
    rmse_s = math.sqrt(np.mean((b_static - bt) ** 2))
    assert rmse_k < 0.5 * rmse_s  # measured 0.11 vs 0.43
    assert abs(np.mean(h["beta"][1400:]) - 1.8) < 0.1 and abs(np.mean(h["beta"][500:700]) - 1.0) < 0.1
    # before the step the model is correctly specified: standardised innovations have unit variance and no autocorrelation.
    # (At the step they are huge by construction and the running-mean observation variance stays inflated afterwards: stated limit.)
    z = h["z"][60:700]
    assert abs(z.std(ddof=1) - 1) < 0.1 and abs(np.corrcoef(z[1:], z[:-1])[0, 1]) < 0.1
    assert np.nanmax(np.abs(h["z"][750:760])) > 4


def test_kalman_analysis_mle_recovers_constant_beta_and_reports_fit():
    rng = np.random.default_rng(14)
    n = 800
    lx = np.cumsum(0.03 * rng.standard_normal(n)) + 4
    ly = 0.5 + 1.25 * lx + 0.02 * rng.standard_normal(n)
    out = call("kalman_hedge", pd.DataFrame({"y": np.exp(ly), "x": np.exp(lx)}), log=True)
    s = kv(out, "Kalman")
    assert abs(s["latest dynamic hedge ratio (predicted)"] - 1.25) < 0.1
    assert abs(s["dynamic hedge ratio max"] - s["dynamic hedge ratio min"]) < 0.5
    assert abs(s["standardised innovations: std (should be ~1)"] - 1) < 0.1
    assert "WHOLE" in table(out, "Kalman")["note"]  # the look-ahead in the fitted variances is stated


# ------------------------------------------------------------------------------------------------------------ OU
def test_ou_fit_recovers_known_parameters_first_principles():
    rng = np.random.default_rng(15)
    theta, mu, sigma, dt, n = 0.05, 3.0, 0.4, 1.0, 20000
    b = math.exp(-theta * dt)
    sd_e = sigma * math.sqrt((1 - b * b) / (2 * theta))  # exact transition sd
    x = np.empty(n)
    x[0] = mu
    for i in range(1, n):
        x[i] = mu + b * (x[i - 1] - mu) + sd_e * rng.standard_normal()
    f = A.ou_fit(x)
    assert abs(f["b"] - b) < 3.5 * f["se_b"]
    assert abs(f["mu"] - mu) < 3.5 * f["sd_eq"] / math.sqrt(n) * math.sqrt((1 + b) / (1 - b))  # s.e. of the sample mean of AR(1)
    assert abs(f["half_life"] - math.log(2) / theta) / (math.log(2) / theta) < 0.08
    assert abs(f["sigma"] - sigma) / sigma < 0.08
    assert f["sd_eq"] == pytest.approx(sigma / math.sqrt(2 * theta), rel=0.06)


def test_ou_bootstrap_ci_coverage_and_random_walk_has_unbounded_half_life():
    rng = np.random.default_rng(16)
    hl, reps = 15, 100
    b = math.exp(-math.log(2) / hl)
    cover = 0
    for _ in range(reps):
        bs = A.ou_bootstrap(ar1(500, b, rng), 300, rng)
        cover += bs["hl_lo"] <= hl <= bs["hl_hi"]
    assert cover / reps > 0.85  # basic bootstrap; nominal 95% (the plain percentile interval measured ~0.78)
    out = call("ou_fit", pd.DataFrame({"s": rw(400, rng)}), n_boot=200)
    kvs = kv(out, "Ornstein")
    assert kvs["bootstrap share of b* >= 1 (no mean reversion)"] > 0.05 or "inf" in kvs[[k for k in kvs if "half-life 95%" in k][0]]
    assert any("random walk" in t for t in out["text"])


def test_ou_zscore_signals_causal_vs_look_ahead_columns():
    rng = np.random.default_rng(17)
    x = ar1(1500, 0.9, rng)
    out = call("ou_fit", pd.DataFrame({"s": x}), n_boot=100, entry_z=2.0, exit_z=0.5)
    ser = out["series"][1]["columns"]
    zc = np.array([np.nan if v is None else v for v in ser["causal z"]])
    assert np.isnan(zc[:10]).all() and not np.isnan(zc[-1])
    # causal z at t equals the z-score against the trailing window ending at t
    win = int(np.sum(np.isnan(zc))) + 1
    t = 900
    w = x[t - win + 1:t + 1]
    assert zc[t] == pytest.approx((x[t] - w.mean()) / w.std(ddof=1), rel=1e-10)
    sig = kv(out, "z-score signal")
    assert sig["entries long (z < -2.0)"] + sig["entries short (z > 2.0)"] > 3
    assert any("looks ahead" in str(n.get("note", "")) for n in out["tables"])


# ------------------------------------------------------------------------------------------------------------ hedge signals: prefix invariance
@pytest.mark.parametrize("method", ["rolling_ols", "kalman"])
def test_causal_hedge_signals_are_prefix_invariant_and_static_is_not(method):
    rng = np.random.default_rng(18)
    n = 400
    x = np.cumsum(0.01 * rng.standard_normal(n)) + 4.0
    y = 1.1 * x + ar1(n, 0.9, rng, 0.01)
    full = A.hedge_signals(y, x, method, window=50, q_rel=1e-4, warmup=30)
    for m in (120, 250, 333):
        part = A.hedge_signals(y[: m + 1], x[: m + 1], method, window=50, q_rel=1e-4, warmup=30)
        for k in ("beta", "alpha", "z"):
            assert np.array_equal(full[k][: m + 1], part[k], equal_nan=True), (method, k, m)
        junk_y, junk_x = y.copy(), x.copy()
        junk_y[m + 1:] = rng.standard_normal(n - m - 1) * 5 + 9
        junk_x[m + 1:] = rng.standard_normal(n - m - 1) * 5 + 1
        alt = A.hedge_signals(junk_y, junk_x, method, window=50, q_rel=1e-4, warmup=30)
        assert np.array_equal(full["z"][: m + 1], alt["z"][: m + 1], equal_nan=True)
    st_full = A.hedge_signals(y, x, "static_full_sample")
    st_part = A.hedge_signals(y[:250], x[:250], "static_full_sample")
    assert not np.allclose(st_full["z"][:250], st_part["z"])  # the look-ahead method DOES change the past
    with pytest.raises(InvalidInputError):
        A.hedge_signals(y, x, "nope")


# ------------------------------------------------------------------------------------------------------------ pairs_spread analysis
def test_pairs_spread_analysis_smoke_and_look_ahead_flag():
    rng = np.random.default_rng(19)
    n = 500
    x = np.cumsum(0.01 * rng.standard_normal(n)) + 4.6
    y = 1.2 * x + ar1(n, 0.9, rng, 0.01)
    f = pd.DataFrame({"y": np.exp(y), "x": np.exp(x)})
    for h in ("rolling_ols", "kalman", "static_full_sample"):
        out = call("pairs_spread", f, hedge=h, n_boot=100)
        assert table(out, "Hedge ratio and Engle-Granger")["rows"][0][1] == h
        assert kv(out, "Ornstein")["bootstrap draws"] == 100
        flagged = any("LOOK-AHEAD" in t for t in out["text"])
        assert flagged == (h == "static_full_sample")
    assert kv(out, "Hedge ratio and Engle")["Engle-Granger p-value (MC)"] < 0.05


# ------------------------------------------------------------------------------------------------------------ simulator: engine
def test_target_states_state_machine():
    z = np.array([0, -1, -2.5, -1, -0.2, 0.3, 2.2, 1.0, 4.5, 3.0, 1.0, 0.2, 2.1, np.nan])
    got = SP.target_states(z, entry=2.0, exit_=0.5, stop=4.0)
    # long on -2.5, hold through -1, flat at -0.2 (> -0.5); short on 2.2, stop-out on 4.5 and blocked until |z| < 0.5; short on 2.1
    assert list(got) == [0, 0, 1, 1, 0, 0, -1, -1, 0, 0, 0, 0, -1, 0]


def test_pair_engine_hand_accounting_costs_and_marking():
    py = np.array([100.0, 100.0, 102.0, 104.0, 103.0, 101.0])
    px = np.array([50.0, 50.0, 50.0, 51.0, 52.0, 52.0])
    beta = np.full(6, 2.0)
    tgt = np.array([0, 1, 1, 0, 0, 0])  # long spread decided at the close of bar 1, filled at bar 2; exit decided bar 3, filled bar 4
    kw = dict(cash0=10000.0, borrow_per_bar=0.0, frac=1.0)
    free = SP.simulate_pair(py, px, beta, tgt, cost=0.0, **kw)
    N = 10000.0
    ny, nx = N / 3, -2 * N / 3  # notional split y : x = 1 : 2, long y / short x
    sy, sx = ny / 102.0, nx / 50.0
    assert free["equity"][1] == pytest.approx(10000.0) and free["equity"][2] == pytest.approx(10000.0)
    cash2 = 10000.0 - ny - nx
    assert free["equity"][3] == pytest.approx(cash2 + sy * 104.0 + sx * 51.0)
    end = cash2 + sy * 103.0 + sx * 52.0  # exit filled at bar 4
    assert free["equity"][4] == pytest.approx(end) and free["equity"][5] == pytest.approx(end)
    assert len(free["trades"]) == 1 and free["trades"][0]["pnl"] == pytest.approx(end - 10000.0)
    cost = 0.001
    paid = SP.simulate_pair(py, px, beta, tgt, cost=cost, **kw)
    entry_cost = cost * (abs(ny) + abs(nx))
    exit_cost = cost * (abs(sy * 103.0) + abs(sx * 52.0))
    assert paid["costs"] == pytest.approx(entry_cost + exit_cost)
    # costs reduce final equity by the entry cost plus the exit cost (paid out of cash, which earns nothing)
    assert free["equity"][-1] - paid["equity"][-1] == pytest.approx(entry_cost + exit_cost, rel=1e-9)
    borrow = SP.simulate_pair(py, px, beta, tgt, cost=0.0, cash0=10000.0, borrow_per_bar=0.0001, frac=1.0)
    # the short x leg is held (and charged) at bars 2 and 3; marked at 50 and 51 there; it is closed at bar 4 before accrual
    assert borrow["costs"] == pytest.approx(0.0001 * (abs(nx) * 50.0 / 50.0 + abs(nx) * 51.0 / 50.0), rel=1e-9)


# ------------------------------------------------------------------------------------------------------------ simulator: through the API
def _prices_pair(n=900, seed=20, coint=True):
    rng = np.random.default_rng(seed)
    lx = np.log(100) + np.cumsum(0.01 * rng.standard_normal(n))
    if coint:
        ly = 1.1 * lx - 0.2 + ar1(n, 0.93, rng, 0.01)
    else:
        ly = np.log(80) + np.cumsum(0.01 * rng.standard_normal(n))
    return np.exp(ly), np.exp(lx), pd.bdate_range("2018-01-01", periods=n).strftime("%Y-%m-%d")


def _upload(c, df, name):
    r = c.post("/api/uploads", files={"file": (name, df.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def test_pairs_tester_two_columns_one_dataset_and_two_datasets():
    py, px, d = _prices_pair()
    c = TestClient(create_app())
    both = _upload(c, pd.DataFrame({"date": d, "Y": py, "X": px}), "both.csv")
    r = c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": both, "columns": ["Y", "X"], "seed": 4,
                                        "params": {"spurious_paths": 20}})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["watermark"] == "SIMULATION - not market data" and j["banner"].startswith("simulated trading on real data - no real orders")
    assert j["result"]["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    assert j["provenance"][0]["on_real_data"] == {"dataset_ids": [both]} and j["provenance"][1]["dataset_id"] == both
    titles = [t["title"] for t in j["result"]["tables"]]
    assert titles[0].startswith("Pairs strategy") and any(t.startswith("Independent random walks") for t in titles)
    assert any("no real orders" in t.lower() for t in j["result"]["text"]) and any("look-ahead" in t.lower() for t in j["result"]["text"])
    assert [s["title"] for s in j["result"]["series"]][:2] == ["Equity (simulated)", "Drawdown"]
    # two separate datasets: dataset_id = the first, `series` names both
    a = _upload(c, pd.DataFrame({"date": d, "close": py}), "a.csv")
    b = _upload(c, pd.DataFrame({"date": d, "close": px}), "b.csv")
    r2 = c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": a, "seed": 4, "params": {"spurious_paths": 20},
                                         "series": [{"dataset_id": a, "column": "close"}, {"dataset_id": b, "column": "close"}]})
    assert r2.status_code == 200, r2.text
    j2 = r2.json()
    assert {p.get("dataset_id") for p in j2["provenance"][1:]} == {a, b}
    m1 = {r[0]: r[1] for r in j["result"]["tables"][0]["rows"]}
    m2 = {r[0]: r[1] for r in j2["result"]["tables"][0]["rows"]}
    assert m1["final equity"] == pytest.approx(m2["final equity"], rel=1e-12)  # same two series either way
    assert [d_["id"] for d_ in c.get("/api/state").json()["datasets"]] == [both, a, b]  # nothing simulated became a dataset
    # validation errors are shown, not swallowed
    assert c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": both, "columns": ["Y", "X"],
                                           "params": {"entry_z": 0.5, "exit_z": 0.6}}).status_code == 422
    assert c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": both, "columns": ["Y", "X"],
                                           "params": {"y": "Y", "x": "Y"}}).status_code == 422
    assert c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": both, "columns": ["Y", "X"],
                                           "params": {"hedge": "magic"}}).status_code == 422
    neg = _upload(c, pd.DataFrame({"date": d, "Y": py - 1000, "X": px}), "neg.csv")
    assert c.post("/api/simlab/run", json={"simulator": "pairs_tester", "dataset_id": neg, "columns": ["Y", "X"]}).status_code == 422


def test_pairs_tester_profits_on_planted_cointegrated_pairs_and_is_deterministic():
    p = validate_params(SP.PARAMS, {})
    sharpes = []
    for seed in range(5):  # property over several draws, not one chosen seed (measured: all positive, Sharpe 0.6 - 1.4)
        py, px, _ = _prices_pair(n=1500, seed=seed)
        eq = SP.run_pipeline(py, px, p)["equity"]
        r = np.diff(eq) / eq[:-1]
        assert eq[-1] > p["initial_cash"]
        sharpes.append(r.mean() / r.std() * math.sqrt(252))
    assert np.median(sharpes) > 0.5
    py, px, d = _prices_pair(n=1500, seed=0)
    c = TestClient(create_app())
    did = _upload(c, pd.DataFrame({"date": d, "Y": py, "X": px}), "p.csv")
    body = {"simulator": "pairs_tester", "dataset_id": did, "columns": ["Y", "X"], "seed": 5, "params": {"spurious_paths": 60}}
    j = c.post("/api/simlab/run", json=body).json()
    m = {r[0]: r[1] for r in j["result"]["tables"][0]["rows"]}
    assert m["total return"] > 0 and m["Sharpe ratio (risk-free rate 0)"] > 0.5 and m["round trips closed"] > 10
    noise = next(t for t in j["result"]["tables"] if t["title"].startswith("Same strategy"))
    nrows = {r[0]: r[1] for r in noise["rows"]}
    assert nrows["share of noise paths with Sharpe >= yours"] < 0.1  # far in the upper tail of the noise distribution
    assert abs(nrows["mean Sharpe"]) < 0.4
    j_again = c.post("/api/simlab/run", json=body).json()
    assert j_again["result"]["tables"][0]["rows"] == j["result"]["tables"][0]["rows"]  # seeded and deterministic
    costly = c.post("/api/simlab/run", json={**body, "params": {"spurious_paths": 0, "fee_bps": 200.0, "slippage_bps": 100.0}}).json()
    mc = {r[0]: r[1] for r in costly["result"]["tables"][0]["rows"]}
    assert mc["total return"] < m["total return"] and mc["costs paid (fees, slippage, borrow)"] > m["costs paid (fees, slippage, borrow)"]
    assert not any(t["title"].startswith("Independent random walks") for t in costly["result"]["tables"])  # spurious_paths = 0 is off


# ------------------------------------------------------------------------------------------------------------ no look-ahead proofs
@pytest.mark.parametrize("hedge", ["rolling_ols", "kalman"])
def test_pairs_backtest_prefix_invariance_including_scrambled_future(hedge):
    py, px, _ = _prices_pair(n=500, seed=22)
    p = {**validate_params(SP.PARAMS, {}), "hedge": hedge, "window": 40, "entry_z": 1.5, "exit_z": 0.3, "stop_z": 3.5, "warmup": 30}
    full = SP.run_pipeline(py, px, p)
    assert len(full["trades"]) >= 3  # the property is not vacuous
    rng = np.random.default_rng(0)
    for m in (90, 200, 321, 450):
        part = SP.run_pipeline(py[: m + 1], px[: m + 1], p)
        # to rounding: vectorised sums can differ in the last digit with the array length
        assert np.allclose(full["equity"][: m + 1], part["equity"], rtol=1e-12, atol=0), (hedge, m)
        assert np.allclose(full["target"][: m + 1][:-1], part["target"][:-1], rtol=1e-12, atol=0)
        jy, jx = py.copy(), px.copy()
        jy[m + 1:] = 50 + 100 * rng.random(len(jy) - m - 1)
        jx[m + 1:] = 50 + 100 * rng.random(len(jx) - m - 1)
        alt = SP.run_pipeline(jy, jx, p)
        assert np.allclose(full["equity"][: m + 1], alt["equity"][: m + 1], rtol=1e-12, atol=0), (hedge, m)


def test_static_full_sample_is_look_ahead_and_inflates_noise_performance():
    p = validate_params(SP.PARAMS, {})
    py, px, _ = _prices_pair(n=400, seed=23, coint=False)
    static = {**p, "hedge": "static_full_sample", "entry_z": 1.5, "exit_z": 0.3}
    full = SP.run_pipeline(py, px, static)
    part = SP.run_pipeline(py[:300], px[:300], static)
    assert not np.allclose(full["equity"][:300], part["equity"])  # the past changes when the future is appended: look-ahead
    # on independent random walks the causal rule earns ~0 Sharpe while the full-sample hedge "earns" a large one
    rng = np.random.default_rng(1)
    sh = {"rolling_ols": [], "static_full_sample": []}
    for _ in range(40):
        ly = 4.6 + np.cumsum(0.01 * rng.standard_normal(400))
        lx = 4.6 + np.cumsum(0.01 * rng.standard_normal(400))
        for h in sh:
            eq = SP.run_pipeline(np.exp(ly), np.exp(lx), {**p, "hedge": h})["equity"]
            r = np.diff(eq) / eq[:-1]
            sh[h].append(r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else 0.0)
    se = {h: np.std(v, ddof=1) / math.sqrt(len(v)) for h, v in sh.items()}
    assert abs(np.mean(sh["rolling_ols"])) < 3.5 * se["rolling_ols"] + 0.1
    assert np.mean(sh["static_full_sample"]) > np.mean(sh["rolling_ols"]) + 0.5  # measured: ~1.2 vs ~0.0


def test_spurious_cointegration_demo_false_positive_rates():
    p = validate_params(SP.PARAMS, {})
    rng = np.random.default_rng(24)
    py = np.exp(4.6 + np.cumsum(0.01 * rng.standard_normal(250)))
    px = np.exp(4.6 + np.cumsum(0.012 * rng.standard_normal(250)))
    d = SP.spurious_demo(py, px, p, np.random.default_rng(2), 200, None, 1.0)[0]
    k = d["n"]
    se = math.sqrt(0.05 * 0.95 / k)
    assert abs(d["eg"] / k - 0.05) < 4 * se + 0.01  # valid test: near nominal (BIC lag choice leaves a small distortion)
    assert d["naive_df"] / k > 0.10 and d["naive_t"] / k > 0.6  # invalid procedures: many false "relationships"
    assert abs(d["sharpe"].mean()) < 3.5 * d["sharpe"].std(ddof=1) / math.sqrt(k) + 0.05
