"""Tests for the backtest engine, validation methods and tail-risk toolkit. All data here are SIMULATED with known truth."""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from axiom.backtest import engine as E
from axiom.backtest import validation as BV
from axiom.risk import copulas as C
from axiom.risk import evt
from axiom.risk import var_es as V


def _panel(T=600, N=3, seed=0, mu=0.0004, sd=0.01):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(mu, sd, (T, N)), index=pd.bdate_range("2010-01-01", periods=T), columns=list("ABC")[:N]
    )


# ------------------------------------------------------------------------------------------------ engine
def test_constant_weights_match_closed_form():
    R = _panel()
    w = np.array([0.5, 0.3, 0.2])
    res = E.run_backtest(R, lambda p: pd.DataFrame(np.tile(w, (len(p), 1)), index=p.index, columns=p.columns))
    expected = R.to_numpy()[1:] @ w + (1 - w.sum()) * 0.0
    np.testing.assert_allclose(res.net.to_numpy()[1:], expected, atol=1e-14)
    assert res.net.iloc[0] == 0.0  # nothing held on day 0
    # fully invested single asset = buy and hold of the asset: equity = price ratio
    r1 = R[["A"]]
    one = E.run_backtest(r1, lambda p: pd.DataFrame(np.ones((len(p), 1)), index=p.index, columns=p.columns))
    np.testing.assert_allclose((1 + one.net).prod(), (1 + r1["A"].iloc[1:]).prod(), rtol=1e-12)
    # buy-and-hold turnover is exactly zero after the initial purchase: weight 1 stays 1
    assert one.turnover.iloc[1:].abs().max() < 1e-12
    assert one.turnover.iloc[0] == pytest.approx(1.0)


def test_drift_and_turnover_analytic_two_assets():
    R = _panel(T=50, N=2)
    w = np.array([0.6, 0.4])
    res = E.run_backtest(R, lambda p: pd.DataFrame(np.tile(w, (len(p), 1)), index=p.index, columns=p.columns))
    r = R.to_numpy()[5]
    g = w @ r
    drifted = w * (1 + r) / (1 + g)
    assert res.turnover.iloc[5] == pytest.approx(np.abs(w - drifted).sum(), rel=1e-12)


def test_costs_reduce_return_by_exactly_turnover_times_cost():
    R = _panel(N=1)
    fn = lambda p: pd.DataFrame(
        np.where(np.arange(len(p)) % 2 == 0, 1.0, -0.5)[:, None], index=p.index, columns=p.columns
    )  # noqa: E731
    free = E.run_backtest(R, fn)
    paid = E.run_backtest(R, fn, costs=E.CostModel(cost_bps=7.0))
    np.testing.assert_allclose(free.net, paid.gross, atol=1e-15)
    diff = (paid.gross - paid.net).to_numpy()
    np.testing.assert_allclose(diff[1:], 7e-4 * free.turnover.to_numpy()[:-1], atol=1e-15)
    assert diff[0] == 0
    assert paid.params["costs"]["cost_bps"] == 7.0  # parameters are recorded
    imp = E.run_backtest(R, fn, costs=E.CostModel(cost_bps=0.0, impact=0.01))
    assert (imp.gross - imp.net).sum() > 0


def test_zero_signal_earns_rf_or_zero():
    R = _panel()
    zero = lambda p: pd.DataFrame(np.zeros(p.shape), index=p.index, columns=p.columns)  # noqa: E731
    assert E.run_backtest(R, zero).net.abs().max() == 0
    rf = 0.0001
    res = E.run_backtest(R, zero, rf=rf)
    np.testing.assert_allclose(res.net, rf, atol=1e-15)
    assert res.turnover.abs().max() == 0


def test_constraints():
    R = _panel()
    big = lambda p: pd.DataFrame(np.tile([2.0, -2.0, 1.0], (len(p), 1)), index=p.index, columns=p.columns)  # noqa: E731
    res = E.run_backtest(R, big, constraints=E.Constraints(allow_short=False, max_leverage=2.0))
    assert (res.weights >= 0).all().all()
    assert res.weights.abs().sum(axis=1).max() <= 2.0 + 1e-12
    res2 = E.run_backtest(R, big, constraints=E.Constraints(max_leverage=2.5, max_weight=1.0))
    assert res2.weights.abs().sum(axis=1).max() <= 2.5 + 1e-12 and res2.weights.abs().max().max() <= 1.0
    # financing: net long 2x pays borrow spread on the excess leverage
    lev = lambda p: pd.DataFrame(np.full((len(p), 1), 2.0), index=p.index, columns=p.columns)  # noqa: E731
    a = E.run_backtest(R[["A"]], lev)
    b = E.run_backtest(R[["A"]], lev, costs=E.CostModel(borrow_spread=0.0252))
    np.testing.assert_allclose((a.gross - b.gross).to_numpy()[1:], 0.0252 / 252 * 1.0, atol=1e-15)


def test_lookahead_is_caught():
    R = _panel()
    peek = lambda p: np.sign(p.shift(-1)).fillna(0.0)  # noqa: E731  uses tomorrow's return
    with pytest.raises(E.LookAheadError):
        E.run_backtest(R, peek)
    with pytest.raises(E.LookAheadError):  # centred window
        E.run_backtest(R, lambda p: np.sign(p.rolling(5, center=True, min_periods=1).mean()))
    with pytest.raises(E.LookAheadError):  # full-sample normalisation
        E.run_backtest(R, lambda p: p / p.std())
    ok = lambda p: np.sign(p.rolling(20, min_periods=1).mean())  # noqa: E731
    E.run_backtest(R, ok)  # causal: passes
    # the peeking strategy would look spectacular if not caught
    naive = E.run_backtest(R, peek, check_causal=False)
    assert E.performance_stats(naive.net)["sharpe"] > 10


def test_nan_panel_rejected():
    R = _panel()
    R.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        E.run_backtest(R, lambda p: p * 0)


def test_drawdown_and_stats():
    r = np.array([0.1, -0.5, 0.2, 0.3])
    eq = np.cumprod(1 + r)
    assert E.max_drawdown(r) == pytest.approx(1 - eq[1] / eq[0])
    s = E.performance_stats(np.array([0.01, -0.01, 0.02, 0.0]))
    assert s["hit_rate"] == 0.5 and s["max_drawdown"] == pytest.approx(0.01)


def test_sharpe_hac_se_matches_sampling_sd():
    rng = np.random.default_rng(3)
    for phi, tol in [(0.0, 0.10), (0.25, 0.12)]:
        srs, ses = [], []
        for _ in range(600):
            e = rng.standard_normal(1100)
            x = np.empty(1100)
            x[0] = e[0]
            for t in range(1, 1100):
                x[t] = phi * x[t - 1] + e[t]
            x = x[100:] + 0.04
            sr, se = E.sharpe_hac_se(x)
            srs.append(sr)
            ses.append(se)
        ratio = np.mean(ses) / np.std(srs, ddof=1)
        assert abs(ratio - 1) < tol, (phi, ratio)  # HAC SE tracks the true sampling sd (iid and AR(1))
    # iid normal closed form
    sr, se = E.sharpe_hac_se(rng.standard_normal(200000) + 0.02)
    assert se == pytest.approx(np.sqrt((1 + 0.02**2 / 2) / 200000), rel=0.05)


# ------------------------------------------------------------------------------------------------ validation
def test_purged_kfold_removes_overlap_and_embargo():
    n, H, emb = 500, 12, 7
    t1 = np.minimum(np.arange(n) + H, n - 1)
    for tr, te in BV.purged_kfold_splits(n, t1, 5, embargo=emb):
        a = te[0]
        end = t1[te].max()  # last position touched by a test label
        assert not np.any((t1[tr] >= a) & (tr <= end))  # no training label intersects the test labels
        assert not np.any((tr > end) & (tr <= end + emb))
        assert len(np.intersect1d(tr, te)) == 0
        # purging removed exactly the H obs before the test block (their labels reach into it)
        if a > H:
            assert not np.any((tr >= a - H) & (tr < a))
            assert np.all(np.isin(np.arange(max(0, a - 3 * H), a - H), tr))


def test_cpcv_counts_and_paths():
    n, N, k = 600, 6, 2
    t1 = np.minimum(np.arange(n) + 10, n - 1)
    splits = list(BV.cpcv_splits(n, t1, N, k, embargo=5))
    assert len(splits) == comb(N, k)
    for tr, te, _combo in splits:
        assert len(np.intersect1d(tr, te)) == 0
        overlap = (te[None, :] <= t1[tr][:, None]) & (
            t1[te][None, :] >= tr[:, None]
        )  # train label intersects a test label
        assert not overlap.any()
    paths = BV.cpcv_paths(N, k)
    assert len(paths) == comb(N - 1, k - 1)
    used = {}
    for p in paths:
        assert set(p) == set(range(N))
        for g, s in p.items():
            assert g in s
            used[(g, s)] = used.get((g, s), 0) + 1
    assert all(v == 1 for v in used.values())  # each (group, split) pair supplies exactly one path


def _leak_r2(seed, n=3000, H=20, K=100):
    from sklearn.neighbors import KNeighborsRegressor

    rng = np.random.default_rng(seed)
    W = np.cumsum(rng.standard_normal(n + H))
    y = W[H : H + n] - W[:n]  # label spans [i, i+H]; pure noise w.r.t. any feature known at i
    x = np.arange(
        n, dtype=float
    )  # deliberately "leaky" slowly-varying feature (lets a flexible model memorise the label)
    t1 = np.minimum(np.arange(n) + H, n - 1)
    out = {}
    for name, tt, emb in [("naive", np.arange(n), 0), ("purged_embargo", t1, H)]:
        sse = sst = 0.0
        for tr, te in BV.purged_kfold_splits(n, tt, K, embargo=emb):
            p = KNeighborsRegressor(1).fit(x[tr, None], y[tr]).predict(x[te, None])
            sse += np.sum((y[te] - p) ** 2)
            sst += np.sum((y[te] - y[tr].mean()) ** 2)
        out[name] = 1 - sse / sst
    return out


def test_purging_removes_leakage_synthetic():
    res = [_leak_r2(s) for s in range(4)]
    naive = np.array([r["naive"] for r in res])
    pur = np.array([r["purged_embargo"] for r in res])
    # truth: the label is unpredictable from the feature, so true out-of-sample R^2 <= 0. Naive CV reports R^2 > 0 (leak).
    assert naive.mean() > 0.05 and naive.min() > 0.0
    assert pur.max() < 0.0
    assert (naive - pur).min() > 0.5


def test_expected_max_sharpe_vs_monte_carlo():
    rng = np.random.default_rng(11)
    T, reps = 500, 300
    for N in (10, 100, 1000):
        mx = np.array(
            [(lambda X: (X.mean(0) / X.std(0, ddof=1)).max())(rng.standard_normal((T, N))) for _ in range(reps)]
        )
        se = mx.std(ddof=1) / np.sqrt(reps)
        formula = BV.expected_max_sharpe(N, 1.0 / T)
        # measured agreement of the extreme-value formula with MC is within ~1.5% for N >= 10; allow 4 MC se + 3% approximation slack
        assert abs(formula - mx.mean()) < 4 * se + 0.03 * mx.mean(), (N, formula, mx.mean(), se)
        exact = BV.exact_expected_max_normal(N) / np.sqrt(T)
        assert abs(formula - exact) / exact < 0.03


def test_exact_expected_max_normal_quadrature():
    f = lambda x: 5 * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** 4  # noqa: E731
    assert BV.exact_expected_max_normal(5) == pytest.approx(integrate.quad(f, -10, 10)[0], rel=1e-8)
    assert BV.exact_expected_max_normal(2) == pytest.approx(1 / np.sqrt(np.pi), rel=1e-6)  # known closed form


def test_psr_calibration_null_rejection_rate():
    rng = np.random.default_rng(5)
    R, T, alpha = 3000, 500, 0.05
    # normal returns
    rej = sum(
        BV.psr(**{"sr_hat": m["sr"], "n": T, "skew": m["skew"], "kurt": m["kurt"], "sr_star": 0.0}) > 1 - alpha
        for m in (BV.sharpe_moments(rng.standard_normal(T)) for _ in range(R))
    )
    se = np.sqrt(alpha * (1 - alpha) / R)
    assert abs(rej / R - alpha) < 4 * se
    # skewed fat-tailed returns with true mean zero: PSR with estimated moments still near nominal
    big = rng.standard_t(5, 1_000_000) / np.sqrt(5 / 3)
    big = np.where(big < 0, big * 1.3, big * 0.8)
    mu = big.mean()
    rej = 0
    for _ in range(R):
        x = rng.standard_t(5, T) / np.sqrt(5 / 3)
        x = np.where(x < 0, x * 1.3, x * 0.8) - mu
        m = BV.sharpe_moments(x)
        rej += BV.psr(m["sr"], T, m["skew"], m["kurt"], 0.0) > 1 - alpha
    assert abs(rej / R - alpha) < 4 * se + 0.01  # extra slack: estimated skew/kurtosis noise, measured ~0.05


def test_dsr_deflates_selected_null_strategy():
    rng = np.random.default_rng(8)
    T, N, R = 500, 100, 400
    raw = dsr = 0
    for _ in range(R):
        X = rng.standard_normal((T, N))
        srs = X.mean(0) / X.std(0, ddof=1)
        b = srs.argmax()
        m = BV.sharpe_moments(X[:, b])
        raw += BV.psr(m["sr"], T, m["skew"], m["kurt"], 0.0) > 0.95
        dsr += BV.deflated_sharpe(m["sr"], T, N, srs.var(ddof=1), m["skew"], m["kurt"])["dsr"] > 0.95
    assert raw / R > 0.9  # without deflation the best-of-100 null strategy looks "significant" almost always
    assert dsr / R < 0.12  # deflated: rejection rate close to nominal 5% (measured value is asserted loosely)


def test_pbo_noise_vs_edge():
    rng = np.random.default_rng(1)
    T, N = 1600, 60
    noise = [BV.pbo_cscv(rng.standard_normal((T, N)), 12)["pbo"] for _ in range(80)]
    assert np.mean(noise) > 0.5 - 4 * np.std(noise, ddof=1) / np.sqrt(
        80
    )  # pure noise: PBO about 0.5 or higher (CSCV is biased upward for noise: IS/OOS sums are anti-correlated)
    M = rng.standard_normal((T, N))
    M[:, 0] += 0.15  # known edge: daily SR 0.15 (annualised ~2.4), sd 1; ~4 se of the half-sample Sharpe
    edge = BV.pbo_cscv(M, 12)
    assert edge["pbo"] < 0.1
    assert edge["n_combos"] == comb(12, 6)


def test_min_track_record_consistency():
    for sr, skew, kurt in [(0.1, 0.0, 3.0), (0.05, -0.8, 9.0)]:
        n = BV.min_track_record_length(sr, 0.0, skew, kurt, 0.05)
        assert BV.psr(sr, n, skew, kurt, 0.0) == pytest.approx(0.95, abs=1e-12)  # PSR reaches 1-alpha exactly at MinTRL
    assert BV.min_track_record_length(0.0, 0.0) == np.inf
    assert BV.min_track_record_length(0.1, 0.0, 0.0, 3.0) > BV.min_track_record_length(0.2, 0.0, 0.0, 3.0)


def test_stationary_bootstrap_blocks_and_coverage():
    rng = np.random.default_rng(2)
    idx = BV.stationary_bootstrap_indices(2000, 50, 10.0, rng)
    runs = (np.diff(idx, axis=1) % 2000 != 1).mean()  # a "break" is a non-consecutive step
    assert (
        abs(runs - 0.1) < 0.01
    )  # break probability = 1/mean_block (jumps to a random start can be consecutive w.p. 1/T)
    # coverage of a 95% Sharpe CI on AR(1) data with known SR
    R, T, phi, mu = 150, 500, 0.2, 0.05
    true = mu / (1 / np.sqrt(1 - phi**2))
    cov = 0
    for r in range(R):
        e = rng.standard_normal(T + 100)
        x = np.zeros(T + 100)
        for t in range(1, T + 100):
            x[t] = phi * x[t - 1] + e[t]
        ci = BV.bootstrap_sharpe_ci(x[100:] + mu, B=400, seed=r)
        cov += ci["lo"] <= true <= ci["hi"]
    se = np.sqrt(0.95 * 0.05 / R)
    assert cov / R > 0.95 - 4 * se - 0.02  # slight under-coverage is expected (bootstrap percentile CI, T=500)


# ------------------------------------------------------------------------------------------------ EVT
def test_gpd_mle_recovery_matches_scipy_and_coverage():
    rng = np.random.default_rng(4)
    xi0, b0, n, R = 0.25, 1.5, 800, 300
    est, cover = [], 0
    for _ in range(R):
        y = stats.genpareto.rvs(c=xi0, scale=b0, size=n, random_state=rng)
        g = evt.fit_gpd(y)
        est.append((g["xi"], g["beta"]))
        cover += abs(g["xi"] - xi0) < 1.96 * g["se_xi"]
    est = np.array(est)
    se_mc = est.std(0, ddof=1) / np.sqrt(R)
    assert abs(est[:, 0].mean() - xi0) < 4 * se_mc[0] + 0.005  # small-sample bias of MLE is O(1/n)
    assert abs(est[:, 1].mean() - b0) < 4 * se_mc[1] + 0.01
    assert abs(cover / R - 0.95) < 4 * np.sqrt(0.95 * 0.05 / R) + 0.01
    # asymptotic sd of xi_hat is (1+xi)/sqrt(n)
    assert est[:, 0].std(ddof=1) == pytest.approx((1 + xi0) / np.sqrt(n), rel=0.15)
    y = stats.genpareto.rvs(c=xi0, scale=b0, size=2000, random_state=rng)
    g = evt.fit_gpd(y)
    c, _, s = stats.genpareto.fit(y, floc=0)  # independent implementation
    assert g["xi"] == pytest.approx(c, abs=2e-3) and g["beta"] == pytest.approx(s, rel=5e-3)


def test_pot_var_es_on_student_t_and_return_level_coverage():
    rng = np.random.default_rng(6)
    nu, n, p = 4, 5000, 0.005
    q = stats.t.ppf(1 - p, nu)
    es_true = stats.t.pdf(q, nu) / p * (nu + q**2) / (nu - 1)
    v, e, xis, cover = [], [], [], 0
    R = 150
    for _ in range(R):
        x = rng.standard_t(nu, n)
        f = evt.fit_pot(x, quantile=0.95)
        v.append(f.var(p))
        e.append(f.es(p))
        xis.append(f.xi)
        lo, hi = f.var_ci(p)
        cover += lo <= q <= hi
    # xi = 1/nu = 0.25, but the t density is only slowly GPD-like: measured mean xi_hat is ~0.18 at n=5000 and ~0.19 at n=50000
    # (second-order bias, negative), so the tolerance is the measured bias plus margin, not a sampling-error band.
    assert abs(np.mean(xis) - 1 / nu) < 0.09
    assert abs(np.mean(v) / q - 1) < 0.04
    assert abs(np.mean(e) / es_true - 1) < 0.06
    assert cover / R > 0.85  # delta-method 95% CI under t(4) (GPD only approximate at the threshold)
    f = evt.fit_pot(rng.standard_t(nu, n), quantile=0.95)
    assert f.return_level(1 / p) == pytest.approx(f.var(p))
    assert f.es(p) > f.var(p)


def test_gpd_tail_exact_coverage_and_es_formula():
    rng = np.random.default_rng(9)
    zeta, u, xi, beta, n, p = 0.1, 2.0, 0.2, 0.7, 4000, 0.01
    true_var = u + beta / xi * ((p / zeta) ** (-xi) - 1)
    # ES formula check by numerical integration of the tail
    tail = lambda x: zeta * (1 + xi * (x - u) / beta) ** (-1 / xi)  # noqa: E731
    es_num = true_var + integrate.quad(tail, true_var, np.inf)[0] / p
    f0 = evt.PotFit(u, 1000, 100, xi, beta, 0, 0, 0)
    assert f0.var(p) == pytest.approx(true_var) and f0.es(p) == pytest.approx(es_num, rel=1e-6)
    cover, R = 0, 200
    for _ in range(R):
        exceed = rng.random(n) < zeta
        x = np.where(exceed, u + stats.genpareto.rvs(c=xi, scale=beta, size=n, random_state=rng), rng.uniform(0, u, n))
        lo, hi = evt.fit_pot(x, threshold=u).var_ci(p)
        cover += lo <= true_var <= hi
    assert abs(cover / R - 0.95) < 4 * np.sqrt(0.95 * 0.05 / R) + 0.02


def test_hill_estimator_pareto():
    rng = np.random.default_rng(7)
    a, n, k, R = 3.0, 20000, 500, 200
    est = np.array([evt.hill_estimator(rng.pareto(a, n) + 1.0, k) for _ in range(R)])
    assert abs(est[:, 0].mean() - 1 / a) < 4 * est[:, 0].std(ddof=1) / np.sqrt(R) + 0.003
    assert est[:, 1].mean() == pytest.approx(
        est[:, 0].std(ddof=1), rel=0.15
    )  # reported SE xi/sqrt(k) matches sampling sd


def test_mean_excess_linear_for_gpd():
    rng = np.random.default_rng(1)
    xi, beta = 0.3, 1.0
    x = stats.genpareto.rvs(c=xi, scale=beta, size=200000, random_state=rng)
    me = evt.mean_excess(x, thresholds=np.array([0.5, 1.0, 2.0, 4.0]))
    th = np.array(me["u"])
    np.testing.assert_allclose(me["e"], (beta + xi * th) / (1 - xi), rtol=0.05)  # e(u) = (beta + xi u)/(1-xi)


# ------------------------------------------------------------------------------------------------ VaR / ES
def test_garch_filter_recovers_parameters_and_one_step_variance():
    rng = np.random.default_rng(3)
    true = dict(mu=0.0003, omega=2e-6, alpha=0.08, beta=0.90)
    est = []
    for _ in range(25):
        r = V.simulate_garch(4000, rng=rng, **true)
        est.append(list(V.Garch11().fit(r).params().values()))
    est = np.array(est)
    m, se = est.mean(0), est.std(0, ddof=1) / np.sqrt(len(est))
    for i, k in enumerate(["mu", "omega", "alpha", "beta"]):
        assert abs(m[i] - true[k]) < 4 * se[i] + 0.1 * abs(true[k]) * (k == "omega"), (
            k,
            m[i],
        )  # QML omega is biased up in short samples
    g = V.Garch11()
    g.mu, g.omega, g.alpha, g.beta = 0.0, 1e-6, 0.1, 0.8
    r = np.array([0.01, -0.02, 0.005])
    s2 = g.sigma2(r, s20=1e-4)
    assert s2[0] == 1e-4
    assert s2[1] == pytest.approx(1e-6 + 0.1 * 0.01**2 + 0.8 * 1e-4)
    assert s2[2] == pytest.approx(1e-6 + 0.1 * 0.02**2 + 0.8 * s2[1])


def test_parametric_var_es_closed_forms():
    v, e = V.normal_var_es(0.0, 1.0, 0.025)
    assert v == pytest.approx(1.959964, abs=1e-6) and e == pytest.approx(2.337803, abs=1e-5)  # standard table values
    x = stats.t.rvs(5, size=2_000_000, random_state=0)
    vt, et = V.t_var_es(5, 0.0, 1.0, 0.01)
    assert vt == pytest.approx(np.quantile(x, 0.99), rel=0.01)
    assert et == pytest.approx(x[x >= vt].mean(), rel=0.01)
    vh, eh = V.hist_var_es(x, 0.01)
    assert vh == pytest.approx(vt, rel=0.01) and eh == pytest.approx(et, rel=0.015)


def test_kupiec_christoffersen_sizes_and_power():
    rng = np.random.default_rng(10)
    R, n, p = 4000, 1000, 0.05
    k_rej = i_rej = cc_rej = 0
    for _ in range(R):
        h = rng.random(n) < p
        k_rej += V.kupiec_pof(h, p)["pvalue"] < 0.05
        i_rej += V.christoffersen_ind(h)["pvalue"] < 0.05
        cc_rej += V.christoffersen_cc(h, p)["pvalue"] < 0.05
    se = np.sqrt(0.05 * 0.95 / R)
    for rej in (k_rej, cc_rej):
        assert abs(rej / R - 0.05) < 4 * se + 0.012  # chi2 approximation + discreteness
    # Christoffersen independence LR is oversized here (measured 0.08): ~2.5 expected (hit,hit) transitions, far from asymptotic
    assert 0.05 < i_rej / R < 0.10
    # power: wrong violation rate; clustered violations with the correct unconditional rate
    pk = np.mean([V.kupiec_pof(rng.random(n) < 0.08, p)["pvalue"] < 0.05 for _ in range(500)])
    assert pk > 0.85
    pi_, pc = [], []
    for _ in range(500):
        h = np.zeros(n, dtype=bool)
        for t in range(1, n):  # Markov chain: P(hit|prev hit)=0.3, stationary rate = 0.05 -> P(hit|no hit)=0.0368
            h[t] = rng.random() < (0.3 if h[t - 1] else 0.05 * 0.7 / 0.95)
        pi_.append(V.christoffersen_ind(h)["pvalue"] < 0.05)
        pc.append(V.kupiec_pof(h, p)["pvalue"] < 0.05)
    assert np.mean(pi_) > 0.9 and np.mean(pc) < 0.15  # independence test sees it, unconditional coverage test does not


def _t_forecasts(nu, p, T):
    q = stats.t.ppf(1 - p, nu)
    es = stats.t.pdf(q, nu) / p * (nu + q**2) / (nu - 1)
    sc = np.sqrt((nu - 2) / nu)  # unit-variance t
    return V.Forecasts(
        "t", p, np.arange(T), np.full(T, sc * q), np.full(T, sc * es), lambda k, u: sc * stats.t.ppf(u, nu)
    ), sc


def test_z2_size_and_power():
    rng = np.random.default_rng(12)
    nu, p, T, R = 4, 0.05, 400, 120
    fc, sc = _t_forecasts(nu, p, T)
    rej_true = 0
    for r in range(R):
        L = sc * rng.standard_t(nu, T)
        rej_true += V.z2_pvalue_mc(fc, 400, seed=r, losses=L)["pvalue"] < 0.05
    se = np.sqrt(0.05 * 0.95 / R)
    assert rej_true / R < 0.05 + 4 * se + 0.02  # size under the correct (VaR, ES) forecasts
    # power: unit-variance normal forecasts at p=1% against t(3) data (true tail much fatter)
    p2, T2 = 0.01, 1000
    vn, en = V.normal_var_es(0, 1, p2)
    fn = V.Forecasts("normal", p2, np.arange(T2), np.full(T2, vn), np.full(T2, en), lambda k, u: stats.norm.ppf(u))
    sc3 = np.sqrt(1 / 3)
    rej = np.mean(
        [V.z2_pvalue_mc(fn, 400, seed=r, losses=sc3 * rng.standard_t(3, T2))["pvalue"] < 0.05 for r in range(60)]
    )
    assert rej > 0.5


# ------------------------------------------------------------------------------------------------ copulas
def test_copula_parameter_recovery():
    rng = np.random.default_rng(13)
    n, R = 3000, 12
    g = [C.fit_gaussian(C.simulate("gaussian", n, rng, rho=0.6)).params["rho"] for _ in range(R)]
    assert abs(np.mean(g) - 0.6) < 4 * np.std(g, ddof=1) / np.sqrt(R) + 0.002
    cl = [C.fit_clayton(C.simulate("clayton", n, rng, theta=1.5)).params["theta"] for _ in range(R)]
    assert abs(np.mean(cl) - 1.5) < 4 * np.std(cl, ddof=1) / np.sqrt(R) + 0.01
    tf = [C.fit_t(C.simulate("t", n, rng, rho=0.5, nu=5.0)).params for _ in range(R)]
    rh, nu = np.array([t["rho"] for t in tf]), np.array([t["nu"] for t in tf])
    assert abs(rh.mean() - 0.5) < 4 * rh.std(ddof=1) / np.sqrt(R) + 0.005
    assert (
        abs(nu.mean() - 5.0) < 4 * nu.std(ddof=1) / np.sqrt(R) + 0.3
    )  # t-copula nu MLE is slightly upward biased/noisy


def test_tail_dependence_formulas():
    th = 2.0
    q = 1e-9
    assert (2 * q**-th - 1) ** (-1 / th) / q == pytest.approx(C.tail_dependence("clayton", theta=th)[0], rel=1e-6)
    rho, nu = 0.5, 4.0
    mv = stats.multivariate_t(loc=[0, 0], shape=[[1, rho], [rho, 1]], df=nu)
    del mv
    qq = 1e-6  # C(q,q)/q by 1-D integration of the conditional t_{nu+1} law (measured: 1.3% off the limit at q=1e-4; unstable below ~1e-10)
    a = stats.t.ppf(qq, nu)
    cond = lambda x: (
        stats.t.pdf(x, nu) * stats.t.cdf((a - rho * x) / np.sqrt((nu + x * x) * (1 - rho**2) / (nu + 1)), nu + 1)
    )  # noqa: E731
    cqq = integrate.quad(cond, -np.inf, a, limit=400)[0]
    assert cqq / qq == pytest.approx(C.tail_dependence("t", rho=rho, nu=nu)[0], rel=0.03)
    assert C.tail_dependence("gaussian", rho=0.9) == (0.0, 0.0)
    # simulation reproduces model tail curve and Kendall's tau of Clayton
    u = C.simulate("clayton", 400000, np.random.default_rng(1), theta=th)
    assert stats.kendalltau(u[:20000, 0], u[:20000, 1])[0] == pytest.approx(th / (th + 2), abs=0.02)
    emp = C.empirical_tail_dependence(u, [0.01])["lower"][0]
    assert emp == pytest.approx((2 * 0.01**-th - 1) ** (-1 / th) / 0.01, abs=4 * 0.0135)  # MC sd ~ sqrt(2800)/4000


@pytest.mark.slow
def test_lr_gaussian_vs_t_size_and_power():
    rng = np.random.default_rng(14)
    R, n = 80, 800
    size = np.mean(
        [C.lr_test_gaussian_vs_t(C.simulate("gaussian", n, rng, rho=0.5))["pvalue"] < 0.05 for _ in range(R)]
    )
    power = np.mean(
        [C.lr_test_gaussian_vs_t(C.simulate("t", n, rng, rho=0.5, nu=4.0))["pvalue"] < 0.05 for _ in range(R)]
    )
    assert size < 0.05 + 4 * np.sqrt(0.05 * 0.95 / R) + 0.03  # approximate boundary null distribution: allow slack
    assert power > 0.9
    # misspecification: AIC prefers Clayton on Clayton data, Gaussian on Gaussian data
    best = [
        min(f, key=lambda k: f[k].aic)
        for f in (C.compare_fits(C.simulate("clayton", 2000, rng, theta=2.0))["fits"] for _ in range(5))
    ]
    assert best.count("clayton") >= 4
