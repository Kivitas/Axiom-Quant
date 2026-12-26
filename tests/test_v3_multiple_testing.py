"""Tests for the multiple-testing and Sharpe-inference modules. All data are SIMULATED with known truth."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

from axiom.backtest import multiple_testing as MT
from axiom.backtest import sharpe_inference as SI
from axiom.backtest import validation as BV


def _panel(seed, T=500, K=8, rho=0.0, mu=0.0):
    e = np.random.default_rng(seed).standard_normal((T + 100, K))
    return signal.lfilter([1.0], [1.0, -rho], e, axis=0)[100:] + mu


# ------------------------------------------------------------------------------------------------ bootstrap core
@pytest.mark.parametrize("b", [1.0, 4.0, 50.0])
def test_block_sums_equal_explicit_resampling(b, monkeypatch):
    """The prefix-sum shortcut gives the means and block standard errors of the resamples it claims, in any chunking."""
    X = _panel(0, T=50, K=3)
    Z = X - X.mean(0)
    B = 40
    idx = BV.stationary_bootstrap_indices(50, B, b, np.random.default_rng(3))
    M, V = MT._bootstrap(Z, B, b, 3, True)
    np.testing.assert_allclose(M, Z[idx].mean(1) * np.sqrt(50), atol=1e-12)
    for r in range(B):
        cuts = np.flatnonzero(np.diff(idx[r]) % 50 != 1) + 1
        res = Z[idx[r]] - Z[idx[r]].mean(0)
        want = sum(part.sum(0) ** 2 for part in np.split(res, cuts)) / 50
        np.testing.assert_allclose(V[r], want, atol=1e-12)
    monkeypatch.setattr(MT, "_SUM_BUDGET", 1)  # one column at a time: same draws, same answer
    M1, V1 = MT._bootstrap(Z, B, b, 3, True)
    np.testing.assert_allclose(M1, M, atol=1e-13)
    np.testing.assert_allclose(V1, V, atol=1e-13)


def test_index_chunks_cover_every_replication(monkeypatch):
    Z = _panel(1, T=60, K=2)
    Z -= Z.mean(0)
    monkeypatch.setattr(MT, "_INDEX_BUDGET", 60 * 7)
    M, _ = MT._bootstrap(Z, 50, 4.0, 0, True)
    assert len(np.unique(M[:, 0])) == 50 and np.isfinite(M).all()


def test_long_run_variance_is_the_bootstrap_variance():
    Z = _panel(2, T=80, K=2, rho=0.5)
    Z -= Z.mean(0)
    B = 40_000
    M, _ = MT._bootstrap(Z, B, 5.0, 0, False)
    # relative Monte Carlo sd of a variance is sqrt(2/B) = 0.7%; allow 5 sd
    np.testing.assert_allclose(M.var(0), MT._long_run_variance(Z, 5.0), rtol=5 * np.sqrt(2 / B))
    np.testing.assert_allclose(MT._long_run_variance(Z, 1.0), Z.var(0), rtol=1e-12)


# ------------------------------------------------------------------------------------------------ against arch
@pytest.mark.parametrize("studentize", [True, False])
def test_spa_agrees_with_arch(studentize):
    boot = pytest.importorskip("arch.bootstrap")
    T, K = 1500, 12
    for seed in range(3):
        bench = _panel(100 + seed, T, 1)[:, 0] * 0.3
        X = _panel(seed, T, K, rho=0.1) * np.linspace(0.5, 2, K) + np.linspace(-0.15, 0.07, K) + bench[:, None]
        ours = MT.spa_test(X, bench, B=4000, mean_block=8, seed=seed, studentize=studentize)
        ref = boot.SPA(-bench, -X, block_size=8, reps=1000, studentize=studentize, seed=seed)
        ref.compute()
        p = np.array([ours["p_lower"], ours["p_consistent"], ours["p_upper"]])
        q = ref.pvalues.to_numpy()
        # 4 Monte Carlo sd plus 0.02 for the different studentization of a resample
        assert (np.abs(p - q) <= 4 * np.sqrt(q * (1 - q) * (1 / 4000 + 1 / 1000)) + 0.02).all(), (p, q)
        d = X - bench[:, None]
        stat = d.mean(0) * np.sqrt(T)
        if studentize:
            stat = stat / np.sqrt(MT._long_run_variance(d - d.mean(0), 8.0))
        assert ours["statistic"] == pytest.approx(stat.max(), rel=1e-10)
        assert ours["best"] == stat.argmax()


def test_step_m_agrees_with_arch_on_clear_cases():
    boot = pytest.importorskip("arch.bootstrap")
    T, K = 1000, 10
    mu = np.zeros(K)
    mu[[2, 5]] = 0.3, 0.2  # t-statistics near 9 and 6
    X = _panel(4, T, K, mu=mu)
    X[:, 7] -= X[:, 7].mean()
    ours = MT.step_m(X, B=1000, mean_block=5)
    ref = boot.StepM(np.zeros(T), -X, size=0.05, block_size=5, reps=1000, seed=0)
    ref.compute()
    assert {2, 5} <= set(ours["superior"])
    assert ours["superior"] == ref.superior_models


# ------------------------------------------------------------------------------------------------ size, power, structure
def test_size_under_the_null():
    """Least-favourable null (all means zero): rejection at 5% stays below 5% plus 3 Monte Carlo sd, for all procedures."""
    n, T, K = 300, 250, 10
    hit = np.zeros(3)
    for i in range(n):
        X = _panel(1000 + i, T, K, rho=0.1)
        hit[0] += MT.spa_test(X, B=199, seed=i)["p_consistent"] <= 0.05
        hit[1] += MT.reality_check(X, B=199, seed=i)["p_value"] <= 0.05
        hit[2] += bool(MT.step_m(X, B=199, seed=i)["superior"])
    assert (hit / n <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / n)).all(), hit / n
    assert (hit / n >= 0.005).all(), hit / n  # not vacuous


def test_step_m_controls_fwer_when_some_models_are_good():
    n, K = 300, 10
    mu = np.r_[np.full(3, 0.4), np.zeros(K - 3)]
    false = found = 0
    for i in range(n):
        s = MT.step_m(_panel(5000 + i, 250, K, mu=mu), B=199, seed=i)["superior"]
        false += any(k >= 3 for k in s)
        found += sum(k < 3 for k in s)
    assert false / n <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / n)
    assert found / (3 * n) > 0.95


def test_hansen_ordering_and_gain_over_reality_check():
    """Poor, volatile models wreck the Reality Check but not the studentized consistent test."""
    X = np.random.default_rng(0).standard_normal((500, 21))
    X[:, 0] += 0.2
    X[:, 1:] = 10 * X[:, 1:] - 5.0
    s, r = MT.spa_test(X), MT.reality_check(X)
    assert s["p_lower"] <= s["p_consistent"] <= s["p_upper"]
    assert s["best"] == 0 and s["p_consistent"] < 0.01
    assert r["p_value"] == r["p_upper"] > 0.3
    assert set(s) | {"p_value"} == set(r)


def test_step_m_rounds_and_adjusted_pvalues_are_equivalent():
    multi = 0
    for seed in range(30):
        X = _panel(seed, 300, 12, mu=np.linspace(-0.1, 0.3, 12))
        for alpha in (0.05, 0.2):
            out = MT.step_m(X, alpha=alpha, B=299, seed=seed)
            assert out["superior"] == list(np.flatnonzero(out["p_adjusted"] <= alpha))
            assert out["rounds"] == len(out["critical_values"])
            assert (np.diff(out["critical_values"]) <= 0).all()
            multi += out["rounds"] > 2
    assert multi > 0  # stepping down found more at least once
    single = MT.spa_test(X, B=299, seed=seed)
    assert out["p_adjusted"].min() == single["p_upper"]


def test_pvalues_are_never_zero_and_runs_are_reproducible():
    X = _panel(3, mu=5.0)
    out = MT.spa_test(X, B=99)
    assert out["p_lower"] == out["p_upper"] == 1 / 100
    assert out == MT.spa_test(X, B=99)
    assert MT.step_m(X, B=99)["superior"] == list(range(8))  # every model rejected: loop ends


def test_scale_invariance():
    X = _panel(6, mu=0.05)
    a = MT.spa_test(X, B=199)
    for c in (1e-170, 1e170):
        b = MT.spa_test(X * c, B=199)
        assert b["p_consistent"] == a["p_consistent"] and b["statistic"] == pytest.approx(a["statistic"])


# ------------------------------------------------------------------------------------------------ degenerate panels
def test_constant_columns_are_excluded_and_reported():
    X = _panel(7, mu=0.3)
    bench = np.random.default_rng(1).normal(0, 0.01, 500)
    Y = np.column_stack([bench, X[:, 0], bench + 0.1, X[:, 1:]])  # columns 0 and 2 differ from the benchmark by a constant
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s, m = MT.spa_test(Y, bench, B=199), MT.step_m(Y, bench, B=199)
    assert s["excluded"] == m["excluded"] == [0, 2]
    assert s["n_models"] == 8
    assert m["superior"] == m["tested"] == [1, *range(3, 10)]
    alone = MT.spa_test(X, bench, B=199)
    assert s["p_consistent"] == alone["p_consistent"] and s["best"] == [1, *range(3, 10)][alone["best"]]
    with pytest.raises(ValueError, match="zero variance"):
        MT.spa_test(np.zeros((100, 2)))


def test_all_losing_panel_gives_p_one_and_no_discovery():
    X = _panel(8, mu=-1.0)
    s = MT.spa_test(X, B=199)
    assert (s["statistic"], s["p_lower"], s["p_consistent"], s["p_upper"]) == (0.0, 1.0, 1.0, 1.0)
    assert MT.reality_check(X, B=199)["p_value"] == 1.0
    m = MT.step_m(X, B=199, alpha=0.5)
    assert m["superior"] == [] and (m["p_adjusted"] == 1).all()


def test_column_active_in_one_period_is_no_discovery():
    X = _panel(9)
    X[:, 0] = 0.0
    X[17, 0] = 1.0
    m = MT.step_m(X, B=499)
    assert np.isfinite(m["p_adjusted"]).all() and 0 not in m["superior"]


def test_bad_input_is_refused():
    X = pd.DataFrame(_panel(0), columns=list("abcdefgh"))
    bad = X.copy()
    bad.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match=r"column\(s\) 2 \('c'\)"):
        MT.spa_test(bad)
    with pytest.raises(ValueError, match="benchmark has NaN"):
        MT.spa_test(X, np.full(500, np.inf))
    with pytest.raises(ValueError, match="length 500"):
        MT.spa_test(X, np.zeros(499))
    with pytest.raises(ValueError, match="indexes"):
        MT.spa_test(X, pd.Series(np.zeros(500), index=range(1, 501)))
    with pytest.raises(ValueError, match="mean_block"):
        MT.spa_test(X, mean_block=0.5)
    with pytest.raises(ValueError, match="too small"):
        MT.step_m(X, B=10)
    with pytest.raises(ValueError, match="observations"):
        MT.spa_test(X.iloc[:5])


# ------------------------------------------------------------------------------------------------ p-value adjustment
@pytest.mark.parametrize("method, name", [("holm", "holm"), ("bh", "fdr_bh"), ("by", "fdr_by")])
def test_adjustments_match_statsmodels(method, name):
    sm = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).beta(0.4, 2, 40)
    p[3] = p[4]
    np.testing.assert_allclose(MT.adjust_pvalues(p, method), sm.multipletests(p, method=name)[1], rtol=1e-12)


def test_adjustment_hand_example_and_edges():
    np.testing.assert_allclose(MT.adjust_pvalues([0.04, 0.01, 0.03], "holm"), [0.06, 0.03, 0.06])
    np.testing.assert_allclose(MT.adjust_pvalues([0.04, 0.01, 0.03], "bh"), [0.04, 0.03, 0.04])
    assert len(MT.adjust_pvalues([], "by")) == 0
    for bad in ([0.1, np.nan], [1.2], [-0.1], [[0.1]]):
        with pytest.raises(ValueError):
            MT.adjust_pvalues(bad, "bh")
    with pytest.raises(ValueError, match="method"):
        MT.adjust_pvalues([0.1], "sidak")


# ------------------------------------------------------------------------------------------------ Sharpe inference
def test_published_reference_values():
    sr, g3, g4 = 0.036 / 0.079, -2.448, 10.164
    assert np.sqrt(SI.sharpe_variance(sr, 24, g3, g4)) == pytest.approx(0.329, abs=5e-4)
    assert np.sqrt(SI.sharpe_variance(sr, 24)) == pytest.approx(0.214, abs=5e-4)
    assert SI.min_track_record(sr, 0.0, g3, g4) == pytest.approx(13.029, abs=5e-4)
    # the research note calls 0.315 the power; it is the type II error, 1 - power
    assert 1 - SI.sharpe_power(0.5, 24, 0.0, g3, g4) == pytest.approx(0.315, abs=5e-4)


@pytest.mark.parametrize("skewed", [False, True])
@pytest.mark.parametrize("rho", [-0.3, 0.0, 0.5])
def test_ar1_standard_error_against_simulation(skewed, rho):
    T, R = 500, 8000
    rng = np.random.default_rng(int(10 * rho) + 50 + skewed)
    e = 1.0 - rng.exponential(size=(T + 60, R)) if skewed else rng.standard_normal((T + 60, R))
    z = signal.lfilter([np.sqrt(1 - rho**2)], [1.0, -rho], e, axis=0)[60:]
    # moments of the returns from those of the innovations (skewness -2, kurtosis 9)
    g3 = (-2.0 if skewed else 0.0) * (1 - rho**2) ** 1.5 / (1 - rho**3)
    g4 = 3.0 + (6.0 if skewed else 0.0) * (1 - rho**2) ** 2 / (1 - rho**4)
    for sr in (0.0, 0.3, 1.0):
        se = ((z.mean(0) + sr) / z.std(0, ddof=1)).std()
        # Monte Carlo sd of a standard error is about 0.8%; 4 sd plus 2% for the terms of higher order in 1/T
        assert se == pytest.approx(np.sqrt(SI.sharpe_variance(sr, T, g3, g4, rho)), rel=0.052)


def test_ignoring_autocorrelation_is_oversized_and_the_correction_fixes_it():
    x = _panel(11, 500, 800, rho=0.4)
    p = np.array([[SI.sharpe_inference(c, rho=r)["p_value"] for r in (None, 0.0)] for c in x.T])
    corrected, naive = (p <= 0.05).mean(0)
    assert corrected == pytest.approx(0.05, abs=0.01 + 3 * np.sqrt(0.05 * 0.95 / 800))
    assert naive > 0.10


@pytest.mark.parametrize("power", [0.3, 0.5, 0.8, 0.95])
@pytest.mark.parametrize("sr_star, skew, kurt, rho", [(0.0, 0.0, 3.0, 0.0), (0.1, -2.4, 10.2, 0.2), (-0.1, 1.0, 5.0, -0.3)])
def test_min_detectable_sharpe_solves_the_power_equation(power, sr_star, skew, kurt, rho):
    shape = (skew, kurt, rho, 0.05)
    s = SI.min_detectable_sharpe(120, sr_star, *shape, power)
    assert s > sr_star
    assert SI.sharpe_power(s, 120, sr_star, *shape) == pytest.approx(power, abs=1e-9)
    grid = np.linspace(sr_star, s, 50)[:-1]
    assert all(SI.sharpe_power(g, 120, sr_star, *shape) < power for g in grid)  # smallest solution


def test_min_detectable_sharpe_can_be_infinite():
    assert SI.min_detectable_sharpe(10, kurt=80.0, power=0.99) == np.inf
    assert max(SI.sharpe_power(s, 10, kurt=80.0) for s in np.logspace(-2, 4, 200)) < 0.99


def test_sharpe_inference_is_consistent_with_its_parts():
    x = np.random.default_rng(5).normal(0.02, 0.1, 400)
    out = SI.sharpe_inference(x, sr_star=0.05)
    m = BV.sharpe_moments(x)
    assert out["sr"] == pytest.approx(m["sr"]) and out["kurt"] == pytest.approx(m["kurt"])
    assert out["psr"] + out["p_value"] == pytest.approx(1.0)
    # with min_trl observations and the same estimate, the test sits exactly at alpha
    at = SI.sharpe_variance(0.05, out["min_trl"], out["skew"], out["kurt"], out["rho"])
    assert stats.norm.sf((out["sr"] - 0.05) / np.sqrt(at)) == pytest.approx(0.05)
    assert SI.sharpe_inference(x * 1e-170)["psr"] == pytest.approx(SI.sharpe_inference(x)["psr"])
    assert SI.sharpe_inference(-np.abs(x))["min_trl"] == np.inf


def test_sharpe_inference_refuses_bad_input():
    x = np.random.default_rng(0).normal(size=50)
    for bad, msg in [(np.full(50, 0.1), "zero variance"), (np.r_[x, np.nan], "NaN"), (x[:5], "at least 10")]:
        with pytest.raises(ValueError, match=msg):
            SI.sharpe_inference(bad)
    for kw in ({"rho": 1.0}, {"alpha": 0.0}, {"power": 0.01}, {"sr_star": np.nan}):
        with pytest.raises(ValueError):
            SI.sharpe_inference(x, **kw)
