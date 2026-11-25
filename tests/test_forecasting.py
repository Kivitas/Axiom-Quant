"""Tests for axiom.forecasting: baselines, scores, DM, conformal, synthetic truth, TimesFM wrapper contract.

All statistical tests are seeded; tolerances are standard errors or bounds derived from theory/measurement (see comments).
Nothing needs the network. The TimesFM tests need the weights in the local cache and are skipped otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from axiom.forecasting import baselines as B
from axiom.forecasting import conformal as C
from axiom.forecasting import evaluation as E
from axiom.forecasting import synthetic as S
from axiom.forecasting.baselines import LEVELS

Z = stats.norm.ppf(LEVELS)


# ------------------------------------------------------------------------------------------------ baselines
def test_common_output_object_and_median_is_point():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.standard_normal(200))
    models = [
        B.Naive(),
        B.NaiveEmpQ(),
        B.SeasonalNaive(12),
        B.Drift(),
        B.EmpiricalIID(),
        B.AR(),
        B.ETS(),
        B.ARIMA((1, 1, 1)),
    ]
    for m in models:
        f = m.forecast(y, 7)
        assert getattr(m, "n_fallback", 0) == 0, m.name  # statsmodels fits must really run on ordinary data
        assert f.point.shape == (7,) and f.quantiles.shape == (7, 9), m.name
        assert np.all(np.diff(f.quantiles, axis=1) >= 0), m.name
        assert np.allclose(f.point, f.quantiles[:, 4], atol=1e-6 * (1 + np.abs(f.point).max())), m.name


def test_nan_history_is_refused_not_filled():
    y = np.arange(50.0)
    y[10] = np.nan
    with pytest.raises(ValueError):
        B.Naive().forecast(y, 3)


def test_naive_known_answer():
    y = np.array([0.0, 1.0, 3.0, 2.0, 4.0, 3.0])  # diffs 1,2,-1,2,-1  -> sd(ddof=1)
    f = B.Naive().forecast(y, 4)
    s = np.std(np.diff(y), ddof=1)
    np.testing.assert_allclose(f.point, 3.0)
    np.testing.assert_allclose(f.quantiles, 3.0 + s * np.sqrt(np.arange(1, 5))[:, None] * Z[None, :])


def test_seasonal_naive_and_drift_known_answer():
    y = np.tile([1.0, 5.0, 2.0, 8.0], 6) + np.linspace(0, 0.0, 24)
    f = B.SeasonalNaive(4).forecast(y, 6)
    np.testing.assert_allclose(f.point, [1, 5, 2, 8, 1, 5])
    lin = 2.0 + 0.5 * np.arange(40)
    d = B.Drift().forecast(lin, 5)
    np.testing.assert_allclose(d.point, lin[-1] + 0.5 * np.arange(1, 6))


def test_naive_empq_matches_scaled_empirical_quantiles():
    rng = np.random.default_rng(1)
    y = np.cumsum(rng.standard_t(4, 300))
    f = B.NaiveEmpQ().forecast(y, 9)
    e = np.diff(y) - np.median(np.diff(y))
    expect = y[-1] + 3.0 * np.quantile(e, LEVELS)  # h = 9 -> sqrt = 3
    np.testing.assert_allclose(f.quantiles[8], expect)
    assert f.point[0] == y[-1]


def test_ar_aic_recovers_order_and_theoretical_sd():
    rng = np.random.default_rng(2)
    n = 4000
    e = rng.standard_normal(n + 100)
    y = np.zeros(n + 100)
    for t in range(2, n + 100):
        y[t] = 0.5 * y[t - 1] - 0.3 * y[t - 2] + e[t]
    y = y[100:]
    m = B.AR(pmax=6)
    f = m.forecast(y, 5)
    assert f.meta["order"] in (2, 3)  # AIC may overfit by one lag with prob ~ 0.1; 2 is the truth
    # theory: psi_0=1, psi_1=phi1, psi_2=phi1^2+phi2 ...
    psi = [1.0, 0.5, 0.5**2 - 0.3, 0.5 * (0.5**2 - 0.3) - 0.3 * 0.5]
    sd_theory = np.sqrt(np.cumsum(np.square(psi)))
    np.testing.assert_allclose(f.quantiles[:4, 8] - f.point[:4], 1.2816 * sd_theory, rtol=0.06)


def test_ar_aic_on_white_noise_selects_small_order():
    rng = np.random.default_rng(3)
    orders = [B.AR(pmax=6).forecast(rng.standard_normal(600), 2).meta["order"] for _ in range(40)]
    assert np.mean(np.array(orders) <= 1) > 0.6  # AIC overfits sometimes; majority should be 0/1


def test_ets_and_arima_sd_match_statsmodels_intervals():
    import pandas as pd
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    rng = np.random.default_rng(21)
    y = np.cumsum(rng.standard_normal(300)) * 0.3 + rng.standard_normal(300)
    res = ETSModel(pd.Series(y), error="add", trend="add", damped_trend=True).fit(disp=False, maxiter=200)
    sf = res.get_prediction(start=300, end=304).summary_frame(alpha=0.2)
    f = B.ETS().forecast(y, 5)
    np.testing.assert_allclose(f.quantiles[:, 8], sf["pi_upper"].to_numpy(), rtol=1e-3)  # independent: statsmodels PI
    np.testing.assert_allclose(f.quantiles[:, 0], sf["pi_lower"].to_numpy(), rtol=1e-3)


def test_statsmodels_guards_fall_back_instead_of_crashing(monkeypatch):
    const = np.ones(60)  # degenerate: zero variance must not crash
    for m in (B.ETS(), B.ARIMA((1, 1, 1))):
        f = m.forecast(const, 5)
        assert f.quantiles.shape == (5, 9) and np.all(np.isfinite(f.quantiles))

    def boom(self, y, H):
        raise RuntimeError("optimizer failed")

    for cls in (B.ETS, B.ARIMA):
        monkeypatch.setattr(cls, "_fit_forecast", boom)
        m = cls()
        f = m.forecast(np.cumsum(np.random.default_rng(0).standard_normal(80)), 4)
        assert m.n_fallback == 1 and f.meta.get("fallback") and f.quantiles.shape == (4, 9)  # counted, not hidden

    def exploding(self, y, H):
        return np.full(H, 1e9), np.ones(H)

    monkeypatch.setattr(B.ETS, "_fit_forecast", exploding)
    m = B.ETS()
    m.forecast(np.cumsum(np.random.default_rng(1).standard_normal(80)), 3)
    assert m.n_fallback == 1  # absurd forecasts far outside the data range are rejected


def test_quantile_forecast_repairs_crossing_and_flags():
    q = np.array([[3.0, 2.0, 4, 5, 6, 7, 8, 9, 10]])
    f = B.QuantileForecast(np.array([6.0]), q)
    assert np.all(np.diff(f.quantiles) >= 0) and f.meta.get("crossing_repaired")
    with pytest.raises(ValueError):
        B.QuantileForecast(np.array([1.0]), np.full((1, 9), np.nan))


# ------------------------------------------------------------------------------------------------ scores
def test_pinball_hand_computed():
    # y=2, q=1 at tau=0.9 -> 0.9*1 ; y=0, q=1 at tau=0.9 -> (0.9-1)*(0-1)=0.1
    assert E.pinball_each(2.0, np.array([1.0]), np.array([0.9]))[0] == pytest.approx(0.9)
    assert E.pinball_each(0.0, np.array([1.0]), np.array([0.9]))[0] == pytest.approx(0.1)


def test_pinball_minimised_at_true_quantile_by_simulation():
    rng = np.random.default_rng(4)
    n = 400_000
    y = rng.standard_normal(n)
    for tau in (0.1, 0.5, 0.9):
        q0 = stats.norm.ppf(tau)
        base = E.pinball_each(y, np.full(n, q0)[:, None], np.array([tau]))[:, 0]
        for dq in (-0.25, 0.25):
            other = E.pinball_each(y, np.full(n, q0 + dq)[:, None], np.array([tau]))[:, 0]
            diff = other - base  # paired: expected value = int (F(q0+dq)-tau) ... >0
            assert diff.mean() > 4 * diff.std() / np.sqrt(n)  # > 4 standard errors above 0


def test_crps_approx_vs_exact_gaussian():
    rng = np.random.default_rng(5)
    y = rng.standard_normal(200_000)
    q = np.tile(Z, (len(y), 1))
    exact = E.gaussian_crps(y, 0.0, 1.0)
    for tails, lo, hi in (("ignore", -0.025, -0.005), ("extend", 0.03, 0.06)):
        # measured relative bias of the midpoint rule: ignore -1.5%, extend +4.7% (dropped / over-weighted tails)
        rel = E.crps_from_quantiles(y, q, tails=tails).mean() / exact.mean() - 1
        assert lo < rel < hi, (tails, rel)
    # exact-CRPS sanity: E CRPS(N(0,1), y~N(0,1)) = 1/sqrt(pi)
    assert exact.mean() == pytest.approx(1 / np.sqrt(np.pi), abs=4 * exact.std() / np.sqrt(len(y)))


def test_crps_ranks_models_like_exact_crps():
    rng = np.random.default_rng(6)
    y = rng.standard_normal(20000)
    sc = {}
    for s in (0.5, 1.0, 2.0):
        q = np.tile(s * Z, (len(y), 1))
        sc[s] = E.crps_from_quantiles(y, q).mean()
    assert sc[1.0] < sc[0.5] and sc[1.0] < sc[2.0]


def test_winkler_coverage_mase_hand_computed():
    y = np.array([0.0, 5.0, -3.0])
    lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    np.testing.assert_allclose(E.interval_coverage(y, lo, hi), [1, 0, 0])
    # width 2; y=5 -> +(2/0.2)*(5-1)=40 ; y=-3 -> +(10)*(2)=20
    np.testing.assert_allclose(E.winkler_score(y, lo, hi, 0.2), [2, 42, 22])
    assert E.mase([1, 2, 3], [1, 2, 5], np.array([0, 1, 3, 4.0])) == pytest.approx((2 / 3) / (4 / 3))


def test_pit_bins_calibrated_vs_overconfident():
    rng = np.random.default_rng(7)
    n = 20000
    y = rng.standard_normal(n)
    good = E.pit_bin_counts(y, np.tile(Z, (n, 1)))
    assert good.sum() == n and E.pit_chi2(good)[1] > 0.001
    assert np.abs(good / n - 0.1).max() < 4 * np.sqrt(0.1 * 0.9 / n)
    bad = E.pit_bin_counts(y, np.tile(0.5 * Z, (n, 1)))  # too narrow
    assert bad[0] / n > 0.2 and bad[-1] / n > 0.2 and E.pit_chi2(bad)[1] < 1e-6
    rel = E.quantile_reliability(y, np.tile(Z, (n, 1)))
    assert np.abs(rel - LEVELS).max() < 4 * np.sqrt(0.25 / n)


def test_dm_size_under_null_and_power():
    rng = np.random.default_rng(8)
    sims = 1500

    def size(n, h, harvey=True):
        rej = 0
        for _ in range(sims):
            d = np.convolve(rng.standard_normal(n + h - 1), np.ones(h), "valid")  # MA(h-1) differential
            rej += E.dm_test(d, np.zeros(n), h=h, harvey=harvey)["p"] < 0.05
        return rej / sims

    se = np.sqrt(0.05 * 0.95 / sims)
    assert abs(size(100, 1) - 0.05) < 3 * se
    # Measured (4000 sims): n=100,h=4 Harvey 5.9% (uncorrected 7.2%); n=60,h=4 6.6% (9.0%); n=60,h=12 14% (21%):
    # HAC tests over-reject when h/n is large, the Harvey correction reduces but does not remove it. We assert the
    # measured moderate over-rejection and that the correction helps.
    s_h, s_n = size(100, 4, True), size(100, 4, False)
    assert 0.05 - 3 * se < s_h < 0.075 and s_h < s_n
    # power: a real loss difference is detected
    a = rng.standard_normal(200) + 0.5
    r = E.dm_test(a, rng.standard_normal(200), h=1)
    assert r["p"] < 1e-3 and r["mean_diff"] > 0 and r["p_b_better"] < 1e-3


def test_dm_known_value_h1():
    d = np.array([1.0, 2.0, 0.0, 1.0, 3.0, -1.0, 2.0, 1.0, 0.0, 2.0])
    n, h = len(d), 1
    stat = d.mean() / np.sqrt(d.var() / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    r = E.dm_test(d, np.zeros(n), h=1)
    assert r["stat"] == pytest.approx(stat) and r["p"] == pytest.approx(2 * stats.t(n - 1).sf(abs(stat)))


def test_holm():
    p = np.array([0.01, 0.04, 0.03, np.nan])
    adj = E.holm_adjust(p)
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_rolling_origin_alignment_and_no_lookahead():
    y = np.arange(100.0)

    class Last(B.Forecaster):
        name = "last"
        seen = []

        def forecast(self, history, H):
            Last.seen.append(len(history))
            p = np.full(H, history[-1])
            return B.QuantileForecast(p, p[:, None] + np.zeros((H, 9)))

    res = E.rolling_origin(y, [50, 60, 99], {"last": Last()}, H=3, context_len=20)
    assert Last.seen == [20, 20, 20]
    np.testing.assert_allclose(res.point["last"][:, 0], [49, 59, 98])  # last observed value before the origin
    np.testing.assert_allclose(res.y[:, 0], [50, 60, 99])  # target h=1 is y[o]
    assert np.isnan(res.y[2, 1]) and np.isnan(res.y[2, 2])  # beyond the data -> NaN, never invented


# ------------------------------------------------------------------------------------------------ conformal
def test_conformal_quantile_finite_sample_rule():
    s = np.arange(1.0, 11.0)
    assert C.conformal_quantile(s, 0.8) == 9.0  # ceil(0.8*11)=9
    assert np.isposinf(C.conformal_quantile(s, 0.95))  # ceil(10.45)=11>10


def test_cqr_repairs_coverage_on_exchangeable_data():
    rng = np.random.default_rng(9)
    reps, ncal, ntest = 300, 200, 2000
    cov = {"interval": [], "level": []}
    for _ in range(reps):
        yc, yt = rng.standard_normal(ncal), rng.standard_normal(ntest)
        base = np.tile(0.5 * Z, (1, 1))  # forecaster is too narrow by a factor 2
        for mode in cov:
            cq = C.SplitCQR(mode=mode).fit(yc, np.tile(base, (ncal, 1)))
            q = cq.transform(np.tile(base, (ntest, 1)))
            cov[mode].append(((yt >= q[:, 0]) & (yt <= q[:, -1])).mean())
    raw = ((rng.standard_normal(ntest) >= 0.5 * Z[0]) & (rng.standard_normal(ntest) <= 0.5 * Z[-1])).mean()
    assert raw < 0.6  # uncorrected is far below 80%
    # theory: E[coverage] in [0.8, 0.8 + 1/(ncal+1)]; the mean over reps has SE ~ sd/sqrt(reps)
    for mode, c in cov.items():
        c = np.array(c)
        se = c.std() / np.sqrt(reps)
        assert 0.8 - 4 * se < c.mean() < 0.8 + 1 / (ncal + 1) + 4 * se, (mode, c.mean())


def test_level_mode_repairs_one_sided_tails():
    rng = np.random.default_rng(10)
    yc, yt = rng.standard_normal(5000), rng.standard_normal(50000)
    base = 0.5 * Z[None, :]
    cq = C.SplitCQR(mode="level").fit(yc, np.tile(base, (len(yc), 1)))
    q = cq.transform(np.tile(base, (len(yt), 1)))
    rel = (yt[:, None] <= q).mean(axis=0)
    assert np.abs(rel - LEVELS).max() < 4 * np.sqrt(0.25 / len(yc))  # limited by the calibration sample size


def test_aci_long_run_coverage_bound_under_shift():
    # Gibbs & Candes (2021) Prop 3.1: |mean(err) - alpha| <= (max(a1, 1-a1) + gamma) / (gamma T), for ANY sequence.
    rng = np.random.default_rng(11)
    T, alpha, gamma = 6000, 0.2, 0.01
    sd = np.where(np.arange(T) < T // 2, 1.0, 3.0)  # variance shift at the midpoint, forecaster stuck at sd=1
    y = rng.standard_normal(T) * sd
    lo, hi = np.full(T, Z[0]), np.full(T, -Z[0])
    r = C.aci_run(y, lo, hi, alpha=alpha, gamma=gamma)
    cov_err = abs(np.nanmean(r["err"]) - alpha)
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * T)
    assert cov_err <= bound + 1e-12
    # the unadapted interval does far worse over the second half
    raw_err = ((y < lo) | (y > hi)).mean() - alpha
    assert raw_err > 0.15 and cov_err < 0.5 * raw_err
    assert (r["err"][T // 2 :].mean() - alpha) < 0.06  # adapts after the shift (measured ~0.0-0.05 over 3000 steps)


def test_aci_with_delay_uses_only_revealed_outcomes():
    rng = np.random.default_rng(12)
    T = 400
    y = rng.standard_normal(T)
    lo, hi = np.full(T, -0.5), np.full(T, 0.5)
    d = 5
    known = np.arange(T) + d
    r = C.aci_run(y, lo, hi, alpha=0.2, gamma=0.02, known=known)
    # leak test: changing y[t] must not change any interval issued before step t + d
    t = int(np.where(r["err"][100:] == 0)[0][0]) + 100  # a covered step: the outlier flips its err (and so alpha_t)
    y2 = y.copy()
    y2[t] += 50.0
    r2 = C.aci_run(y2, lo, hi, alpha=0.2, gamma=0.02, known=known)
    np.testing.assert_allclose(r["Q"][: t + d], r2["Q"][: t + d])
    assert not np.allclose(r["Q"][t + d :], r2["Q"][t + d :])


def test_known_at_and_expanding_cqr_no_lookahead():
    origins = np.arange(10, 40)
    h = 5
    tpos = origins + h - 1
    k = C.known_at(origins, tpos)
    # origin i forecast has target at origin_i+4 and is known at origin >= origin_i+5 -> 5 sequence steps later
    assert np.all(k[:-5] == np.arange(len(origins))[:-5] + 5) and np.all(k[-5:] > len(origins) - 1)
    rng = np.random.default_rng(13)
    y = rng.standard_normal(len(origins))
    q = np.tile(0.5 * Z, (len(y), 1))
    out, n = C.expanding_cqr(y, q, k, n_min=8)
    np.testing.assert_array_equal(n, np.maximum(np.arange(len(y)) - h + 1, 0))  # only revealed outcomes are counted
    assert np.all(out[n < 8] == q[n < 8]) and not np.allclose(out[n >= 8], q[n >= 8])  # adjusted only once n >= n_min
    y2 = y.copy()
    y2[10] += 100.0  # change a target; forecasts issued before it is revealed (step 10+5) must be identical
    out2, _ = C.expanding_cqr(y2, q, k, n_min=8)
    np.testing.assert_allclose(out[: 10 + h], out2[: 10 + h])


def test_aci_quantiles_shape_median_unchanged():
    rng = np.random.default_rng(14)
    y = rng.standard_normal(300)
    q = np.tile(Z, (300, 1))
    out, info = C.aci_quantiles(y, q, gamma=0.02)
    assert out.shape == q.shape and np.allclose(out[:, 4], q[:, 4]) and len(info) == 4
    assert np.all(np.diff(out, axis=1) >= -1e-12)


# ------------------------------------------------------------------------------------------------ synthetic truth
def test_ar1_true_dist_matches_monte_carlo():
    proc = S.AR1Gaussian(phi=0.9, sigma=1.0)
    rng = np.random.default_rng(15)
    sim = proc.simulate(400, rng)
    o, H = 300, 6
    tr = proc.true_dist(sim, o, H)
    # brute-force continuation of the actual recursion
    M = 200_000
    y = np.full(M, sim["y"][o - 1])
    for h in range(1, H + 1):
        y = 0.9 * y + rng.standard_normal(M)
        assert np.mean(y) == pytest.approx(tr.mean[h - 1], abs=5 * tr.sd[h - 1] / np.sqrt(M))
        assert np.std(y) == pytest.approx(tr.sd[h - 1], rel=0.01)


def test_expected_pinball_minimal_at_true_quantile_for_garch_t():
    proc = S.ArGarchT()
    rng = np.random.default_rng(16)
    sim = proc.simulate(600, rng)
    tr = proc.true_dist(sim, 500, 4, rng, M=40_000)
    for tau in (0.1, 0.5, 0.9, 0.99):
        qs = tr.ppf(2, tau)
        base = S.expected_pinball(tr, 2, qs, tau)
        for dq in (-0.2, 0.2):
            assert S.expected_pinball(tr, 2, qs + dq, tau) > base


def test_garch_t_has_unit_unconditional_variance_and_heavy_tails():
    proc = S.ArGarchT(phi=0.0)
    rng = np.random.default_rng(17)
    sim = proc.simulate(200_000, rng)
    assert np.var(sim["e"]) == pytest.approx(1.0, rel=0.1)  # persistence 0.98 -> slow mixing: loose but principled
    assert stats.kurtosis(sim["y"]) > 1.0  # excess kurtosis > 0 (t5 + clustering)


# ------------------------------------------------------------------------------------------------ TimesFM
def test_timesfm_requires_license_acknowledgement():
    from axiom.forecasting.timesfm_wrapper import TimesFMForecaster

    with pytest.raises(PermissionError):
        TimesFMForecaster()
    with pytest.raises(PermissionError):
        TimesFMForecaster(license_acknowledged=False)
    with pytest.raises(PermissionError):
        TimesFMForecaster(license_acknowledged="yes")  # must be exactly True
    with pytest.raises(ValueError):
        TimesFMForecaster(license_acknowledged=True, context_len=20000)


def _weights():
    from axiom.forecasting.timesfm_wrapper import weights_available

    return weights_available()


@pytest.mark.slow
@pytest.mark.skipif(not _weights(), reason="TimesFM weights not in the local cache")
def test_timesfm_output_contract():
    from axiom.forecasting.timesfm_wrapper import TimesFMForecaster, verify_api

    fc = TimesFMForecaster(license_acknowledged=True, local_files_only=True)
    v = verify_api(fc)
    assert v["point_shape"] == [12] and v["quantile_shape"] == [12, 9]
    assert v["median_equals_point"] and v["quantiles_sorted"] and v["context_cap_15360_ok"]
    assert v["horizon_130_shape"] == [130, 9]
    assert v["affine_equivariance_max_rel_err"] < 1e-3
    assert v["past_future_covariate_changes_forecast"] and v["past_only_covariate_changes_forecast"]
    with pytest.raises(ValueError):  # NaN is refused rather than silently interpolated by the library
        fc.forecast(np.r_[np.arange(40.0), np.nan, np.arange(10.0)], 3)


@pytest.mark.slow
@pytest.mark.skipif(not _weights(), reason="TimesFM weights not in the local cache")
def test_timesfm_batch_equals_single_and_beats_climatology_on_ar1():
    from axiom.forecasting.timesfm_wrapper import TimesFMForecaster

    fc = TimesFMForecaster(license_acknowledged=True, local_files_only=True, context_len=256)
    proc = S.AR1Gaussian(phi=0.95)
    rng = np.random.default_rng(18)
    sim = proc.simulate(3000, rng)
    origins = np.arange(400, 2800, 120)
    hist = [sim["y"][o - 256 : o] for o in origins]
    batch = fc.forecast_batch(hist, 3)
    single = fc.forecast(hist[0], 3)
    np.testing.assert_allclose(batch[0].quantiles, single.quantiles, rtol=2e-3, atol=2e-3)
    y1 = np.array([sim["y"][o] for o in origins])
    mae_tfm = np.mean(np.abs(y1 - np.array([b.point[0] for b in batch])))
    mae_mean = np.mean(np.abs(y1 - np.median(sim["y"][:400])))
    assert mae_tfm < 0.7 * mae_mean  # persistent AR(1): any sensible model beats the unconditional median
