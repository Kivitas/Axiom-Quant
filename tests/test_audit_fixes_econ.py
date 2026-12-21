"""Regression tests for econometrics & finance audit bug fixes."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from axiom.backtest import engine as E
from axiom.backtest import validation as BV
from axiom.bayes import diagnostics as DG
from axiom.econometrics import bvar as BV_AR
from axiom.econometrics import garch as G
from axiom.econometrics import kalman as K
from axiom.econometrics import local_projections as LP
from axiom.econometrics import regime_switching as MS
from axiom.econometrics import unitroot as UR
from axiom.econometrics import var as VAR
from axiom.forecasting import evaluation as FE
from axiom.forecasting import synthetic as FS
from axiom.macro import scenarios as SC
from axiom.portfolio import hrp as H
from axiom.portfolio import optimizers as O
from axiom.portfolio import study as ST
from axiom.portfolio import views as V
from axiom.risk import copulas as CP
from axiom.risk import evt as EVT
from axiom.risk import var_es as VE
from axiom.signatures import signature as SIG
from axiom.tda import persistence as TD


# 1. axiom/portfolio/optimizers.py
def test_optimizers_fixes():
    S = np.array([[0.04, 0.01], [0.01, 0.09]])
    # max_sharpe long_only=False returns None when 1' Sigma^-1 mu <= 0
    assert O.max_sharpe(np.array([-0.05, -0.10]), S, long_only=False) is None
    assert O.max_sharpe(np.array([0.0, 0.0]), S, long_only=False) is None
    # cancellation: y = [1, -1]
    assert O.max_sharpe(np.array([1.0, -1.0]), np.eye(2), long_only=False) is None
    # cov_estimate("sample") returns 2D for N == 1
    x1 = np.random.default_rng(0).normal(size=(50, 1))
    cov1 = O.cov_estimate(x1, "sample")
    assert cov1.shape == (1, 1)
    # risk_parity guards zero budgets / zero variance
    with pytest.raises(ValueError):
        O.risk_parity(S, budgets=np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        O.risk_parity(np.array([[0.0, 0.0], [0.0, 1.0]]))
    # cvar_ru validates 0 <= beta < 1
    losses = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        O.cvar_ru(losses, -0.1)
    with pytest.raises(ValueError):
        O.cvar_ru(losses, 1.0)
    assert math.isfinite(O.cvar_ru(losses, 0.0)[1])


# 2. axiom/portfolio/hrp.py
def test_hrp_fixes():
    res1 = H.herc_weights(np.array([[0.04]]), 1)
    assert np.allclose(res1["w"], [1.0]) and res1["link"] is None and res1["clusters"] == [[0]]
    with pytest.raises(ValueError):
        H.cluster_variance(np.array([[0.0, 0.0], [0.0, 1.0]]), [0, 1])
    # Zero portfolio variance from perfectly anti-correlated assets does not divide by zero
    anti = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert np.all(np.isfinite(H.hrp_weights(anti)["w"]))


# 3. axiom/portfolio/views.py
def test_views_trailing_vol_stability():
    rng = np.random.default_rng(1)
    r = 1e9 + rng.standard_normal(100)
    tv = V.trailing_vol(r, 20)
    ref = np.array([np.std(r[i - 19 : i + 1], ddof=1) for i in range(19, 100)])
    np.testing.assert_allclose(tv[19:], ref, atol=1e-6)
    with pytest.raises(ValueError):
        V.trailing_vol(r, 1)


# 4. axiom/portfolio/study.py
def test_study_borrow_spread_and_drift_guard():
    idx = pd.bdate_range("2020-01-01", periods=30)
    rf = pd.Series(0.0, index=idx)
    cfg = ST.StudyConfig(window=10, regime_min_periods=10)
    s0 = ST.Study(rf, cfg=cfg, borrow_spread=0.0)
    s1 = ST.Study(rf, cfg=cfg, borrow_spread=0.05)
    assert s0.borrow_spread == 0.0 and s1.borrow_spread == 0.05
    assert s1.periods == 252.0
    # Extreme crash causing g <= -1.0 should not produce NaN/inf weights
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(rng.normal(0.0, 0.01, size=(60, 3)), index=pd.bdate_range("2020-01-01", periods=60), columns=["A", "B", "C"])
    rf2 = pd.Series(0.0, index=panel.index)
    s_crash = ST.Study(rf2, cfg=cfg, borrow_spread=0.0)
    panel.iloc[40] = -1.0
    out = s_crash.build_all(panel, use_cache=False)
    for w in out.values():
        assert np.all(np.isfinite(w))


# 5. axiom/backtest/engine.py
def test_engine_fixes():
    idx = pd.bdate_range("2020-01-01", periods=20)
    R = pd.DataFrame({"A": np.full(20, 0.0)}, index=idx)
    R.iloc[5, 0] = -1.0  # g == -1.0 at t=5
    w_one = lambda p: pd.DataFrame(np.ones((len(p), 1)), index=p.index, columns=p.columns)  # noqa: E731
    res = E.run_backtest(R, w_one, check_causal=False)
    assert np.all(np.isfinite(res.turnover.to_numpy()))
    # borrow_spread scaling with custom periods
    R2 = pd.DataFrame({"A": np.full(10, 0.0)}, index=idx[:10])
    w_two = lambda p: pd.DataFrame(np.full((len(p), 1), 2.0), index=p.index, columns=p.columns)  # noqa: E731
    res_m = E.run_backtest(R2, w_two, costs=E.CostModel(borrow_spread=0.12), periods=12.0, check_causal=False)
    np.testing.assert_allclose(res_m.gross.to_numpy()[1:], -0.01, atol=1e-15)
    # cagr when equity hits 0 or below
    st0 = E.performance_stats(np.array([-1.0, 0.0, 0.0]))
    assert st0["cagr"] == -1.0
    st_neg = E.performance_stats(np.array([-1.5, 0.0, 0.0]))
    assert math.isnan(st_neg["cagr"])


# 6. axiom/backtest/validation.py
def test_cpcv_t1_validation():
    with pytest.raises(ValueError):
        list(BV.cpcv_splits(10, np.arange(9)))
    bad = np.arange(10)
    bad[5] = 4
    with pytest.raises(ValueError):
        list(BV.cpcv_splits(10, bad))


# 7. axiom/econometrics/var.py
def test_var_fixes():
    rng = np.random.default_rng(2)
    A = np.array([[[0.5, 0.1], [0.0, 0.4]]])
    y = VAR.simulate_var(A, np.zeros(2), 120, rng, sigma=np.eye(2))
    res = VAR.fit_var(y, 1)
    boot = VAR.bootstrap_irf(res, horizon=4, n_boot=30, rng=np.random.default_rng(3), bias_correct=True, stable_only=True)
    # Verify exact additive bias-correction identity: mean(draws_bc) == 2*point - mean(draws_raw)
    boot_raw = VAR.bootstrap_irf(res, horizon=4, n_boot=30, rng=np.random.default_rng(3), bias_correct=False, stable_only=True)
    np.testing.assert_allclose(boot["draws"].mean(0), 2.0 * boot["point"] - boot_raw["draws"].mean(0), atol=1e-12)
    # Granger multi-equation dof
    g1 = VAR.granger_wald(res, [0], [1])
    g2 = VAR.granger_wald(res, [0, 1], [1])
    assert g1["df"] == 1 and g2["df"] == 2
    assert math.isfinite(g2["p_F"])


# 8. axiom/econometrics/bvar.py
def test_bvar_fixes():
    with pytest.raises(ValueError):
        BV_AR.minnesota_prior(np.array([1.0, 1.0]), p=1, lam=0.2, d=3.0)
    with pytest.raises(ValueError):
        BV_AR._scale_variances(np.zeros((3, 2)), p=1)


# 9. axiom/econometrics/local_projections.py
def test_local_projections_fixes():
    rng = np.random.default_rng(4)
    Y = rng.standard_normal((20, 2))
    with pytest.raises(ValueError):
        LP.local_projection(Y, 0, p=0, horizon=3)
    with pytest.raises(ValueError):
        LP.smooth_local_projection(Y, 0, p=0, horizon=3)
    # Collinear X in newey_west_se should not raise LinAlgError
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]])
    se = LP.newey_west_se(X, rng.standard_normal(4), lags=1)
    assert np.all(np.isfinite(se))
    # Short series dof <= 0
    with pytest.raises(ValueError):
        LP.local_projection(rng.standard_normal((4, 2)), 0, p=2, horizon=1)
    # smooth_local_projection m < bl
    with pytest.raises(ValueError):
        LP.smooth_local_projection(rng.standard_normal((12, 2)), 0, p=1, horizon=6, n_boot=5, block=10)


# 10. axiom/econometrics/regime_switching.py
def test_regime_switching_fixes():
    P = np.array([[1.0, 0.0], [0.2, 0.8]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d = MS.expected_durations(P)
    assert np.isinf(d[0]) and np.isclose(d[1], 5.0)
    assert not any("divide by zero" in str(x.message) for x in w)
    # roc_auc ignores NaNs
    auc = MS.roc_auc(np.array([0.1, np.nan, 0.9, 0.2]), np.array([0, 1, 1, 0]))
    assert auc == pytest.approx(1.0)
    # fit_mle validates even when start is supplied
    dummy_start = MS.MSResult(
        mu=np.array([0.0, 1.0]),
        sigma2=np.array([1.0, 1.0]),
        P=np.array([[0.9, 0.1], [0.1, 0.9]]),
        loglik=-10.0,
        switch="both",
        method="em",
        n=10,
        converged=True,
        n_iter=1,
        filt=np.zeros((10, 2)),
        pred=np.zeros((10, 2)),
        smooth=np.zeros((10, 2)),
        pi0=np.array([0.5, 0.5]),
    )
    with pytest.raises(ValueError):
        MS.fit_mle(np.zeros(10), K=2, start=dummy_start, se=False)
    with pytest.raises(ValueError):
        MS.fit_mle(np.zeros(50), K=2, switch="invalid", start=dummy_start, se=False)


# 11. axiom/econometrics/kalman.py
def test_kalman_fixes():
    # ljung_box guards
    with pytest.raises(ValueError):
        K.ljung_box(np.arange(10.0), lags=2, ddof=2)
    with pytest.raises(ValueError):
        K.ljung_box(np.arange(5.0), lags=5)
    q, p = K.ljung_box(np.ones(20), lags=3)
    assert math.isnan(q) and math.isnan(p)
    # LocalLinearTrend.start_values guard
    with pytest.raises(ValueError):
        K.LocalLinearTrend().start_values(np.array([1.0, 2.0]))
    # loglik_fast matches kalman_filter with Joseph update
    mod = K.LocalLevel().build(np.array([0.5, 0.2]))
    y = np.random.default_rng(5).standard_normal(100)
    assert abs(K.loglik_fast(mod, y) - K.kalman_filter(mod, y).loglik) < 1e-10
    # fit_mle verifies PD Hessian
    res = K.fit_mle(K.LocalLevel(), y, se=True, maxiter=50)
    assert res.hessian_ok == bool(np.all(np.isfinite(res.se)) and np.all(res.se > 0))


# 12. axiom/econometrics/unitroot.py
def test_unitroot_fixes():
    y = np.random.default_rng(6).standard_normal(50)
    y_nan = y.copy()
    y_nan[3] = np.nan
    with pytest.raises(ValueError):
        UR.kpss(y_nan)
    with pytest.raises(ValueError):
        UR.pp(y_nan)
    with pytest.raises(ValueError):
        UR.adf(np.random.default_rng(6).standard_normal(10), maxlag=10)
    with pytest.raises(ValueError):
        UR._bartlett_lrv(np.zeros(20), lags=3)


# 13. axiom/econometrics/garch.py
def test_garch_fixes():
    with pytest.raises(ValueError):
        G.fit_garch(np.full(150, 0.01))
    # Boundary parameter alpha == 0 should yield finite one-sided score/Hessian SEs (especially at alpha=0)
    rng = np.random.default_rng(7)
    y = rng.standard_normal(300)
    th = np.array([0.0, 0.1, 0.0, 0.9])
    sr, sh = G.robust_se("garch", "normal", th, y)
    assert np.all(np.isfinite(sr)) and np.isfinite(sh[2])


# 14. axiom/macro/dsge.py (requires jax)
def test_dsge_fixes():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from axiom.macro import dsge

    with pytest.raises(ValueError):
        dsge.Prior("bad", "beta", 0.5, 0.6, "unit").params()
    bad_th = np.array([p.mean for p in dsge.PRIORS])
    bad_th[0] = -1.0
    with pytest.raises(ValueError):
        dsge.to_unconstrained(bad_th)
    # Indeterminate parameter point (phi_pi = 0.5) must have finite gradient
    th = np.array([1.5, 0.15, 0.5, 0.125, 0.7, 0.5, 0.5, 0.5, 0.5, 0.15, 0.15, 0.5, 2.5, 2.0])
    y = jnp.zeros((10, 3))
    g = jax.grad(dsge.loglik)(jnp.asarray(th), y)
    assert np.all(np.isfinite(np.asarray(g)))
    # irf with zero sd should be finite
    th_z = th.copy()
    th_z[2] = 1.5
    th_z[8] = 0.0
    assert np.all(np.isfinite(np.asarray(dsge.irf(jnp.asarray(th_z), 5, unit=True))))


# 15. axiom/macro/scenarios.py
def test_scenarios_fixes():
    rng = np.random.default_rng(8)
    paths = rng.standard_normal((50, 4, 2))
    with pytest.raises(ValueError):
        SC.event_probability(paths, 0, ">=", 0.0)
    with pytest.raises(ValueError):
        SC.event_probability_by_horizon(paths, 0, "==", 0.0)
    # Infeasible constraint in wz_shock_draw
    mu = np.zeros(2)
    M = np.array([[1.0, 0.0], [2.0, 0.0]])
    with pytest.raises(ValueError):
        SC.wz_shock_draw(mu, M, np.array([0, 1]), np.array([1.0, 5.0]), np.array([0, 1]), np.array([], dtype=int), rng)
    # Wrong constraint length in conditional_forecast
    Y = rng.standard_normal((60, 2))
    post = BV_AR.fit_bvar(Y, p=1, lam=0.2)
    with pytest.raises(ValueError):
        SC.conditional_forecast(post, Y, ["a", "b"], horizon=4, constraints={0: np.array([1.0, 2.0])}, n_paths=5, rng=rng)


# 16. axiom/risk/copulas.py
def test_clayton_logc_no_overflow():
    u = np.array([[1e-10, 1e-10], [1e-10, 0.5], [0.5, 0.5], [1.0, 1.0]])
    val = CP.clayton_logc(u, theta=100.0)
    assert np.all(np.isfinite(val))
    # Matches direct formula for moderate theta
    u2 = np.array([[0.2, 0.3], [0.7, 0.8]])
    a, b, th = u2[:, 0], u2[:, 1], 2.5
    ref = np.log1p(th) - (1 + th) * (np.log(a) + np.log(b)) - (2 + 1 / th) * np.log(a**-th + b**-th - 1.0)
    np.testing.assert_allclose(CP.clayton_logc(u2, th), ref, atol=1e-12)


# 17. axiom/risk/evt.py
def test_evt_fixes():
    pot = EVT.PotFit(u=1.0, n=1000, n_u=100, xi=0.0, beta=0.5, se_xi=0.1, se_beta=0.05, cov_xi_beta=0.0)
    lo, hi = pot.var_ci(0.01)
    assert math.isfinite(lo) and math.isfinite(hi) and lo < pot.var(0.01) < hi


# 18. axiom/risk/var_es.py
def test_var_es_fixes():
    with pytest.raises(ValueError):
        VE.acerbi_szekely_z2(np.array([1.0, 2.0]), np.array([0.5, 0.5]), np.array([0.0, 1.0]), 0.05)
    fc = VE.Forecasts("hist", 0.05, np.array([0, 1]), np.array([1.0, 1.0]), np.array([0.0, 1.0]), lambda i, u: u)
    with pytest.raises(ValueError):
        VE.z2_pvalue_mc(fc, n_sim=10)
    with pytest.raises(ValueError):
        VE._hist_window_forecasts(np.arange(20.0), 0.0, 5, np.arange(5, 20))


# 19. axiom/geometry/fisher.py
def test_fisher_fixes():
    pytest.importorskip("jax")
    from axiom.geometry import fisher as FI

    # Identical points with potential floating rounding should not raise domain error in math.acosh
    assert FI.gaussian_fisher_rao((1.0, 2.0), (1.0, 2.0)) == 0.0
    c = FI._curve(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]), np.array([0.0, 1.0]))
    assert np.isfinite(c[0]) and math.isnan(c[1])


# 20. axiom/tda/persistence.py
def test_tda_fixes():
    A = np.array([[0.0, 1.0], [0.5, 2.0]])
    B = np.array([[0.0, 1.2], [0.4, 2.5]])
    d = TD.wasserstein_distance(A, B, p=50.0)
    assert math.isfinite(d) and d > 0.0
    cf = TD.corr_features(np.random.default_rng(9).standard_normal((20, 1)))
    assert cf["lambda1"] == pytest.approx(1.0) and math.isnan(cf["mean_corr"])


# 21. axiom/bayes/hmc.py
def test_hmc_fixes():
    pytest.importorskip("jax")
    from axiom.bayes import hmc as HMC

    t = HMC.NumpyTarget(lambda q: (-np.inf, np.zeros_like(q)), 2)
    with pytest.raises(ValueError):
        HMC.rwm(t, np.zeros(2), 10, n_warmup=10)
    # Flat target causes infinite doubling unless capped
    flat = HMC.NumpyTarget(lambda q: (0.0, np.zeros_like(q)), 2)
    eps = HMC.find_reasonable_epsilon(np.zeros(2), 0.0, np.zeros(2), flat, HMC.Metric.unit(2), np.random.default_rng(0))
    assert math.isfinite(eps) and eps <= 1e6


# 22. axiom/bayes/diagnostics.py
def test_diagnostics_fixes():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rh = DG.rhat(np.ones((2, 20)))
    assert math.isnan(rh)
    assert not any("All-NaN" in str(x.message) for x in w)
    assert math.isnan(DG.ebfmi(np.ones(20)))


# 23. axiom/forecasting/evaluation.py
def test_evaluation_fixes():
    assert np.allclose(FE._cell_weights([0.5], "extend"), [1.0])
    assert np.allclose(FE._cell_weights([0.5], "ignore"), [0.0])
    assert math.isnan(FE.mase([1.0, 2.0], [0.0, 0.0], [5.0, 5.0, 5.0]))
    assert FE.mase([5.0, 5.0], [5.0, 5.0], [5.0, 5.0, 5.0]) == 0.0
    assert all(math.isnan(v) for v in FE.pit_chi2([0, 0, 0]))
    y = np.array([0.0, 1.0, 2.0])
    q = np.column_stack([y - 1.0, y, y + 1.0])
    sc90 = FE.score_forecasts(y, y, q, levels=(0.05, 0.5, 0.95))
    assert "cov90" in sc90 and "winkler90" in sc90 and "below5" in sc90 and "above95" in sc90
    sc80 = FE.score_forecasts(y, y, q, levels=(0.1, 0.5, 0.9))
    assert "cov80" in sc80 and "winkler80" in sc80 and "below10" in sc80 and "above90" in sc80


# 24. axiom/forecasting/synthetic.py
def test_synthetic_fixes():
    with pytest.raises(ValueError):
        FS.AR1Gaussian(phi=1.0)
    with pytest.raises(ValueError):
        FS.AR1Gaussian(phi=-1.2)
    with pytest.raises(ValueError):
        FS.ArGarchT(nu=2.0)


# 25. axiom/signatures/signature.py
def test_signature_fixes():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        SIG.sig_kernel_pde(x, x, order_refine=0)
