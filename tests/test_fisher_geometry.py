"""Tests for axiom.geometry.fisher: known answers, cross-implementation checks, invariances, no look-ahead."""

import math

import numpy as np
import pytest
from scipy import integrate

jnp = pytest.importorskip("jax.numpy")

from axiom.econometrics import garch as G  # noqa: E402
from axiom.econometrics import regime_switching as MS  # noqa: E402
from axiom.geometry import fisher as fi  # noqa: E402
from axiom.stochastic import hawkes as H  # noqa: E402


def rng_(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ jax likelihoods == numpy implementations
def test_jax_garch_loglik_matches_numpy():
    y = np.asarray(fi.MODELS["garch"].simulate(np.array([0.03, 0.05, 0.1, 0.85]), 1200, rng_(1))[0])
    for th in ([0.03, 0.05, 0.1, 0.85], [0.0, 0.2, 0.05, 0.9], [-0.01, 0.01, 0.2, 0.7]):
        th = np.array(th)
        assert float(fi.garch_ll(th, y)) == pytest.approx(G._total_ll("garch", "normal", th, y), rel=1e-12)


def test_jax_hawkes_loglik_matches_numpy_incl_padding():
    T = 120.0
    t = H.simulate_thinning(0.5, 0.6, 1.0, T, rng_(2))
    for th in ((0.5, 0.6, 1.0), (0.3, 0.9, 2.5), (1.0, 0.1, 0.4)):
        for bucket in (1, 256):  # padding must not change the likelihood
            d = fi.pad_times(t, T, bucket)
            assert float(fi.hawkes_ll(np.array(th), *d)) == pytest.approx(H.loglik(th, t, T), rel=1e-11)


def test_jax_ms_loglik_matches_hamilton_filter():
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    y, _ = MS.simulate_ms(900, [0.0, 1.0], [1.0, 3.0], P, rng_(3))
    th = np.array([0.1, 0.9, 1.1, 2.5, 0.94, 0.88])
    Pm = np.array([[0.94, 0.06], [0.12, 0.88]])
    ref = MS.hamilton_filter(y, th[:2], th[2:4], Pm)["loglik"]
    assert float(fi.ms_ll(th, jnp.asarray(y))) == pytest.approx(ref, rel=1e-11)


# ------------------------------------------------------------------ analytic Fisher information
def test_gaussian_observed_information_at_mle_is_analytic():
    y = jnp.asarray(rng_(4).normal(0.3, 1.7, 400))
    mu, s2 = float(y.mean()), float(y.var())
    J = fi.observed_information(fi.gaussian_ll, [mu, s2], y)
    np.testing.assert_allclose(J, fi.gaussian_fisher([mu, s2], 400.0), rtol=1e-9, atol=1e-9)


def test_gaussian_expected_information_mc_matches_analytic():
    th = np.array([0.5, 2.0])
    r = fi.expected_information_mc(fi.MODELS["gaussian"], th, 50, 3000, rng_(5))
    F = fi.gaussian_fisher(th, 50.0)
    assert np.all(np.abs(r["F"] - F) < 4 * r["F_se"] + 1e-12)
    assert np.all(np.abs(r["score_mean"]) < 4 * r["score_mean_se"])  # E[score] = 0


def test_exponential_family_information_closed_forms():
    rng = rng_(6)
    y = rng.exponential(1 / 2.5, 300)  # exponential rate: F = n / lam^2 (observed at MLE lam = 1/mean)
    lam = 1 / y.mean()
    assert fi.observed_information(fi.exponential_ll, [lam], jnp.asarray(y))[0, 0] == pytest.approx(
        300 / lam**2, rel=1e-10
    )
    k = rng.poisson(4.0, 300).astype(float)  # Poisson: F = n / lam at MLE (sum y / lam^2 = n / lam)
    lam = k.mean()
    assert fi.observed_information(fi.poisson_ll, [lam], jnp.asarray(k))[0, 0] == pytest.approx(300 / lam, rel=1e-10)
    b = (rng.random(300) < 0.3).astype(float)  # Bernoulli: n / (p (1-p)) at MLE
    p = b.mean()
    assert fi.observed_information(fi.bernoulli_ll, [p], jnp.asarray(b))[0, 0] == pytest.approx(
        300 / (p * (1 - p)), rel=1e-9
    )


def test_ar1_expected_information_mc_matches_analytic():
    th = np.array([0.2, 0.6, 1.5])
    r = fi.expected_information_mc(fi.MODELS["ar1"], th, 300, 1500, rng_(7))
    F = fi.ar1_fisher(th, 300.0)
    assert np.all(np.abs(r["F"] - F) < 4 * r["F_se"] + 1e-9)


def test_garch_information_equality_expected_equals_mean_observed():
    th = np.array([0.0, 0.05, 0.08, 0.90])
    r = fi.expected_information_mc(fi.MODELS["garch"], th, 600, 200, rng_(8))
    # E[s s'] = E[-H] for a correctly specified model; compare with the combined Monte Carlo error
    tol = 4 * np.sqrt(r["F_se"] ** 2 + r["J_se"] ** 2)
    assert np.all(np.abs(r["F"] - r["J_mean"]) < tol)


# ------------------------------------------------------------------ Cramer-Rao
def test_cramer_rao_gaussian_exact_variances():
    n = 100
    r = fi.cramer_rao_study(fi.MODELS["gaussian"], [0.0, 1.0], n, 500, rng_(9))
    er, se = np.array(r["efficiency_ratio"]), np.array(r["ratio_se"])
    # mean: efficiency exactly 1 (sampling error se); variance MLE has var 2 s^4 (n-1)/n^2 so the ratio is (n-1)/n
    assert abs(er[0] - 1.0) < 4 * se[0]
    assert abs(er[1] - (n - 1) / n) < 4 * se[1]


def test_cramer_rao_ar1_efficiency_near_one():
    r = fi.cramer_rao_study(fi.MODELS["ar1"], [0.1, 0.5, 1.0], 400, 300, rng_(10))
    er, se = np.array(r["efficiency_ratio"]), np.array(r["ratio_se"])
    assert np.all(np.abs(er - 1.0) < 4 * se + 0.05)  # 0.05: O(1/n) finite-sample slack, n = 400
    assert r["converged_fraction"] > 0.98


def test_hawkes_near_critical_information_is_more_ill_conditioned():
    T = 150.0
    conds = {}
    for n_br in (0.3, 0.97):
        th = np.array([0.3, n_br * 1.0, 1.0])
        F = fi.expected_information_mc(fi.MODELS["hawkes"], th, T, 60, rng_(11))["F"]
        sp = fi.information_spectrum(fi.log_param_information(F, th))
        conds[n_br] = sp["log10_cond"]
    assert conds[0.97] > conds[0.3] + 0.3


def test_information_spectrum_diagonal_and_singular():
    sp = fi.information_spectrum(np.diag([4.0, 1.0, 0.01]))
    assert sp["cond"] == pytest.approx(400.0)
    assert sp["eigenvalues"] == pytest.approx([4.0, 1.0, 0.01])
    sp = fi.information_spectrum(np.array([[1.0, 1.0], [1.0, 1.0]]))  # exactly singular: flagged and clipped
    assert not sp["positive_definite"] or sp["cond"] >= 1e11
    inv = fi.psd_inverse(np.array([[1.0, 1.0], [1.0, 1.0]]))
    assert np.all(np.isfinite(inv))


# ------------------------------------------------------------------ information geometry
def test_gaussian_metric_is_fisher_information_in_mu_sigma():
    mu, s = 0.4, 1.3
    F = fi.gaussian_fisher([mu, s * s])  # per observation in (mu, sigma^2)
    Jm = np.diag([1.0, 2.0 * s])  # d(mu, sigma^2)/d(mu, sigma)
    np.testing.assert_allclose(Jm.T @ F @ Jm, np.asarray(fi.gaussian_metric(jnp.array([mu, s]))), rtol=1e-12)


def test_geodesic_integration_matches_closed_form_distance():
    p = np.array([0.3, 1.2])
    for v in (np.array([0.7, -0.4]), np.array([-1.5, 0.6]), np.array([0.0, 0.9])):
        _, X, length, speed = fi.integrate_geodesic(fi.gaussian_metric, p, v, 1.0, 200)
        g0 = float(np.sqrt(v @ np.asarray(fi.gaussian_metric(jnp.asarray(p))) @ v))
        assert np.ptp(speed) < 1e-7 * g0  # constant speed along a geodesic
        assert length == pytest.approx(g0, rel=1e-8)
        # exp map then closed form: d(p, exp_p(v)) = |v|_g (hyperbolic plane: geodesics are globally minimizing)
        assert fi.gaussian_fisher_rao(p, X[-1]) == pytest.approx(g0, rel=1e-7)


def test_fisher_rao_closed_form_is_a_metric_and_hyperbolic_limit():
    a, b, c = (0.0, 1.0), (1.0, 2.0), (-0.5, 0.7)
    d = fi.gaussian_fisher_rao
    assert d(a, a) == pytest.approx(0.0, abs=1e-12)
    assert d(a, b) == pytest.approx(d(b, a))
    assert d(a, c) <= d(a, b) + d(b, c) + 1e-12
    assert d((0.0, 1.0), (0.0, 3.0)) == pytest.approx(
        math.sqrt(2.0) * math.log(3.0)
    )  # pure scale move: sqrt2 |log ratio|


def test_local_kl_quadratic_form_and_order_of_convergence():
    th = np.array([0.4, 1.3])  # (mu, sigma)
    g = np.asarray(fi.gaussian_metric(jnp.asarray(th)))
    direction = np.array([0.6, -0.8])
    errs = []
    for h in (1e-1, 1e-2, 1e-3):
        d = h * direction
        kl = fi.kl_gaussian(tuple(th), tuple(th + d))
        errs.append(abs(kl / (0.5 * d @ g @ d) - 1.0))
    assert errs[2] < 2e-3
    # relative error of the quadratic approximation is O(|d|): decays by ~10x per decade
    assert 5 < errs[0] / errs[1] < 20 and 5 < errs[1] / errs[2] < 20
    for h in (1e-2, 1e-3):  # exponential family, F = 1/lam^2
        lam = 2.0
        assert fi.kl_exponential(lam, lam + h) == pytest.approx(0.5 * h * h / lam**2, rel=3 * h)


def test_jeffreys_prior_gaussian_and_bernoulli():
    # Gaussian (mu, sigma^2): sqrt det F = 1/(sqrt2 sigma^3); transforms as a density to (mu, sigma): * |d sigma^2/d sigma|
    s = 1.7
    j_s2 = math.exp(fi.jeffreys_log_density(fi.gaussian_fisher([0.0, s * s])))
    assert j_s2 == pytest.approx(1.0 / (math.sqrt(2.0) * s**3))
    j_s = math.exp(fi.jeffreys_log_density(np.asarray(fi.gaussian_metric(jnp.array([0.0, s])))))
    assert j_s == pytest.approx(j_s2 * 2.0 * s)  # reparametrisation invariance
    val, _ = integrate.quad(lambda p: math.exp(fi.jeffreys_log_density(np.array([[1.0 / (p * (1 - p))]]))), 0, 1)
    assert val == pytest.approx(math.pi, rel=1e-6)  # Beta(1/2,1/2) normaliser
    with pytest.raises(ValueError):
        fi.jeffreys_log_density(np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_natural_gradient_beats_gradient_on_ill_conditioned_logistic():
    X, y = fi.make_logistic_problem(800, 5, 1e4, rng_(12))
    r = fi.natural_vs_ordinary_gradient(X, y, tol=1e-6, max_iter=20_000)
    assert r["ng_converged"] and r["ng_iterations"] <= 20
    assert (not r["gd_converged"]) or r["gd_iterations"] > 50 * r["ng_iterations"]
    assert r["fisher_cond"] > 1e3
    # affine invariance of the natural gradient: re-parametrise the regressors, same iteration path
    A = np.eye(5) + 0.3 * rng_(13).standard_normal((5, 5))
    r2 = fi.natural_vs_ordinary_gradient(X @ A, y, tol=1e-6, max_iter=10)
    assert r2["ng_iterations"] == r["ng_iterations"]
    np.testing.assert_allclose(r2["ng_loss_history"], r["ng_loss_history"], rtol=1e-8, atol=1e-10)


# ------------------------------------------------------------------ trigger: no look-ahead, scoring, evaluation helpers
def test_robust_z_uses_only_the_past():
    cfg = fi.TriggerConfig(ref_len=40, min_ref=20)
    s = rng_(14).standard_normal(120)
    z1 = fi.robust_z(s, cfg)
    s2 = s.copy()
    s2[80:] += 50.0
    z2 = fi.robust_z(s2, cfg)
    np.testing.assert_array_equal(z1[:80], z2[:80])
    assert np.all(np.isnan(z1[:20]))
    assert z2[80] > 10 and np.nanmax(np.abs(z1)) < 6


def test_rolling_information_has_no_lookahead():
    cfg = fi.TriggerConfig(window=300, step=50)
    y = fi.simulate_garch_path(800, fi.scenario_theta_fn("null", 10_000), rng_(15))
    y2 = y.copy()
    y2[600:] *= 5.0
    a, b = fi.rolling_garch_information(y, cfg), fi.rolling_garch_information(y2, cfg)
    ok = a["end_idx"] < 600
    for k in ("T1", "T2", "T3", "alpha", "beta"):
        np.testing.assert_allclose(a[k][ok], b[k][ok], rtol=1e-9)
    assert not np.allclose(a["T1"][~ok], b["T1"][~ok])


def test_garch_window_fit_recovers_parameters_and_stats_are_finite():
    y = fi.simulate_garch_path(4000, fi.scenario_theta_fn("null", 10_000), rng_(16))
    e = (y - y.mean()) / y.std()
    f = fi.garch_window_fit(e)
    assert f.success and abs(f.theta[1] - 0.08) < 0.03 and abs(f.theta[2] - 0.90) < 0.04
    st = fi.garch_information_stats(f.theta, e)
    assert all(np.isfinite(st[k]) for k in ("T1", "T2", "T3")) and st["pd"]


def test_expanding_forecast_has_no_lookahead():
    y = 100 * fi.simulate_garch_path(1300, fi.scenario_theta_fn("null", 10_000), rng_(17))
    ends = np.arange(799, 1300, 100)
    a = fi.expanding_garch_variance(y, ends, min_obs=700)
    y2 = y.copy()
    y2[1001:] *= 3.0
    b = fi.expanding_garch_variance(y2, ends, min_obs=700)
    np.testing.assert_allclose(a["h"][:1002], b["h"][:1002], rtol=1e-9, equal_nan=True)
    assert np.isnan(a["h"][:800]).all() and np.isfinite(a["h"][800:]).all()


def test_forward_outcomes_and_trailing_vol_brute_force():
    r = rng_(18).standard_normal(60)
    fo = fi.forward_outcomes(r, 7)
    t = 10
    w = r[t + 1 : t + 8]
    c = np.cumsum(w)
    assert fo["fwd_vol"][t] == pytest.approx(math.sqrt(np.mean(w**2)))
    assert fo["fwd_dd"][t] == pytest.approx(max(np.maximum.accumulate(np.r_[0.0, c])[1:] - c))
    assert np.isnan(fo["fwd_vol"][-7:]).all() and np.isfinite(fo["fwd_vol"][-8])
    assert fi.trailing_vol(r, 5)[20] == pytest.approx(math.sqrt(np.mean(r[16:21] ** 2)))


def test_drawdown_episodes_known_path():
    r = np.array([10.0, -20.0, -20.0, 30.0, 20.0, 1.0, -5.0, 2.0])
    dates = np.arange(len(r)).astype(str)
    eps = fi.drawdown_episodes(r, dates, min_depth=0.2, onset_depth=0.1)
    assert len(eps) == 1
    e = eps[0]
    assert e["depth"] == pytest.approx(1 - 0.8 * 0.8) and e["trough_idx"] == 2 and e["peak_idx"] == 0
    assert e["onset_idx"] == 1 and e["recovery_idx"] == 5


def test_risk_coverage_informative_vs_uninformative_score():
    rng = rng_(19)
    n = 3000
    s = rng.standard_normal(n)
    loss = np.exp(0.8 * s) + 0.5 * rng.standard_normal(n)  # loss increases with the score: abstaining on high s helps
    junk = rng.standard_normal(n)
    fr = np.array([0.0, 0.1, 0.2, 0.3])
    out = fi.risk_coverage_study({"good": s, "junk": junk}, loss, "junk", fr, 60, 20, rng_(20))
    g, j = out["scores"]["good"], out["scores"]["junk"]
    assert g["gain"][0] == pytest.approx(0.0, abs=1e-12) and g["gain"][2] > 0.3 and g["gain_lo"][2] > 0
    assert j["gain_lo"][2] < 0 < j["gain_hi"][2]  # no information: interval straddles zero
    assert g["gain_minus_ref_lo"][2] > 0
    assert np.allclose(out["random_curve"], out["mean_loss_all"], atol=0.05)


def test_partial_spearman_removes_common_driver():
    rng = rng_(21)
    z = rng.standard_normal(2000)
    x = z + 0.3 * rng.standard_normal(2000)
    y = z + 0.3 * rng.standard_normal(2000)
    c = fi.correlation_study(x, y, z, 80, 20, rng_(22))
    assert c["spearman_x_y"]["est"] > 0.8
    assert (
        abs(c["partial_x_y_given_z"]["est"]) < 0.1
        and c["partial_x_y_given_z"]["lo"] < 0 < c["partial_x_y_given_z"]["hi"]
    )


def test_detection_summary_and_scenarios():
    end = np.arange(10) * 100
    z = np.array([0, 1, 0, 5, 0, 0, 4, 0, 0, 0.0])
    d = fi.detection_summary(z, end, 400, 3.0)
    assert d["pre_any_alarm"] and d["detected"] and d["delay"] == 200.0
    f = fi.scenario_theta_fn("drift_critical", 100)
    assert f(50)[1] + f(50)[2] == pytest.approx(0.98) and f(1200)[1] + f(1200)[2] == pytest.approx(0.998)
    assert f(0)[0] / (1 - 0.98) == pytest.approx(1.0)  # unconditional variance is held at 1
    with pytest.raises(ValueError):
        fi.scenario_theta_fn("nope", 1)
