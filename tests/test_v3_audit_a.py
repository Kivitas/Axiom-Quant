"""Numerical audit of pricing, stochastic, risk and execution (v0.3): regressions, plus a few neighbouring regimes as guards.

References are independent of the code under test: quadrature, another inversion formula, scipy fits, exact sums.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, stats

from axiom.execution import almgren_chriss as ac
from axiom.pricing import american_and_exotics as amex
from axiom.pricing.fourier_and_surfaces import lewis_call
from axiom.risk import tail_and_backtests as tb
from axiom.stochastic import hawkes, heston
from axiom.stochastic import jumps_and_svj as js


# ------------------------------------------------------------------------------------------- Heston / Bates / Kou (COS)
def _heston_cumulants_mp(T, k, th, xi, rho, v0):
    """c1, c2 of ln(S_T/S_0) at r = q = 0: central differences of the log cf (Albrecher form) at 40 digits."""
    with mp.workdps(40):
        T, k, th, xi, rho, v0 = (mp.mpf(float(a)) for a in (T, k, th, xi, rho, v0))

        def psi(u):
            iu = mp.mpc(0, u)
            b = k - rho * xi * iu
            d = mp.sqrt(b * b + xi**2 * (iu + u * u))
            g, e = (b - d) / (b + d), mp.exp(-d * T)
            return (k * th * ((b - d) * T - 2 * mp.log((1 - g * e) / (1 - g))) + v0 * (b - d) * (1 - e) / (1 - g * e)) / xi**2

        h = mp.mpf("1e-6")  # psi(0) = 0
        return float(mp.im(psi(h) - psi(-h)) / (2 * h)), float(-mp.re(psi(h) + psi(-h)) / h**2)


@pytest.mark.parametrize("args", [
    (1.0, 2.0, 0.04, 0.4, -0.5, 0.04), (1.0, 0.05, 0.04, 0.4, -0.7, 0.04), (0.5, 0.3, 0.05, 0.8, -0.7, 0.04),
    (1.0, 0.499, 0.04, 0.4, -0.7, 0.04), (1.0, 0.501, 0.04, 0.4, -0.7, 0.04), (10.0, 15.0, 0.04, 5.0, 0.9, 0.3),
    (1.0, 1e-10, 0.04, 0.4, -0.7, 0.04),
])
def test_heston_cumulants_match_the_characteristic_function(args):
    got = js._heston_cumulants(args[0], 0.0, 0.0, heston.HestonParams(*args[1:]))
    assert got == pytest.approx(_heston_cumulants_mp(*args), rel=1e-7)


@pytest.mark.parametrize("kappa", [0.0, 1e-6, 0.05, 0.3])
def test_bates_call_at_slow_mean_reversion_equals_heston_integral(kappa):
    p = js.BatesParams(kappa, 0.04, 0.4, -0.7, 0.04, 0.0, 0.0, 0.0)
    K = np.array([80.0, 100.0, 120.0])
    ref = [heston.call_price(100.0, k, 0.03, 1.0, p.heston) for k in K]
    np.testing.assert_allclose(js.bates_call(100.0, K, 0.03, 1.0, p), ref, atol=1e-6)


@pytest.mark.parametrize("T", [1.0, 10.0])
def test_bates_call_truncation_covers_heavy_heston_tails(T):
    p = js.BatesParams(0.5, 0.04, 1.0, -0.9, 0.04, 0.0, 0.0, 0.0)
    ref = [heston.call_price(100.0, k, 0.03, T, p.heston) for k in (80.0, 100.0, 120.0)]
    np.testing.assert_allclose(js.bates_call(100.0, np.array([80.0, 100.0, 120.0]), 0.03, T, p), ref, atol=1e-6)


def test_heston_cf_is_one_at_zero_without_mean_reversion():
    p = heston.HestonParams(0.0, 0.04, 0.4, -0.7, 0.04)
    assert heston._cf(np.array([0.0]), 1.0, 0.03, p, 100.0)[0] == pytest.approx(1.0)


def test_calibrate_heston_recovers_slow_mean_reversion():
    true = heston.HestonParams(0.3, 0.05, 0.8, -0.7, 0.04)
    K, T = np.tile([80.0, 90.0, 100.0, 110.0, 120.0], 4), np.repeat([0.1, 0.5, 1.0, 3.0], 5)
    px = np.array([heston.call_price(100.0, k, 0.02, t, true) for k, t in zip(K, T, strict=True)])
    fit, info = js.calibrate_heston(K, T, px, 100.0, 0.02)
    assert info["rmse"] < 5e-3  # was 0.033
    assert (fit.kappa, fit.theta) == pytest.approx((true.kappa, true.theta), rel=0.05)  # was 0.443, 0.0396


@pytest.mark.parametrize(("sigma", "lam", "T"), [(0.05, 1.0, 1 / 252), (0.05, 1.0, 5 / 252), (0.05, 5.0, 0.1), (0.1, 5.0, 1 / 252)])
def test_kou_call_default_terms_are_converged(sigma, lam, T):
    p = js.KouParams(sigma, lam, 0.4, 10.0, 5.0)
    ref = lewis_call(lambda u: js.kou_cf(u, T, 0.03, p, 100.0), 100.0, 100.0, 0.03, T)
    assert js.kou_call_cos(100.0, 100.0, 0.03, T, p) == pytest.approx(ref, abs=2e-4)


# --------------------------------------------------------------------------------------------------------------- Hawkes
@pytest.mark.parametrize("gap", [1e-7, 1e-9, 1e-11, 0.0, 1e-3, 0.4])
def test_hawkes_expected_count_near_criticality(gap):
    alpha, T = 1.0 - gap, 10.0
    g = 1.0 - alpha
    rate = lambda t: 1.0 + alpha * (t if g == 0.0 else -math.expm1(-g * t) / g)  # noqa: E731  m' = alpha mu - g (m - mu)
    assert hawkes.expected_count(1.0, alpha, 1.0, T) == pytest.approx(integrate.quad(rate, 0.0, T)[0], rel=1e-10)


def test_hawkes_intensity_with_integer_baseline():
    times, grid = np.array([1.0, 2.5]), np.array([0.5, 1.5, 3.0])
    ref = [1 + sum(0.8 * math.exp(-1.6 * (t - s)) for s in times if s < t) for t in grid]
    np.testing.assert_allclose(hawkes.intensity_at(grid, times, 1, 0.8, 1.6), ref, rtol=1e-12)


# ------------------------------------------------------------------------------------------------------- Almgren-Chriss
@pytest.mark.parametrize("u", [2.1e-8, 1e-7, 1e-6, 9e-5, 1.1e-4])
def test_almgren_chriss_continuous_closed_form_at_low_urgency(u):
    X, T, sigma, eta = 1e6, 5.0, 0.95, 2.5e-6
    k = u / T
    var = sigma**2 * X**2 * integrate.quad(lambda t: (math.sinh(k * (T - t)) / math.sinh(u)) ** 2, 0.0, T, epsrel=1e-12)[0]
    cost = eta * X**2 * integrate.quad(lambda t: (k * math.cosh(k * (T - t)) / math.sinh(u)) ** 2, 0.0, T, epsrel=1e-12)[0]
    got = ac.cost_variance_closed_continuous(X, T, sigma, 0.0, eta, 0.0, k)
    assert got == pytest.approx((cost, var), rel=1e-6)


@pytest.mark.parametrize("u", [1e-7, 1e-6, 1e-5])
def test_almgren_chriss_discrete_closed_form_at_low_urgency(u):
    base = dict(X=1e6, T=5.0, N=5, sigma=0.95, gamma=2.5e-7, eta=2.5e-6, eps=0.0625)
    lam = (u / 5.0) ** 2 * ac.ACParams(lam=0.0, **base).eta_t / 0.95**2
    p = ac.ACParams(lam=lam, **base)
    x = ac.discrete_trajectory(p)
    assert ac.cost_variance_closed_discrete(p) == pytest.approx(ac.cost_variance(p, x), rel=1e-6)


# --------------------------------------------------------------------------------------------------------- Extreme value
@pytest.mark.parametrize(("loc", "scale", "xi", "seed"), [(0.0, 1.0, 0.6, 1), (0.03, 0.01, 0.6, 2), (0.03, 0.01, 0.75, 3), (0.03, 0.01, 0.4, 4)])
def test_fit_gev_reaches_the_maximum_for_heavy_tails(loc, scale, xi, seed):
    x = stats.genextreme.rvs(-xi, loc=loc, scale=scale, size=150, random_state=seed)
    fit = tb.fit_gev(x)
    ref = max(stats.genextreme.logpdf(x, *stats.genextreme.fit(x, c, loc=np.median(x), scale=stats.iqr(x) / 1.5)).sum()
              for c in (-0.6, -0.2, 0.01))
    own = stats.genextreme.logpdf(x, -fit["xi"], fit["mu"], fit["sigma"]).sum()
    assert fit["loglik"] == pytest.approx(own, abs=1e-6)
    assert own >= ref - 1e-4
    assert fit["xi"] == pytest.approx(xi, abs=0.35)


def test_fit_gev_is_equivariant_under_a_change_of_units():
    x = stats.genextreme.rvs(-0.3, size=120, random_state=0)
    a, b = tb.fit_gev(x), tb.fit_gev(5.0 + 1e-3 * x)
    assert b["xi"] == pytest.approx(a["xi"], abs=1e-5)
    assert (b["sigma"], b["se_sigma"], b["se_mu"]) == pytest.approx(tuple(1e-3 * a[k] for k in ("sigma", "se_sigma", "se_mu")), rel=1e-3)


@pytest.mark.parametrize(("xi", "seed"), [(-0.3, 0), (-0.35, 1), (-0.13, 58)])
def test_fit_gpd_mle_reaches_the_maximum_for_short_tails(xi, seed):
    y = stats.genpareto.rvs(xi, scale=0.02, size=800, random_state=seed)
    c, _, s = stats.genpareto.fit(y, xi, floc=0.0, scale=0.02)
    assert tb.fit_gpd_mle(y)["loglik"] >= stats.genpareto.logpdf(y, c, 0.0, s).sum() - 1e-5


@pytest.mark.parametrize("xi", [9e-7, -9e-7])
def test_gpd_likelihood_is_first_order_correct_near_zero_shape(xi):
    y = np.random.default_rng(0).standard_exponential(1000)
    ref = (1.0 + 1.0 / xi) * np.log1p(xi * y).sum()
    assert tb._gpd_nll_and_grad(np.array([xi, 0.0]), y)[0] == pytest.approx(ref, abs=1e-6)


# ------------------------------------------------------------------------------------------------ American put, r < 0
def test_psor_put_with_negative_rate_has_the_european_lower_boundary():
    r, T = -0.2, 5.0  # never exercised early, so deep in the money the value is K exp(-rT) - S, not K - S
    res = amex.psor_american(100.0, 100.0, r, 0.2, T, "put", nx=60, nt=40)
    assert res.values[0] == pytest.approx(100.0 * math.exp(-r * T) - res.grid_S[0], rel=1e-9)
    assert math.isnan(res.exercise_boundary[-1])


def test_psor_put_with_negative_rate_and_dividend_has_no_negative_boundary():
    res = amex.psor_american(100.0, 100.0, -0.02, 0.2, 1.0, "put", q=0.03, nx=40, nt=20)
    assert math.isnan(res.exercise_boundary[-1])  # was r K / q = -66.7
