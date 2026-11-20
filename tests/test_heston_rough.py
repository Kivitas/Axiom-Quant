import numpy as np
import pytest

from axiom.core.rng import spawn
from axiom.pricing import bs
from axiom.stochastic import heston as hs
from axiom.stochastic import rough as rb


def test_heston_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    p = hs.HestonParams(kappa=2.0, theta=0.04, xi=1e-4, rho=-0.5, v0=0.04)
    assert hs.call_price(100, 100, 0.03, 1.0, p) == pytest.approx(bs.call(100, 100, 0.03, 0.2, 1.0), abs=1e-4)


def test_heston_forward_and_lower_bound_from_characteristic_function():
    p = hs.HestonParams(kappa=1.5, theta=0.05, xi=0.5, rho=-0.7, v0=0.04)
    S0, K, r, T = 100.0, 95.0, 0.02, 1.5
    c = hs.call_price(S0, K, r, T, p)
    # forward is exactly S0 e^{rT}: E[S_T] from the same CF at u=-i
    f = hs._cf(-1j, T, r, p, S0).real
    assert f == pytest.approx(S0 * np.exp(r * T), rel=1e-10)
    assert c > max(S0 - K * np.exp(-r * T), 0.0) - 1e-9


@pytest.mark.slow
def test_heston_cf_price_matches_monte_carlo():
    p = hs.HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    S0, K, r, T = 100.0, 100.0, 0.03, 1.0
    exact = hs.call_price(S0, K, r, T, p)
    rng = spawn(51, 1)[0]
    est = []
    for steps in (50, 200):
        est.append(hs.mc_call(S0, K, r, T, p, 400_000, steps, rng))
    (m1, se1), (m2, se2) = est
    assert abs(m2 - exact) < 4 * se2 + 0.02  # Euler discretisation bias allowance at 200 steps
    assert abs(m2 - exact) <= abs(m1 - exact) + 4 * np.hypot(se1, se2)  # finer steps are not worse


def test_volterra_covariance_diagonal_and_positive_definite():
    n, T, H = 24, 1.0, 0.1
    C = rb.volterra_joint_cov(n, T, H)
    t = np.arange(1, n + 1) * T / n
    np.testing.assert_allclose(np.diag(C)[:n], t ** (2 * H), rtol=1e-12)
    np.testing.assert_allclose(C, C.T, atol=1e-14)
    assert np.linalg.eigvalsh(C).min() > -1e-10


def test_rbergomi_variance_is_a_martingale_and_spot_discounts_correctly():
    m = rb.RoughBergomi(n_steps=32, T=1.0, H=0.1, eta=1.5, rho=-0.9, xi0=0.04)
    rng = spawn(52, 1)[0]
    S, V = m.simulate(300_000, 100.0, 0.02, rng)
    # E[V_t] = xi0 for all t (exact property of the lognormal form with the compensator)
    for col in (0, 7, 15, 31):
        se = V[:, col].std(ddof=1) / np.sqrt(len(V))
        assert abs(V[:, col].mean() - 0.04) < 5 * se
    # discounted spot is a martingale (up to the Euler step): E[S_T] = S0 e^{rT}
    ST = S[:, -1]
    assert abs(ST.mean() - 100.0 * np.exp(0.02)) < 5 * ST.std(ddof=1) / np.sqrt(len(ST)) + 0.1


def test_roughness_estimator_recovers_hurst_exponent():
    for H in (0.1, 0.3):
        m = rb.RoughBergomi(n_steps=128, T=1.0, H=H, eta=1.0, rho=0.0, xi0=0.04)
        WH, _ = m.sample_gaussians(4000, spawn(53, 1)[0])
        est = rb.simulate_fbm_increments_var_scaling_H(WH, dt=1.0 / 128)
        assert est == pytest.approx(H, abs=0.04), (H, est)
