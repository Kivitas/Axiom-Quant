import numpy as np
import pytest

from axiom.core.rng import spawn
from axiom.pde import cn
from axiom.pricing import bs

S0, K, r, sig, T = 100.0, 100.0, 0.05, 0.2, 1.0


def test_cn_matches_black_scholes_closed_form():
    price, _, _ = cn.call_price(S0, K, r, sig, T, nx=1600, nt=800)
    assert price == pytest.approx(bs.call(S0, K, r, sig, T), abs=2e-4)


def test_second_order_convergence_in_h_and_dt():
    exact = bs.call(S0, K, r, sig, T)
    levels = [(100 * 2**k, 50 * 2**k) for k in range(5)]
    errs = np.array([abs(cn.call_price(S0, K, r, sig, T, nx=nx, nt=nt)[0] - exact) for nx, nt in levels])
    h = 1.0 / np.array([nx for nx, _ in levels])
    slope = np.polyfit(np.log(h), np.log(errs), 1)[0]
    assert 1.7 < slope < 2.4, (slope, errs)


def test_out_of_the_money_node_off_grid_still_accurate():
    # strike not at a node: the kink sits between nodes, convergence is still near second order thanks to Rannacher
    exact = bs.call(S0, 110.0, r, sig, T)
    price, _, _ = cn.call_price(S0, 110.0, r, sig, T, nx=1600, nt=800)
    assert price == pytest.approx(exact, abs=1e-3)


def test_rannacher_removes_kink_oscillations():
    x, u = cn.price_grid(
        lambda S: np.maximum(S - K, 0.0),
        np.log(S0),
        r,
        T,
        lambda S, t: np.full_like(S, sig),
        half_width=1.6,
        nx=400,
        nt=20,
        lower_bc=lambda xm, tau: 0.0,
        upper_bc=lambda xM, tau: np.exp(xM) - K * np.exp(-r * tau),
        rannacher_steps=2,
    )
    x2, u2 = cn.price_grid(
        lambda S: np.maximum(S - K, 0.0),
        np.log(S0),
        r,
        T,
        lambda S, t: np.full_like(S, sig),
        half_width=1.6,
        nx=400,
        nt=20,
        lower_bc=lambda xm, tau: 0.0,
        upper_bc=lambda xM, tau: np.exp(xM) - K * np.exp(-r * tau),
        rannacher_steps=0,
    )
    S = np.exp(x)
    ref = bs.call(S, K, r, sig, T)
    mask = (S > 80) & (S < 125)
    assert np.abs(u - ref)[mask].max() < np.abs(u2 - ref)[mask].max()


def test_feynman_kac_pde_equals_monte_carlo_for_local_volatility():
    """PDE value vs expectation over simulated paths for sigma(S) = 0.25 (100/S)^0.3 (a CEV-type local vol)."""

    def sigma_fn(S, t):
        return 0.25 * (100.0 / S) ** 0.3

    pde_price, _, _ = cn.call_price(S0, K, r, 0.25, T, nx=1200, nt=600, sigma_fn=sigma_fn, width_stds=9.0)

    steps, N = 400, 1_000_000
    dt = T / steps
    rng = spawn(41, 1)[0]
    x = np.full(N, np.log(S0))
    for _ in range(steps):
        s = 0.25 * (100.0 / np.exp(x)) ** 0.3
        x += (r - 0.5 * s**2) * dt + s * np.sqrt(dt) * rng.standard_normal(N)
    pay = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0)
    mc, se = pay.mean(), pay.std(ddof=1) / np.sqrt(N)
    # statistical error plus a first-order time-discretisation allowance of the Euler scheme (O(dt))
    assert abs(pde_price - mc) < 4 * se + 0.02, (pde_price, mc, se)
