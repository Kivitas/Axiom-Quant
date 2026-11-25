"""Tests for gaugeqft: holonomy (known answers on simulated rates) and the toy Feynman-diagram expansion (exact truth). No network."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from axiom.gauge import gaugeqft as G


# ------------------------------------------------------------------ holonomy
def test_no_arbitrage_holonomy_is_zero():
    rng = np.random.default_rng(0)
    phi = np.cumsum(0.01 * rng.standard_normal((50, 6)), axis=0)
    A = G.pure_gauge_log_rates(phi)
    G.check_antisymmetric(A)
    H = G.holonomy(A)
    assert H.shape == (50, 20)
    # telescoping sum: only floating point rounding of O(eps * |phi|) remains
    assert np.max(np.abs(H)) < 1e-14 * max(1.0, np.max(np.abs(phi)))
    # also in rate (not log) space: S_ab S_bc S_ca == 1
    S = np.exp(A)
    assert np.allclose(S[:, 0, 1] * S[:, 1, 2] * S[:, 2, 0], 1.0, atol=1e-13)


def test_gauge_invariance_of_holonomy():
    rng = np.random.default_rng(1)
    phi = rng.standard_normal(5)
    A = G.inject_curvature(G.pure_gauge_log_rates(phi), (0, 1, 2), 0.03)
    chi = rng.standard_normal(5)
    A2 = A + (chi[:, None] - chi[None, :])  # re-gauge (change of numeraire prices)
    assert np.allclose(G.holonomy(A), G.holonomy(A2), atol=1e-14)


def test_injected_curvature_recovered_exactly():
    n, kappa = 6, 0.0123
    rng = np.random.default_rng(2)
    A0 = G.pure_gauge_log_rates(0.1 * rng.standard_normal((10, n)))
    for tri in [(0, 1, 2), (1, 3, 5), (2, 4, 5)]:
        A = G.inject_curvature(A0, tri, kappa)
        G.check_antisymmetric(A)
        H = G.holonomy(A)
        pred = G.predicted_holonomy_shift(n, tri, kappa)
        assert np.allclose(H, pred[None, :], atol=1e-14)
        k = [list(t) for t in G.triangles(n)].index(list(tri))
        assert abs(H[0, k] - kappa) < 1e-14  # the targeted plaquette carries exactly kappa
        assert np.count_nonzero(np.abs(pred) > 0) == n - 2  # edge {a,c} lies in n-2 triangles; all others flat


def test_hodge_split_energy_identity():
    rng = np.random.default_rng(3)
    n = 7
    X = rng.standard_normal((n, n))
    A = X - X.T
    phi, C = G.hodge_split(A)
    assert np.allclose(C, -C.T) and np.allclose(C.sum(axis=1), 0, atol=1e-12)
    # pure gauge has no curl; and sum_{tri} H^2 = n * sum_{a<b} C^2
    assert np.max(np.abs(G.hodge_split(G.pure_gauge_log_rates(rng.standard_normal(n)))[1])) < 1e-13
    lhs = np.sum(G.holonomy(A) ** 2)
    rhs = n * np.sum(np.triu(C, 1) ** 2)
    assert lhs == pytest.approx(rhs, rel=1e-12)


def test_quote_noise_holonomy_std():
    """iid edge noise sigma -> std(H) = sqrt(3) sigma: statistical test with a standard-error tolerance."""
    rng = np.random.default_rng(4)
    sigma, N = 1e-3, 200_000
    e = sigma * rng.standard_normal((N, 3))
    H = e[:, 0] + e[:, 1] + e[:, 2]
    se = G.holonomy_noise_std(sigma) / np.sqrt(2 * N)  # s.e. of a sample std
    assert abs(H.std() - G.holonomy_noise_std(sigma)) < 4 * se


def test_rounding_std_matches_uniform_rounding():
    rng = np.random.default_rng(5)
    x = rng.uniform(1.0, 1.5, 400_000)
    err = np.log(np.round(x, 3)) - np.log(x)
    pred = G.rounding_std(np.array([1.25]), 3)[0]
    assert err.std() == pytest.approx(pred, rel=0.03)


def test_input_validation():
    with pytest.raises(ValueError):
        G.triangles(2)
    with pytest.raises(ValueError):
        G.inject_curvature(np.zeros((3, 3)), (0, 0, 1), 0.1)
    bad = np.zeros((3, 3))
    bad[0, 1] = 1.0
    with pytest.raises(ValueError):
        G.check_antisymmetric(bad)


# ------------------------------------------------------------------ Feynman expansion: coupling series
def test_series_coefficients_known():
    c = G.series_moment(2, 4)
    assert c == [Fraction(1), Fraction(-3), Fraction(24), Fraction(-297), Fraction(4896)]  # <x^2>/G0 exact rationals


def test_wick_enumeration_gives_second_order_coefficient():
    d = G.wick_diagrams_order2()
    assert d["coefficient"] == 24.0 and d["n_connected_pairings"] == 768
    assert sum(d["class_contrib"].values()) == 24.0
    assert d["class_contrib"]["sunset (2 loops, 1PI)"] == 6.0  # symmetry factor 1/6 of the sunset * 36 contractions


def test_series_vs_exact_small_g_and_asymptotic_failure():
    c = G.series_moment(2, 30)
    g = 0.005
    ex = G.exact_moment(g, 2)
    errs = [abs(G.partial_sum(c, g, k) - ex) for k in range(0, 6)]
    assert errs[2] < errs[1] < errs[0]
    # error of order-K truncation is about the first omitted term |c_{K+1}| g^{K+1}
    assert errs[3] == pytest.approx(abs(float(c[4])) * g**4, rel=0.25)
    # divergence: coefficient ratios grow ~ linearly in k (factorial growth), alternating sign
    r = [float(c[k + 1] / c[k]) for k in range(10, 29)]
    assert all(x < 0 for x in r) and abs(r[-1]) > abs(r[0]) * 1.5
    # at g = 0.3 the series is useless at every order beyond ~1: error grows with order
    g = 0.3
    ex = G.exact_moment(g, 2)
    e = [abs(G.partial_sum(c, g, k) - ex) for k in range(1, 30)]
    assert e[-1] > 1e3 * min(e) and e[-1] > 1.0


def test_pade_resums_divergent_series():
    c = G.series_moment(2, 24)
    g = 0.3
    ex = G.exact_moment(g, 2)
    p, q = G.pade(c, 6, 6)
    assert abs(G.pade_eval(p, q, g) - ex) < 1e-3  # Pade [6/6] converges where the truncated series diverges
    # exact arithmetic: q(g) * series(g) has no terms at orders L+1..L+M, i.e. [L/M] reproduces the series through L+M
    for k in range(7, 13):
        assert sum((q[j] * c[k - j] for j in range(0, min(k, 6) + 1)), Fraction(0)) == 0


def test_exact_moment_normalisation_g0():
    assert G.exact_moment(0.0, 2) == pytest.approx(1.0, abs=1e-12)
    assert G.exact_moment(0.0, 4) == pytest.approx(3.0, abs=1e-10)


# ------------------------------------------------------------------ Feynman expansion: loop expansion with a source
def test_tree_is_root_and_one_loop_converges_second_order():
    m, lam, h = 1.0, 1.0, 0.5
    xs = G.tree_solution(m, lam, h)
    assert m * xs + lam * xs**3 == pytest.approx(h, abs=1e-12)
    Ds = np.array([0.04, 0.02, 0.01, 0.005])
    ex = np.array([G.exact_mean(m, lam, h, D) for D in Ds])
    e_tree = np.abs(ex - xs)
    e_loop = np.abs(ex - xs - Ds * G.one_loop_shift(m, lam, h))
    slope_tree = np.polyfit(np.log(Ds), np.log(e_tree), 1)[0]
    slope_loop = np.polyfit(np.log(Ds), np.log(e_loop), 1)[0]
    assert slope_tree == pytest.approx(1.0, abs=0.1)  # tree error is O(D)
    assert slope_loop == pytest.approx(2.0, abs=0.2)  # one-loop error is O(D^2)


def test_loop_expansion_breaks_down_at_bifurcation():
    lam, h, D = 1.0, 0.0, 0.05
    # m -> 0+ : V''(x*) = m -> 0, the one-loop term is not small and Laplace fails; tree error ~ sqrt(D) scale
    e_good = abs(G.exact_mean(1.0, lam, 0.5, D) - G.tree_solution(1.0, lam, 0.5) - D * G.one_loop_shift(1.0, lam, 0.5))
    # h > 0 small with m tiny: the saddle sits where V'' ~ 3 lam x*^2 is small
    m, h2 = 0.01, 0.02
    ex = G.exact_mean(m, lam, h2, D)
    xs = G.tree_solution(m, lam, h2)
    e_bad = abs(ex - xs - D * G.one_loop_shift(m, lam, h2))
    assert e_bad > 20 * e_good and e_bad > 0.1 * abs(ex)
    assert h == 0.0


def test_unstable_tree_rejected():
    with pytest.raises(ValueError):
        G.tree_solution(1.0, -1.0, 0.1)


# ------------------------------------------------------------------ dynamics
def test_autocorr_exact_ou_closed_form():
    ts = np.array([0.0, 0.3, 1.0, 2.5])
    C = G.autocorr_exact(1.3, 0.0, 0.7, ts, n_grid=3001)
    assert np.allclose(C, 0.7 / 1.3 * np.exp(-1.3 * ts), rtol=1e-4)


def test_autocorr_first_order_error_is_second_order():
    ts = np.array([0.5, 1.0, 2.0])
    lams = np.array([0.005, 0.01, 0.02])
    errs = []
    for lam in lams:
        ex = G.autocorr_exact(1.0, lam, 1.0, ts, n_grid=6001)
        errs.append(np.max(np.abs(ex - G.autocorr_first_order(1.0, lam, 1.0, ts))))
    slope = np.polyfit(np.log(lams), np.log(errs), 1)[0]
    assert slope == pytest.approx(2.0, abs=0.25)


def test_autocorr_grid_convergence():
    ts = np.array([0.0, 1.0])
    ref = G.autocorr_exact(1.0, 0.05, 1.0, ts, n_grid=8001)
    e1 = np.abs(G.autocorr_exact(1.0, 0.05, 1.0, ts, n_grid=1000) - ref).max()
    e2 = np.abs(G.autocorr_exact(1.0, 0.05, 1.0, ts, n_grid=2000) - ref).max()
    assert e2 < e1 / 2.5  # second-order finite differences: ~4x per halving of dx


# ------------------------------------------------------------------ Monte Carlo against truth
def test_sde_monte_carlo_matches_exact_stationary_moments():
    m, lam, h, D = 1.0, 0.5, 0.3, 0.5
    t, X = G.simulate_sde(m, lam, h, D, T=12.0, dt=0.005, n_paths=4000, seed=7, record_every=100)
    xs = X[len(t) // 2 :].ravel()  # after burn-in (relaxation time ~1/m); paths are independent at fixed time
    last = X[-1]
    ex_mean = G.exact_mean(m, lam, h, D)
    se = last.std() / np.sqrt(last.size)
    # Euler bias O(dt) ~ 0.005 * O(1); allow 4 s.e. + 0.01 bias budget
    assert abs(last.mean() - ex_mean) < 4 * se + 0.01
    assert xs.size > 0
