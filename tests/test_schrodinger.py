"""Tests for axiom.pde.schrodinger (model analogy: spectra of Fokker-Planck/generator operators)."""

import numpy as np
import pytest

from axiom.core.rng import spawn
from axiom.pde import schrodinger as S

KAPPA, SIG = 0.8, 0.5


def _slope(h, e):
    return np.polyfit(np.log(h), np.log(e), 1)[0]


def test_ou_spectrum_is_n_kappa():
    sp = S.ou_spectrum(KAPPA, SIG, 1600, 6)
    assert abs(sp.eigenvalues[0]) < 1e-4 * KAPPA  # O(h^2) discretisation error of lambda_0, measured ~1e-6
    np.testing.assert_allclose(sp.eigenvalues[1:], KAPPA * np.arange(1, 6), rtol=5e-5)


def test_ou_second_order_eigenvalues_and_eigenfunctions():
    ns = [100, 200, 400, 800]
    hs, ev, ef = [], [], []
    for n in ns:
        sp = S.ou_spectrum(KAPPA, SIG, n, 5)
        hs.append(sp.h)
        ev.append(max(abs(sp.eigenvalues[k] / (k * KAPPA) - 1) for k in range(1, 4)))
        errs = []
        for k in range(1, 4):
            ex = S.ou_exact_eigenfunction(k, KAPPA, SIG, sp.x)
            ex /= np.sqrt((ex**2).sum() * sp.h)
            errs.append(np.sqrt(((np.sign((ex * sp.psi[:, k]).sum()) * ex - sp.psi[:, k]) ** 2).sum() * sp.h))
        ef.append(max(errs))
    # measured slopes 2.00 (see benchmark); window allows for pre-asymptotic variation
    assert 1.85 < _slope(hs, ev) < 2.15
    assert 1.85 < _slope(hs, ef) < 2.15
    assert ef[-1] < 3e-4  # measured 1.1e-4 at n=800 (about 2e-5 * (0.0089/h)^2 scaling)


def test_susy_scheme_has_exact_zero_mode_and_matches_fd():
    L = 9 * SIG / np.sqrt(2 * KAPPA)
    a = S.solve_susy(lambda x: KAPPA * x**2 / 2, -L, L, 800, SIG, 5)
    assert abs(a.eigenvalues[0]) < 1e-9
    np.testing.assert_allclose(a.eigenvalues[1:], KAPPA * np.arange(1, 5), rtol=5e-4)
    b = S.ou_spectrum(KAPPA, SIG, 800, 5)
    np.testing.assert_allclose(a.eigenvalues[1:], b.eigenvalues[1:], rtol=1e-3)


def test_stationary_density_normalised_and_gaussian():
    sp = S.ou_spectrum(KAPPA, SIG, 1000, 3)
    p = S.stationary_density(sp)
    assert p.sum() * sp.h == pytest.approx(1.0, abs=1e-12)
    sd = SIG / np.sqrt(2 * KAPPA)
    exact = np.exp(-(sp.x**2) / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi))
    assert np.abs(p - exact).max() < 1e-4 * exact.max()
    assert S.fp_mode(sp, 1).sum() * sp.h == pytest.approx(0.0, abs=1e-9)  # modes k>=1 carry no mass


def test_relaxation_moments_and_half_life():
    sp = S.ou_spectrum(KAPPA, SIG, 1600, 10)
    x, h = sp.x, sp.h
    m0, v0 = 0.3, 0.02**2
    p0 = np.exp(-((x - m0) ** 2) / (2 * v0)) / np.sqrt(2 * np.pi * v0)
    t = np.linspace(0, 6 / KAPPA, 25)
    mass, mean, var = S.density_moments(x, h, S.evolve_density(sp, p0, t))
    em, ev = S.ou_exact_moments(t, KAPPA, SIG, m0, v0)
    assert np.abs(mass - 1).max() < 1e-4  # mass is conserved up to the O(h^2) lambda_0 error
    assert np.abs(mean - em).max() < 1e-5  # measured 3e-7
    assert np.abs(var - ev).max() < 1e-5
    tf = np.linspace(0, 2 / KAPPA, 4001)
    _, mf, _ = S.density_moments(x, h, S.evolve_density(sp, p0, tf))
    half = tf[np.argmax(mf < 0.5 * m0)]
    assert half == pytest.approx(np.log(2) / KAPPA, abs=2 * (tf[1] - tf[0]))


def test_cir_spectrum_is_n_kappa_with_laguerre_eigenfunctions():
    kap, th, sg = 1.2, 0.04, 0.2
    c = S.cir_spectrum(kap, th, sg, 1600, 5)
    assert abs(c.eigenvalues[0]) < 1e-8
    np.testing.assert_allclose(c.eigenvalues[1:], kap * np.arange(1, 5), rtol=3e-4)  # measured 1.4e-4 at mode 4, O(h^2)
    for k in range(1, 4):
        e = S.cir_exact_eigenfunction(k, kap, th, sg, c.r)
        e /= np.sqrt((c.mass * e**2).sum())
        err = np.sqrt((c.mass * (np.sign((c.mass * e * c.f[:, k]).sum()) * e - c.f[:, k]) ** 2).sum())
        assert err < 5e-3  # measured ~1e-4..1e-3 at this grid
    t = np.linspace(0, 4 / kap, 9)
    mean = S.cir_mean_from_spectrum(c, 0.12, t)
    assert np.abs(mean - (th + (0.12 - th) * np.exp(-kap * t))).max() < 1e-3


def test_cir_requires_feller():
    with pytest.raises(ValueError):
        S.cir_spectrum(1.0, 0.01, 0.5, 100)


def test_box_neumann_and_dirichlet_eigenvalues():
    a, s = 1.0, 0.7
    for bc in ("neumann", "dirichlet"):
        sp = S.solve_schrodinger(lambda x: 0 * x, -a, a, 800, s, 5, bc)
        ex = S.box_eigenvalues_exact(a, s, 5, bc)
        if bc == "neumann":
            assert abs(sp.eigenvalues[0]) < 1e-9
            np.testing.assert_allclose(sp.eigenvalues[1:], ex[1:], rtol=2e-4)
        else:
            np.testing.assert_allclose(sp.eigenvalues, ex, rtol=2e-4)


def test_survival_expansion_matches_exact_series():
    a, s = 1.0, 1.0
    sp = S.solve_schrodinger(lambda x: 0 * x, -a, a, 799, s, 60, "dirichlet")  # x = 0 is a node
    t = np.array([0.1, 0.5, 1.0, 2.0, 3.0])
    assert np.abs(S.box_survival_expansion(sp, 0.0, t) - S.box_survival_exact(t, a, s, 0.0)).max() < 1e-5
    # asymptotics: S ~ (4/pi) exp(-lambda_1 t)
    lam1 = S.box_eigenvalues_exact(a, s, 1, "dirichlet")[0]
    assert S.box_survival_exact(4.0, a, s)[0] == pytest.approx(4 / np.pi * np.exp(-lam1 * 4.0), rel=1e-3)


@pytest.mark.slow
def test_survival_monte_carlo_bridge_vs_naive():
    a, s, dt, N, T = 1.0, 1.0, 4e-3, 100_000, 2.0
    rng = spawn(777, 2)
    tg = np.array([0.5, 1.0, 1.5, 2.0])  # multiples of dt
    exact = S.box_survival_exact(tg, a, s)
    tau_b = S.simulate_exit_times(a, s, 0.0, T, dt, N, rng[0], bridge=True)
    tau_n = S.simulate_exit_times(a, s, 0.0, T, dt, N, rng[1], bridge=False)
    sb = np.array([(tau_b > t + 0.5 * dt).mean() for t in tg])
    sn = np.array([(tau_n > t + 0.5 * dt).mean() for t in tg])
    se = np.sqrt(exact * (1 - exact) / N)
    # bridge: unbiased up to the double-wall term; 4.5 s.e. covers four correlated comparisons (seeded)
    assert np.all(np.abs(sb - exact) < 4.5 * se)
    # naive monitoring is biased high by ~0.58 s sqrt(dt) wall shift: many s.e. away (measured >30 s.e.)
    assert np.all(sn - exact > 10 * se)


def test_double_well_gap_closes_exponentially_kramers():
    s = 1.0
    lam, kr = [], []
    dus = np.array([3.0, 4.0, 5.0, 6.0])
    for du in dus:
        sp = S.solve_susy(lambda x, du=du: du * (x**2 - 1) ** 2, -2.5, 2.5, 2000, s, 3)
        assert abs(sp.eigenvalues[0]) < 1e-8
        lam.append(sp.eigenvalues[1])
        kr.append(S.kramers_gap(du, s))
    lam, kr = np.array(lam), np.array(kr)
    assert np.all(np.diff(lam) < 0)
    slope = np.polyfit(dus, np.log(lam / dus), 1)[0]
    assert slope == pytest.approx(-2.0 / s**2, rel=0.02)  # measured -1.99 (O(s^2/dU) corrections)
    assert np.all(np.abs(lam / kr - 1) < 0.08)  # measured ratios 0.93..0.97, approaching 1


def test_quartic_gap_grid_converged():
    a = S.solve_susy(lambda x: x**4, -4, 4, 1000, 1.0, 3).eigenvalues[1]
    b = S.solve_susy(lambda x: x**4, -4, 4, 2000, 1.0, 3).eigenvalues[1]
    assert a == pytest.approx(b, rel=1e-3)


def test_input_validation():
    with pytest.raises(ValueError):
        S.solve_schrodinger(lambda x: 0 * x, 0, 1, 100, -1.0)
    with pytest.raises(ValueError):
        S.solve_schrodinger(lambda x: 0 * x, 1, 0, 100, 1.0)
    with pytest.raises(ValueError):
        S.solve_schrodinger(lambda x: 0 * x, 0, 1, 100, 1.0, bc="periodic")
    with pytest.raises(ValueError):
        S.solve_schrodinger(lambda x: 0 * x, 0, 1, 4, 1.0)
    with pytest.raises(ValueError):
        S.ou_spectrum(-1.0, 1.0, 100)
    with pytest.raises(ValueError):
        S.simulate_exit_times(1.0, 1.0, 1.5, 1.0, 0.01, 10, np.random.default_rng(0))
    with pytest.raises(ValueError):
        S.box_survival_expansion(S.solve_schrodinger(lambda x: 0 * x, -1, 1, 100, 1.0, 3, "neumann"), 0.0, 1.0)
