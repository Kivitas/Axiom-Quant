"""Known-answer, convergence, conservation and positivity tests for the 1-D Fokker-Planck solver."""

import numpy as np
import pytest
from scipy.stats import chi2

from axiom.pde import fokker_planck as fp

K, TH, S, X0, SD0 = 1.5, 0.5, 0.8, -1.0, 0.3
OU_MU = lambda x, t: K * (TH - x)  # noqa: E731
OU_SG = lambda x, t: np.full_like(x, S)  # noqa: E731
DW_MU = lambda x, t: x - x**3  # noqa: E731
U = lambda x: x**4 / 4 - x**2 / 2  # noqa: E731


def _sg(s):
    return lambda x, t: np.full_like(x, s)


def _l1(g, a, b):
    return float(np.abs(a - b).sum() * g.h)


@pytest.mark.parametrize("scheme", fp.SCHEMES)
def test_ou_transient_matches_exact_gaussian_and_moments(scheme):
    g = fp.Grid(-5, 5, 500)
    p0 = fp.gaussian_cell_average(g, X0, SD0)
    r = fp.solve(OU_MU, OU_SG, p0, g, 1.0, 400, scheme=scheme)
    ex = fp.ou_exact_cell_average(g, 1.0, K, TH, S, X0, SD0)
    assert _l1(g, r.p[-1], ex) < 2e-3
    m, v = fp.ou_moments(1.0, K, TH, S, X0, SD0**2)
    mo = fp.moments(r.x, r.h, r.p[-1])
    assert mo["mean"] == pytest.approx(m, abs=2e-3)
    assert mo["var"] == pytest.approx(v, rel=3e-3)


@pytest.mark.parametrize("scheme", fp.SCHEMES)
def test_ou_stationary_is_gaussian(scheme):
    g = fp.Grid(-5, 5, 400)
    p0 = fp.gaussian_cell_average(g, X0, SD0)
    r = fp.solve(OU_MU, OU_SG, p0, g, 8.0, 400, scheme=scheme)
    ex = fp.gaussian_cell_average(g, TH, S / np.sqrt(2 * K))
    assert _l1(g, r.p[-1], ex) < 2e-3


@pytest.mark.parametrize("scheme", fp.SCHEMES)
def test_reflecting_boundaries_conserve_mass_to_roundoff(scheme):
    g = fp.Grid(-3, 3, 300)
    p0 = fp.gaussian_cell_average(g, -1.0, 0.2)
    # time-dependent, state-dependent coefficients with a jump: still conservative
    mu = lambda x, t: x - x**3 + (0.3 if t >= 1.0 else 0.0)  # noqa: E731
    sg = lambda x, t: (0.4 + 0.2 * (t >= 1.0)) * np.ones_like(x)  # noqa: E731
    r = fp.solve(mu, sg, p0, g, 3.0, 300, scheme=scheme, breakpoints=[1.0])
    assert r.max_mass_drift < 1e-10


@pytest.mark.parametrize("scheme", fp.SCHEMES)
def test_second_order_convergence_in_space_and_time_measured(scheme):
    ns = [40, 80, 160, 320]
    errs = []
    for n in ns:
        g = fp.Grid(-5, 5, n)
        p0 = fp.gaussian_cell_average(g, X0, SD0)
        ex = fp.ou_exact_cell_average(g, 1.0, K, TH, S, X0, SD0)
        errs.append(_l1(g, fp.solve(OU_MU, OU_SG, p0, g, 1.0, 800, scheme=scheme).p[-1], ex))
    slope = np.polyfit(np.log([10.0 / n for n in ns]), np.log(errs), 1)[0]
    assert 1.7 < slope < 2.4, (slope, errs)
    # time: self-convergence on a fixed grid against a much finer step
    g = fp.Grid(-5, 5, 200)
    p0 = fp.gaussian_cell_average(g, X0, SD0)
    ref = fp.solve(OU_MU, OU_SG, p0, g, 1.0, 1280, scheme=scheme).p[-1]
    nts = [5, 10, 20, 40]
    e_t = [_l1(g, fp.solve(OU_MU, OU_SG, p0, g, 1.0, nt, scheme=scheme).p[-1], ref) for nt in nts]
    slope_t = np.polyfit(np.log([1.0 / nt for nt in nts]), np.log(e_t), 1)[0]
    assert 1.7 < slope_t < 2.4, (slope_t, e_t)


def test_double_well_stationary_density_matches_boltzmann_form():
    s = 0.7
    g = fp.Grid(-3, 3, 300)
    p0 = fp.gaussian_cell_average(g, -1.0, 0.2)
    r = fp.solve(DW_MU, _sg(s), p0, g, 60.0, 300, scheme="chang_cooper")
    ex = fp.stationary_exact_cell_average(g, U, s)
    assert _l1(g, r.p[-1], ex) < 2e-3
    # the discrete Chang-Cooper equilibrium is a fixed point of the time stepper
    eq = fp.discrete_stationary(g, DW_MU, _sg(s), "chang_cooper")
    r2 = fp.solve(DW_MU, _sg(s), eq, g, 5.0, 50, scheme="chang_cooper")
    assert np.abs(r2.p[-1] - eq).max() < 1e-9 * eq.max()


def test_central_scheme_goes_negative_at_high_peclet_and_chang_cooper_does_not():
    s = 0.45
    g = fp.Grid(-3, 3, 60)
    assert fp.max_cell_peclet(g, DW_MU, _sg(s)) > 2
    p0 = fp.gaussian_cell_average(g, -1.0, 0.2)
    rc = fp.solve(DW_MU, _sg(s), p0, g, 2.0, 1000, scheme="central", theta=1.0)
    rcc = fp.solve(DW_MU, _sg(s), p0, g, 2.0, 1000, scheme="chang_cooper", theta=1.0)
    assert rc.min_density < -1e-4  # measured ~ -1e-3..-1e-2 at this Peclet number
    assert rcc.min_density >= 0.0  # M-matrix: exactly non-negative up to solver round-off
    assert fp.discrete_stationary(g, DW_MU, _sg(s), "central").min() < 0
    assert fp.discrete_stationary(g, DW_MU, _sg(s), "chang_cooper").min() > 0
    assert rc.max_mass_drift < 1e-10 and rcc.max_mass_drift < 1e-10  # negativity is not a mass leak


def test_absorbing_survival_matches_cosine_series():
    b, D, sd0 = 3.0, 0.5, 0.1
    g = fp.Grid(-b, b, 600)
    p0 = fp.gaussian_cell_average(g, 0.0, sd0)
    zero = lambda x, t: np.zeros_like(x)  # noqa: E731
    r = fp.solve(zero, _sg(1.0), p0, g, 2.0, 400, bc="absorbing")
    assert r.mass[-1] == pytest.approx(fp.absorbing_survival_exact(2.0, D, b, sd0), abs=5e-5)
    assert np.all(np.diff(r.mass) <= 1e-12)  # survival is non-increasing


def test_montecarlo_agrees_with_fp_within_sampling_noise():
    # seeded; principled test: chi-square of histogram counts against N * FP bin probabilities (alpha = 1e-3)
    s, T, N = 0.7, 2.0, 60_000
    g = fp.Grid(-3, 3, 240)
    p0 = fp.gaussian_cell_average(g, -1.0, 0.3)
    r = fp.solve(DW_MU, _sg(s), p0, g, T, 400, scheme="chang_cooper")
    rng = np.random.default_rng(12345)
    x0 = -1.0 + 0.3 * rng.standard_normal(N)
    xT = fp.euler_maruyama_paths(DW_MU, _sg(s), x0, T, 800, rng, -3, 3)
    agg = 8
    counts, _ = np.histogram(xT, bins=g.faces[::agg])
    prob = r.p[-1].reshape(-1, agg).sum(axis=1) * g.h
    exp = N * prob / prob.sum()
    k = exp >= 10
    stat = float(((counts[k] - exp[k]) ** 2 / exp[k]).sum())
    assert chi2.sf(stat, k.sum() - 1) > 1e-3, (stat, k.sum())


def test_rannacher_start_is_accepted_and_conservative():
    g = fp.Grid(-5, 5, 200)
    p0 = fp.gaussian_cell_average(g, X0, 0.05)
    r = fp.solve(OU_MU, OU_SG, p0, g, 1.0, 20, rannacher=2)
    assert r.max_mass_drift < 1e-10


def test_input_validation():
    g = fp.Grid(-1, 1, 20)
    p0 = np.ones(20) / 2.0
    good = dict(mu=OU_MU, sigma=OU_SG, p0=p0, grid=g, T=1.0, nt=10)
    with pytest.raises(ValueError, match="scheme"):
        fp.solve(**good, scheme="upwind")
    with pytest.raises(ValueError, match="bc"):
        fp.solve(**good, bc="periodic")
    with pytest.raises(ValueError, match="theta"):
        fp.solve(**good, theta=0.2)
    with pytest.raises(ValueError, match="p0"):
        fp.solve(**{**good, "p0": np.ones(7)})
    with pytest.raises(ValueError, match="sigma"):
        fp.solve(**{**good, "sigma": lambda x, t: np.zeros_like(x)})
    with pytest.raises(ValueError, match="T > 0"):
        fp.solve(**{**good, "T": -1.0})
    with pytest.raises(ValueError, match="xmax"):
        fp.solve(**{**good, "grid": fp.Grid(1, -1, 20)})


def test_bernoulli_function_limits():
    z = np.array([-800.0, -1e-9, 0.0, 1e-9, 1e-3, 5.0, 800.0])
    b = fp.bernoulli(z)
    assert b[2] == 1.0 and np.all(np.isfinite(b))
    assert b[0] == pytest.approx(800.0) and b[-1] == pytest.approx(0.0, abs=1e-300)
    assert b[5] == pytest.approx(5.0 / np.expm1(5.0))


def test_count_modes():
    x = np.linspace(-3, 3, 400)
    p = np.exp(-((x + 1) ** 2) / 0.1) + np.exp(-((x - 1) ** 2) / 0.1)
    assert fp.count_modes(p) == 2
    assert fp.count_modes(np.exp(-(x**2) / 0.5)) == 1
