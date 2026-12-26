"""Numerical audit (econometrics, macro, rmt, statphys): each test failed before the matching fix.

References are independent of the code under test: closed forms, statsmodels / arch, ODE integration, or the
invariance of an estimator to the units of the data."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm

from axiom.econometrics import causal, diagnostics_panel, garch, iv_gmm, kalman, vol_multivariate
from axiom.macro import growth_and_open as go
from axiom.rmt.core import mp_cdf, mp_edges
from axiom.statphys.noneq_langevin import crooks_test


# ------------------------------------------------------------------------------------------------ GARCH units
@pytest.fixture(scope="module")
def garch_y():
    y, _ = garch.simulate_garch("garch", {"mu": 0.05, "omega": 0.03, "alpha": 0.08, "beta": 0.9}, 2000, np.random.default_rng(1))
    return y


@pytest.fixture(scope="module")
def garch_t_y():
    th = {"mu": 0.05, "omega": 0.03, "alpha": 0.08, "beta": 0.9, "nu": 6.0}
    return garch.simulate_garch("garch", th, 2000, np.random.default_rng(1), dist="t")[0]


@pytest.mark.parametrize("dist", ["normal", "t"])
@pytest.mark.parametrize("scale", [1e-4, 1e-2, 1e2])
def test_garch_fit_and_se_match_arch_in_any_units(garch_y, garch_t_y, dist, scale):
    arch = pytest.importorskip("arch")
    garch_y = garch_t_y if dist == "t" else garch_y
    ref = arch.arch_model(garch_y, mean="Constant", vol="GARCH", p=1, q=1, dist=dist).fit(disp="off", options={"ftol": 1e-12})
    f = garch.fit_garch(garch_y * scale, "garch", dist)
    unit = np.array([scale, scale**2, 1.0, 1.0] + ([1.0] if dist == "t" else []))
    assert f.converged
    assert f.loglik + garch_y.size * np.log(scale) == pytest.approx(ref.loglikelihood, abs=0.02)
    np.testing.assert_allclose((f.theta / unit)[1:4], ref.params.to_numpy()[1:4], rtol=0.02)
    np.testing.assert_allclose((f.se_robust / unit)[1:4], ref.std_err.to_numpy()[1:4], rtol=0.05)


def test_egarch_and_gjr_are_unit_equivariant(garch_y):
    s = 1e-2
    a, b = (garch.fit_garch(garch_y * k, "gjr", "normal") for k in (1.0, s))
    np.testing.assert_allclose(b.theta / [s, s * s, 1, 1, 1], a.theta, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(b.se_robust / [s, s * s, 1, 1, 1], a.se_robust, rtol=1e-4)
    a, b = (garch.fit_garch(garch_y * k, "egarch", "normal") for k in (1.0, s))
    beta = a.params["beta"]
    assert b.params["omega"] == pytest.approx(a.params["omega"] + (1 - beta) * np.log(s * s), abs=1e-6)
    np.testing.assert_allclose(b.theta[2:], a.theta[2:], atol=1e-6)
    np.testing.assert_allclose(b.se_robust[2:], a.se_robust[2:], rtol=5e-4)  # numerical Hessian: 1.02e-4 on an Intel Mac
    # a start in the units of the data must be honoured: a refit from the optimum stays there
    c = garch.fit_garch(garch_y * s, "egarch", "normal", start=b.theta, compute_se=False)
    np.testing.assert_allclose(c.theta, b.theta, atol=2e-3)


@pytest.mark.parametrize("demean", [True, False])
def test_dcc_is_unit_free(demean):
    rng = np.random.default_rng(4)
    r = np.column_stack([garch.simulate_garch("garch", {"mu": 0.0, "omega": 0.05, "alpha": 0.08, "beta": 0.87}, 700, rng)[0] for _ in range(2)])
    r[:, 1] = 0.6 * r[:, 0] + 0.8 * r[:, 1]
    a, b = (vol_multivariate.dcc_garch_fit(r * k, demean=demean) for k in (1.0, 1e-3))
    assert b.loglik == pytest.approx(a.loglik, abs=1e-4)
    np.testing.assert_allclose(b.cond_vol / 1e-3, a.cond_vol, rtol=1e-4)


# ------------------------------------------------------------------------------------------------ state space
def test_diffuse_mle_does_not_depend_on_level_or_units():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.standard_normal(300) * 0.5) + rng.standard_normal(300)
    ref = sm.tsa.UnobservedComponents(y, "llevel").fit(disp=0).params
    for level, unit in ((0.0, 1.0), (1000.0, 100.0), (1000.0, 1e4), (20.0, 1e-3)):
        data = (y + level) * unit
        f = kalman.fit_mle(kalman.LocalLevel(), data)
        np.testing.assert_allclose(f.theta / unit**2, ref, rtol=2e-3)
        # the fitted model must also filter the raw data: smoothed level close to the data, not shrunk to 0
        sm_level = kalman.kalman_smoother(f.ssm, data).a[:, 0]
        assert np.max(np.abs(sm_level - data)) < 4 * unit


# ------------------------------------------------------------------------------------------------ causal / panel / IV
def test_sun_abraham_se_accounts_for_shared_controls():
    n, T = 60, 8
    unit, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    g = np.where(np.arange(n) < 10, 0, np.where(np.arange(n) < 35, 3, 5)).astype(float)[unit]
    rng = np.random.default_rng(0)
    y = rng.standard_normal(n)[unit] + rng.standard_normal(n * T)
    out = causal.sun_abraham(y, unit, t, g)
    # Reference: IW(1) is one linear combination of the two cohort coefficients, so its CR1 SE can be read off
    # a reparametrised regression in which it is itself a coefficient (equal cohort shares, w = 1/2).
    cells = [(c, e) for c in (3, 5) for e in range(-c, T - c) if e != -1]
    D = {c: ((g == c[0]) & (t - g == c[1])).astype(float) for c in cells}
    cols = [2 * D[(3, 1)], D[(5, 1)] - D[(3, 1)]] + [D[c] for c in cells if c[1] != 1]
    X = np.column_stack(cols + [unit == u for u in range(n)] + [t == s for s in range(1, T)]).astype(float)
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    S = np.stack([X[unit == u].T @ (y - X @ b)[unit == u] for u in range(n)])
    k = X.shape[1] - (n - 1)  # unit dummies nested in the unit clusters are not counted
    V = n / (n - 1) * (y.size - 1) / (y.size - k) * XtXi @ S.T @ S @ XtXi
    assert out["event_study"][1] == pytest.approx(b[0], abs=1e-9)
    assert out["event_study_se"][1] == pytest.approx(np.sqrt(V[0, 0]), rel=1e-8)


@pytest.mark.parametrize("n_boot", [0, 20])
def test_callaway_santanna_single_unit_cohort_has_no_se(n_boot):
    n, T = 30, 6
    unit, t = np.repeat(np.arange(n), T), np.tile(np.arange(T), n)
    g = np.where(np.arange(n) == 0, 3, np.where(np.arange(n) < 12, 4, 0)).astype(float)
    out = causal.callaway_santanna(np.random.default_rng(1).standard_normal(n * T), unit, t, g[unit], n_boot=n_boot)
    assert np.isfinite(out["att_gt"][(3.0, 4.0)]) and np.isnan(out["se_gt"][(3.0, 4.0)])
    assert np.isfinite(out["se_gt"][(4.0, 5.0)])


@pytest.mark.parametrize("scale", [1e-5, 1.0, 1e3, 1e9])
def test_synthetic_control_weights_in_any_units(scale):
    rng = np.random.default_rng(2)
    f = np.cumsum(rng.standard_normal((40, 2)), axis=0)
    D = 50 + f @ rng.uniform(0, 1, (2, 5)) + 0.05 * rng.standard_normal((40, 5))
    w = np.array([0.6, 0.0, 0.4, 0.0, 0.0])
    out = causal.synthetic_control(scale * (D @ w), scale * D, pre_periods=30, placebo_test=False)
    np.testing.assert_allclose(out["weights"], w, atol=2e-3)


def test_hausman_statistic_is_unit_free():
    rng = np.random.default_rng(5)
    ent = np.repeat(np.arange(50), 6)
    a = rng.standard_normal(50)[ent]
    X = rng.standard_normal((300, 2)) + 0.7 * a[:, None]
    y = X @ [1.0, -0.5] + a + rng.standard_normal(300)
    base = diagnostics_panel.panel_fe_re(y, X, ent)
    for sy, sx in ((1.0, 1e6), (1e-5, 1.0), (1e4, 1e-3)):
        out = diagnostics_panel.panel_fe_re(y * sy, X * sx, ent)
        assert out["hausman_df"] == base["hausman_df"] == 2
        assert out["hausman_stat"] == pytest.approx(base["hausman_stat"], rel=1e-5)


def test_robust_2sls_j_test_has_nominal_size():
    """Valid instruments, heteroskedastic errors: 5% test, 600 draws, MC sd 0.9% (was about 12%)."""
    rng = np.random.default_rng(6)
    rej, n = [], 400
    for _ in range(600):
        Z = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
        v = rng.standard_normal(n)
        x = Z[:, 1:] @ [0.5, 0.3, 0.3] + v
        y = 1 + x + (0.6 * v + rng.standard_normal(n)) * np.exp(0.6 * Z[:, 1])
        rej.append(iv_gmm.iv_2sls(y, np.column_stack([np.ones(n), x]), Z, "hc1").hansen_p < 0.05)
    assert np.mean(rej) < 0.05 + 3 * 0.009


# ------------------------------------------------------------------------------------------------ macro
@pytest.mark.parametrize("phi,lam,delta", [(0.5, 1.0, 0.3), (1.0, 0.5, 0.2), (0.2, 2.0, 0.8)])
def test_dornbusch_solves_its_own_linear_system(phi, lam, delta):
    """y = delta(e-p), r = (phi y - (m-p))/lam, dp = y, de = r: the reported jump must lie on the stable path."""
    dm = 0.05
    t = np.linspace(0, 6, 13)
    out = go.dornbusch_overshoot(dm, delta=delta, lambda_m=lam, phi=phi, t_grid=t)
    A = np.array([[-delta, delta], [(1 - phi * delta) / lam, phi * delta / lam]])  # state (p, e) minus the long run
    x0 = np.array([-dm, out["de_impact"] - dm])
    path = np.array([expm(A * s) @ x0 for s in t]) + dm
    np.testing.assert_allclose(out["p_path"], path[:, 0], atol=1e-8)
    np.testing.assert_allclose(out["e_path"], path[:, 1], atol=1e-8)


def test_dornbusch_without_income_effect_satisfies_uip():
    """phi = 0: overshoot 1 + 1/(lam theta) with de = theta (e_long - e), so the jump matches r = -dm/lam."""
    out = go.dornbusch_overshoot(0.05, theta=0.5, lambda_m=2.0, delta=0.3, phi=0.0)
    assert -out["speed"] * (out["de_impact"] - out["de_long"]) == pytest.approx(-0.05 / 2.0, rel=1e-12)


@pytest.mark.parametrize("theta,mult", [(0.5, 4.0), (1.0, 4.0), (2.0, 10.0)])
def test_rck_saddle_path_from_far_above_steady_state(theta, mult):
    ss = go.rck_steady_state(theta=theta)
    ks, cs = ss["k_star"], ss["c_star"]
    a, d, rho, n, g = 0.33, 0.05, 0.03, 0.01, 0.02
    J = np.array([[a * ks ** (a - 1) - n - g - d, -1.0], [cs / theta * a * (a - 1) * ks ** (a - 2), 0.0]])
    w, V = (np.real(m) for m in np.linalg.eig(J))
    v = V[:, np.argmin(w)] / V[0, np.argmin(w)]

    def back(_t, z):  # time-reversed flow: the saddle path is attracting
        k, c = z
        return [-(k**a - c - (n + g + d) * k), -c / theta * (a * k ** (a - 1) - d - rho - theta * g)]

    def hit(_t, z):
        return z[0] - mult * ks

    hit.terminal = True
    sol = solve_ivp(back, (0, 2000), np.array([ks, cs]) + 1e-6 * ks * v, events=hit, rtol=1e-10, atol=1e-12)
    out = go.rck_saddle_path(mult * ks, theta=theta)
    assert out["c0"] == pytest.approx(sol.y[1, -1], rel=1e-3)
    assert out["k"][-1] == pytest.approx(ks, rel=2e-2)


# ------------------------------------------------------------------------------------------------ rmt / statphys
@pytest.mark.parametrize("q", [0.2, 0.99, 1.0, 1.01, 2.0])
def test_mp_cdf_near_the_hard_edge(q):
    lo, hi = mp_edges(q)

    def dens(u):  # x = lo + u^2 removes the edge singularity
        x = lo + u * u
        return np.sqrt(max(hi - x, 0.0)) * u / (2 * np.pi * q * x) * 2 * u

    for x in (lo + 0.01, lo + 0.05, 1.0):
        ref = max(0.0, 1 - 1 / q) + quad(dens, 0, np.sqrt(x - lo), epsabs=1e-12, limit=200)[0]
        assert mp_cdf(x, q) == pytest.approx(ref, abs=2e-5)


@pytest.mark.parametrize("n_f,n_r", [(20000, 20000), (40000, 4000), (4000, 40000)])
def test_bar_with_unequal_sample_sizes(n_f, n_r):
    """Gaussian work obeying Crooks with dF = 1: W_F ~ N(1.5, 1), W_R ~ N(-0.5, 1), beta = 1."""
    rng = np.random.default_rng(8)
    out = crooks_test(1.5 + rng.standard_normal(n_f), -0.5 + rng.standard_normal(n_r), beta=1.0)
    assert abs(out["dF_bar"] - 1.0) < 4 * out["bar_err"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_kalman_mle_starts_agree_at_a_high_level(seed):
    """With a level near 900 (100 log GDP) the scaled kappa put rounding noise in the numerical gradient, and BFGS stopped early."""
    rng = np.random.default_rng(seed)
    y = 900 + np.cumsum(np.cumsum(rng.normal(0, 0.1, 150)) + rng.normal(0, 1, 150)) + rng.normal(0, 2, 150)
    m = kalman.LocalLinearTrend()
    fits = [kalman.fit_mle(m, y, starts=[s], se=False) for s in m.start_values(y)]
    assert all(f.converged for f in fits)
    assert np.ptp([f.loglik for f in fits]) < 1e-4
