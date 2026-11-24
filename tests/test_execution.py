"""Tests for the execution module (all SIMULATED; known-answer, residual, statistical and convergence checks)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from axiom.execution import almgren_chriss as ac
from axiom.execution import hjb, mfg

P = ac.ACParams(X=1e6, T=5.0, N=50, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=2e-6)


def test_ac_trajectory_boundary_and_monotone():
    x = ac.discrete_trajectory(P)
    assert x[0] == P.X and abs(x[-1]) < 1e-6 * P.X and np.all(np.diff(x) < 0)


def test_ac_foc_residual_and_scipy_optimum():
    x = ac.discrete_trajectory(P)
    assert ac.foc_residual(P, x) < 1e-10
    xo, _ = ac.optimise_discrete(P)
    assert np.max(np.abs(xo - x)) / P.X < 1e-9


def test_ac_closed_forms_match_sums_and_quadrature():
    x = ac.discrete_trajectory(P)
    E, V = ac.cost_variance(P, x)
    Ec, Vc = ac.cost_variance_closed_discrete(P)
    assert abs(E - Ec) / E < 1e-10 and abs(V - Vc) / V < 1e-10
    k = ac.continuous_kappa(P)
    a = ac.cost_variance_closed_continuous(P.X, P.T, P.sigma, P.gamma, P.eta, P.eps, k)
    b = ac.continuous_cost_variance_quad(P.X, P.T, P.sigma, P.gamma, P.eta, P.eps, k)
    assert abs(a[0] - b[0]) / b[0] < 1e-9 and abs(a[1] - b[1]) / b[1] < 1e-9


def test_ac_discrete_to_continuous_first_order():
    errs = []
    for N in (50, 100):
        q = replace(P, N=N)
        e, _ = ac.cost_variance(q, ac.discrete_trajectory(q))
        ec, _ = ac.cost_variance_closed_continuous(q.X, q.T, q.sigma, q.gamma, q.eta, q.eps, ac.continuous_kappa(q))
        errs.append(abs(e - ec))
    assert 1.7 < errs[0] / errs[1] < 2.3


def test_ac_limits():
    twap = P.X * (1 - P.t / P.T)
    assert np.max(np.abs(ac.discrete_trajectory(replace(P, lam=1e-14)) - twap)) / P.X < 1e-6
    x = ac.discrete_trajectory(replace(P, lam=1e6))
    assert (P.X - x[1]) / P.X > 0.999999


def test_ac_frontier_monotone():
    fr = ac.frontier(P, np.logspace(-9, -3, 15))
    assert np.all(np.diff(fr["V"]) < 0) and np.all(np.diff(fr["E"]) > 0)


def test_ac_monte_carlo_within_standard_errors():
    n = 200_000
    for i, lam in enumerate((1e-8, 2e-5)):
        p = replace(P, lam=lam)
        x = ac.discrete_trajectory(p)
        E, V = ac.cost_variance(p, x)
        s = ac.simulate_shortfall(p, x, n, np.random.default_rng(100 + i))
        se_m, se_v = s.std(ddof=1) / np.sqrt(n), V * np.sqrt(2 / (n - 1))
        assert abs(s.mean() - E) < 4 * se_m and abs(s.var(ddof=1) - V) < 4 * se_v


def test_ac_nonlinear_beta1_matches_and_beta_half_differs():
    p = replace(P, lam=2e-6)
    x1, _ = ac.optimise_discrete(p, 1.0)
    assert np.max(np.abs(x1 - ac.discrete_trajectory(p))) / p.X < 1e-9
    xh, _ = ac.optimise_discrete(p, 0.5)
    eb = p.eta * (p.X / p.T) ** 0.5
    _, g = ac.objective_grad(p, xh[1:-1], 0.5, eb)
    assert np.max(np.abs(g)) / (2 * p.eta_t / p.tau * p.X) < 1e-6
    assert np.max(np.abs(xh - x1)) / p.X > 1e-2


def test_ow_closed_form_vs_direct_and_structure():
    X, N, rho, T = 1.0, 20, 2.0, 1.0
    xc = ac.ow_closed_form(X, N, rho, T)
    xd, _ = ac.ow_direct(X, N, rho, T)
    assert np.max(np.abs(xc - xd)) < 1e-6 and abs(xc.sum() - X) < 1e-12
    assert np.allclose(xc[1:-1], xc[1]) and xc[0] > xc[1] and xc[0] == xc[-1]
    xl = ac.ow_closed_form(X, 400, rho, T)
    assert abs(xl[0] - X / (rho * T + 2)) < 2e-3


def test_dp_matches_closed_form():
    p = replace(P, lam=2e-6)
    x = ac.discrete_trajectory(p)
    E, V = ac.cost_variance(p, x)
    target = E - 0.5 * p.gamma * p.X**2 - p.eps * p.X + p.lam * V
    errs = [abs(ac.dp_discrete(p, m)["value"] - target) / target for m in (51, 201)]
    assert errs[1] < errs[0] and errs[1] < 5e-3


def test_ac_input_validation():
    with pytest.raises(ValueError):
        ac.ACParams(X=1, T=1, N=1, sigma=1, gamma=0, eta=1)
    with pytest.raises(ValueError):
        ac.ACParams(X=1, T=1, N=10, sigma=1, gamma=100, eta=1)


# ------------------------------------------------------------------ HJB
MP = hjb.MMParams(Q=8)


def test_hjb_residual_and_terminal():
    t, th = hjb.solve_theta(MP, 400)
    assert np.all(th[-1] == 0)
    assert hjb.hjb_residual(MP, t, th, n_times=4)["max_rel"] < 1e-5


def test_hjb_grid_convergence_orders():
    _, ref = hjb.solve_theta(MP, 3200, "rk4")
    e = {}
    for sch, nts in (("euler", (50, 100)), ("rk4", (20, 40))):
        e[sch] = [np.max(np.abs(hjb.solve_theta(MP, n, sch)[1] - ref[:: 3200 // n])) for n in nts]
    assert 1.8 < e["euler"][0] / e["euler"][1] < 2.2
    assert e["rk4"][0] / e["rk4"][1] > 10


def test_hjb_quotes_symmetry_and_skew():
    _, th = hjb.solve_theta(MP, 200)
    r, sp = hjb.quotes(MP, th[0])
    q = MP.q
    mid = MP.Q
    assert abs(r[mid]) < 1e-12 and np.allclose(r[1:-1], -r[1:-1][::-1], atol=1e-10)
    assert r[mid + 2] < 0 < r[mid - 2] and np.all(sp[1:-1] > 0)
    assert len(q) == len(r)


def test_hjb_simulation_matches_value_and_beats_naive_on_risk():
    p = MP
    t, th = hjb.solve_theta(p, 300)
    a = hjb.simulate(p, th, 8000, np.random.default_rng(1), "hjb")
    b = hjb.simulate(p, th, 8000, np.random.default_rng(2), "naive", a["mean_half_spread"])
    sa = hjb.summarise(a["W"], a["q_T"], a["q2_time_avg"], p.gamma, p.Q)
    sb = hjb.summarise(b["W"], b["q_T"], b["q2_time_avg"], p.gamma, p.Q)
    th00 = th[0][p.Q]
    # time-discretised fills (dt = T/300) add bias; tolerance is 4 s.e. plus a 1% model-discretisation allowance
    assert abs(sa["certainty_equiv"] - th00) < 4 * sa["certainty_equiv_se"] + 0.01 * th00
    assert sa["std_pnl"] < sb["std_pnl"] and sa["rms_inventory"] < sb["rms_inventory"]


# ------------------------------------------------------------------ MFG
def test_mfg_riccati_and_ode_closed_form():
    p = mfg.MFGParams(b=2.0)
    assert mfg.riccati_check(p, 801) < 1e-8
    t = np.linspace(0, p.T, 4001)
    q, nu = mfg.closed_form(p, t)
    assert abs(q[0] - p.q0_mean) < 1e-12
    assert abs(nu[-1] + p.zeta / p.a * q[-1]) < 1e-9
    qpp = np.gradient(nu, t)
    assert np.max(np.abs(qpp + p.kc * nu - p.rho**2 * q)[5:-5]) < 1e-5


def test_mfg_reduces_to_almgren_chriss_at_zero_coupling():
    p = mfg.MFGParams(b=0.0, zeta=1e8)
    t = np.linspace(0, p.T, 201)
    q, _ = mfg.closed_form(p, t)
    assert np.max(np.abs(q - ac.continuous_trajectory(t, p.q0_mean, p.T, p.rho))) < 1e-6


def test_mfg_best_response_and_crowding():
    t = np.linspace(0, 1, 2001)
    p0 = mfg.MFGParams(b=0.0)
    q0, _ = mfg.closed_form(p0, t)
    prev = 0.0
    for b in (1.0, 4.0):
        p = mfg.MFGParams(b=b)
        qe, ne = mfg.closed_form(p, t)
        gain = mfg.trader_objective(p, t, qe, ne) - mfg.trader_objective(p, t, q0, ne)
        assert gain > 0
        for k in (1, 2, 3):
            pert = qe + 1e-2 * np.sin(np.pi * k * t)
            assert mfg.trader_objective(p, t, pert, ne) < mfg.trader_objective(p, t, qe, ne)
        assert abs(ne[0]) > prev
        prev = abs(ne[0])
    assert prev > abs(mfg.closed_form(p0, t)[1][0])


@pytest.mark.slow
def test_mfg_fixed_point_fd_vs_closed_form_and_mass():
    p = mfg.MFGParams(b=2.0)
    errs = []
    for nq, nt in ((60, 120), (120, 240)):
        r = mfg.solve_mfg(p, nq=nq, nt=nt)
        qb, _ = mfg.closed_form(p, r["t"])
        assert r["converged"] and r["max_mass_drift"] < 1e-12
        h = r["history"]
        assert h[-1] < 1e-9 and h[3] < h[0]
        errs.append(np.max(np.abs(r["qbar"] - qb)))
    assert errs[1] < errs[0] and errs[1] < 0.03


def test_mfg_undamped_diverges_at_strong_coupling_and_damped_does_not():
    p = mfg.MFGParams(b=24.0)
    assert mfg.solve_mfg(p, nq=60, nt=120, omega=1.0, maxit=30)["diverged"]
    assert not mfg.solve_mfg(p, nq=60, nt=120, omega=0.4, maxit=10)["diverged"]


def test_mfg_input_validation():
    with pytest.raises(ValueError):
        mfg.MFGParams(a=0.0)
