"""Regression tests for verified Quant & Physics audit fixes."""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from axiom.execution import almgren_chriss as ac
from axiom.execution import hjb, mfg
from axiom.games import games
from axiom.games import games_cognition as gc
from axiom.gauge import gaugeqft as gq
from axiom.mc import qmc
from axiom.pde import cn
from axiom.pde import fokker_planck as fp
from axiom.pde import schrodinger as sch
from axiom.pricing import bs
from axiom.quantum import qfin, tnet
from axiom.quantum import qfin_qubo as qq
from axiom.quantum import tnet_mps as mps
from axiom.quantum import tnet_pde as tpde
from axiom.rmt import core as rmt_core
from axiom.rmt import real as rmt_real
from axiom.statphys import ising
from axiom.stochastic import hawkes, heston, rough
from axiom.stochastic import stylized_facts as sf


# 1. axiom/rmt/real.py
def test_rmt_real_fixes():
    rng = np.random.default_rng(0)
    # window_spectrum with N == 1
    ws = rmt_real.window_spectrum(rng.standard_normal((20, 1)))
    assert ws["N"] == 1
    assert np.isnan(ws["entropy"])
    assert np.isnan(ws["mean_corr"])
    assert np.isfinite(ws["lam1"])

    # rolling_rmt empty result
    df_small = pd.DataFrame(rng.standard_normal((10, 6)), index=pd.bdate_range("2020-01-01", periods=10))
    empty = rmt_real.rolling_rmt(df_small, window=50, step=10)
    assert list(empty.columns) == rmt_real.SERIES_KEYS
    assert empty.index.name == "date"
    assert len(empty) == 0

    empty_arr = rmt_real.rolling_rmt(rng.standard_normal((10, 6)), window=50, step=10)
    assert list(empty_arr.columns) == rmt_real.SERIES_KEYS
    assert empty_arr.index.name == "end"
    assert len(empty_arr) == 0

    # expanding_rank with min_hist == 0
    er = rmt_real.expanding_rank(np.array([5.0, 1.0, 9.0]), min_hist=0)
    assert np.all(np.isfinite(er))
    assert er[0] == 0.5

    # cov_estimate("sample") returns 2D (1, 1) for N == 1
    cov1 = rmt_real.cov_estimate(rng.standard_normal((20, 1)), "sample")
    assert cov1.shape == (1, 1)

    # minvar_backtest T <= window raises ValueError
    with pytest.raises(ValueError, match="T > window"):
        rmt_real.minvar_backtest(df_small, window=10, hold=5)

    # minvar_backtest explicit scale parameter
    df_dec = pd.DataFrame(rng.standard_normal((60, 4)) * 0.01, index=pd.bdate_range("2020-01-01", periods=60))
    df_pct = df_dec * 100.0
    r_pct = rmt_real.minvar_backtest(df_pct, window=20, hold=10, kinds=("ew",), scale=100.0)
    r_dec = rmt_real.minvar_backtest(df_dec, window=20, hold=10, kinds=("ew",), scale=1.0)
    np.testing.assert_allclose(r_pct.returns["ew"].to_numpy(), r_dec.returns["ew"].to_numpy(), rtol=1e-12)

    # minvar_backtest guards V[-1] == 0
    df_bust = pd.DataFrame(np.array([[1.0, -1.0]] * 10 + [[-100.0, -100.0]]), index=pd.bdate_range("2020-01-01", periods=11))
    res_bust = rmt_real.minvar_backtest(df_bust, window=10, hold=5, kinds=("ew",), scale=100.0)
    assert len(res_bust.returns["ew"]) == 1

    # net_returns guards missing reb_dates
    res_copy = rmt_real.BacktestResult(
        returns=r_dec.returns,
        turnover={"ew": np.append(r_dec.turnover["ew"], 0.5)},
        reb_dates=r_dec.reb_dates.append(pd.DatetimeIndex([pd.Timestamp("2099-01-01")])),
        gross_leverage=r_dec.gross_leverage,
        n_assets=r_dec.n_assets,
        lw_delta=r_dec.lw_delta,
    )
    nr = rmt_real.net_returns(res_copy, "ew", cost_bps=10.0)
    assert np.allclose((r_dec.returns["ew"] - nr).sum(), 10e-4 * r_dec.turnover["ew"].sum())

    # perf uses ex.std(ddof=1) and returns nan for zero excess std
    idx = pd.bdate_range("2020-01-01", periods=5)
    r_s = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=idx)
    rf_same = r_s.copy()
    p_zero = rmt_real.perf(r_s, rf_same)
    assert np.isnan(p_zero["sharpe"])
    rf_diff = pd.Series([0.0, 0.01, 0.01, 0.02, 0.01], index=idx)
    p_diff = rmt_real.perf(r_s, rf_diff)
    ex = r_s - rf_diff
    assert p_diff["sharpe"] == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(252))


# 2. axiom/rmt/core.py
def test_rmt_core_fixes():
    X_const = np.ones((20, 3))
    with pytest.raises(ValueError, match="non-constant"):
        rmt_core.sample_corr(X_const)

    with pytest.raises(ValueError, match="T >= N"):
        rmt_core.clip_denoise(np.eye(10), T=5)

    assert np.isnan(rmt_core.absorption_ratio(np.zeros(5), 2))


# 3. axiom/pricing/bs.py
def test_bs_degenerate_and_validation():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert bs.call(110.0, 100.0, 0.05, 0.2, 0.0) == pytest.approx(10.0)
        assert bs.put(90.0, 100.0, 0.05, 0.2, 0.0) == pytest.approx(10.0)
        assert bs.call_delta(110.0, 100.0, 0.05, 0.2, 0.0) == 1.0
        assert bs.call_delta(90.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        assert bs.call_delta(100.0, 100.0, 0.05, 0.2, 0.0) == 0.5
        assert bs.call_gamma(110.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        assert bs.call_vega(110.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        assert bs.digital_price(110.0, 100.0, 0.05, 0.2, 0.0) == 1.0
        assert bs.digital_delta(110.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        assert bs.digital_gamma(110.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        assert bs.digital_vega(110.0, 100.0, 0.05, 0.2, 0.0) == 0.0
        # sigma == 0 forward intrinsic
        pv_k = 100.0 * np.exp(-0.05 * 2.0)
        assert bs.call(100.0, 100.0, 0.05, 0.0, 2.0) == pytest.approx(100.0 - pv_k)
        assert bs.put(100.0, 100.0, 0.05, 0.0, 2.0) == pytest.approx(0.0)
        assert bs.call_delta(100.0, 100.0, 0.05, 0.0, 2.0) == 1.0
        assert bs.digital_price(100.0, 100.0, 0.05, 0.0, 2.0) == pytest.approx(np.exp(-0.05 * 2.0))
        assert bs.call_vega(100.0, 100.0, 0.05, 0.0, 2.0) == 0.0
        assert len(w) == 0

    with pytest.raises(ValueError):
        bs.call(-1.0, 100.0, 0.05, 0.2, 1.0)
    with pytest.raises(ValueError):
        bs.call(100.0, 100.0, 0.05, -0.1, 1.0)
    with pytest.raises(ValueError):
        bs.call(100.0, 100.0, 0.05, 0.2, -1.0)


# 4. axiom/stochastic/heston.py
def test_heston_xi_zero_and_short_maturity():
    p_bs = heston.HestonParams(kappa=2.0, theta=0.04, xi=0.0, rho=-0.5, v0=0.04)
    assert heston.call_price(100.0, 100.0, 0.03, 1.0, p_bs) == pytest.approx(bs.call(100.0, 100.0, 0.03, 0.2, 1.0), rel=1e-7)
    # Short maturity where u_max=200 used to truncate the integrand
    assert heston.call_price(100.0, 100.0, 0.03, 1e-4, p_bs) == pytest.approx(bs.call(100.0, 100.0, 0.03, 0.2, 1e-4), rel=1e-5)
    # kappa == 0 and xi == 0
    p_k0 = heston.HestonParams(kappa=0.0, theta=0.09, xi=0.0, rho=0.0, v0=0.04)
    assert heston.call_price(100.0, 100.0, 0.03, 1.0, p_k0) == pytest.approx(bs.call(100.0, 100.0, 0.03, 0.2, 1.0), rel=1e-7)


# 5. axiom/stochastic/hawkes.py
def test_hawkes_fixes():
    # Unsorted / out-of-range times rejected in loglik
    with pytest.raises(ValueError, match="sorted"):
        hawkes.loglik((1.0, 0.2, 1.0), [2.0, 1.0], 5.0)
    with pytest.raises(ValueError, match="sorted"):
        hawkes.loglik((1.0, 0.2, 1.0), [1.0, 6.0], 5.0)

    # N == 0, N == 1, constant tau in gof_time_change
    g0 = hawkes.gof_time_change([], 5.0, 1.0, 0.0, 1.0)
    assert g0["n"] == 0 and np.isnan(g0["ks_stat"])
    g1 = hawkes.gof_time_change([1.0], 5.0, 1.0, 0.0, 1.0)
    assert g1["n"] == 1 and np.isnan(g1["ljung_box_p"]) and np.isnan(g1["tau_var"])
    gc_ = hawkes.gof_time_change([1.0, 2.0, 3.0, 4.0, 5.0], 5.0, 1.0, 0.0, 1.0)
    assert gc_["n"] == 5 and np.isnan(gc_["lag1_autocorr_z"]) and np.isnan(gc_["ljung_box_p"])


# 6. axiom/stochastic/stylized_facts.py
def test_stylized_facts_fixes():
    c = np.full(100, 0.01)
    assert np.isnan(sf.excess_kurtosis(c))
    assert np.isnan(sf.hill_tail_index(c))
    Q, p = sf.robust_ljung_box(c, m=5)
    assert Q == 0.0 and p == 1.0
    # Alternating zero-filled spikes give tau_k == 0 at odd lags
    alt = np.zeros(100)
    alt[::2] = 1.0
    alt[2::4] = -1.0
    Q_alt, p_alt = sf.robust_ljung_box(alt, m=4)
    assert np.isfinite(Q_alt) and np.isfinite(p_alt)


# 7. axiom/stochastic/rough.py
def test_rough_validation():
    with pytest.raises(ValueError):
        rough.RoughBergomi(8, 1.0, 0.1, 1.0, 1.5, 0.04)
    with pytest.raises(ValueError):
        rough.RoughBergomi(8, 1.0, 0.1, -0.1, -0.5, 0.04)
    with pytest.raises(ValueError):
        rough.RoughBergomi(8, 1.0, 0.1, 1.0, -0.5, 0.0)
    with pytest.raises(ValueError):
        rough.RoughBergomi(8, 0.0, 0.1, 1.0, -0.5, 0.04)
    # Very small T works cleanly with scaled jitter
    rb = rough.RoughBergomi(4, 1e-6, 0.1, 1.0, -0.5, 0.04)
    S, V = rb.simulate(10, 100.0, 0.0, np.random.default_rng(1))
    assert np.all(np.isfinite(S)) and np.all(np.isfinite(V))


# 8. axiom/pde/schrodinger.py
def test_schrodinger_fixes():
    x = np.linspace(-10.0, 10.0, 4001)
    psi25 = sch.ou_exact_eigenfunction(25, 1.0, 1.0, x)
    psi200 = sch.ou_exact_eigenfunction(200, 1.0, 1.0, x)
    assert np.all(np.isfinite(psi25))
    assert np.all(np.isfinite(psi200))
    assert np.trapezoid(psi25**2, x) == pytest.approx(1.0, abs=1e-6)

    # Zero mass guard in cir_spectrum
    with pytest.raises(ValueError, match="zero cell mass"):
        sch.cir_spectrum(kappa=1.0, theta=1.0, sigma=0.05, n=5000, n_eigs=4, tail=1e-300)

    # simulate_exit_times produces no overflow warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tau = sch.simulate_exit_times(a=1.0, s=5.0, x0=0.0, horizon=1.0, dt=0.1, n_paths=2000, rng=np.random.default_rng(3))
        assert np.all(tau > 0)
        assert len(w) == 0


# 9. axiom/pde/cn.py
def test_cn_validation_and_zero_vol_rate():
    with pytest.raises(ValueError):
        cn.price_grid(lambda S: S, 0.0, 0.0, 1.0, lambda S, t: np.ones_like(S), 1.0, 10, 0, lambda x, t: 0.0, lambda x, t: 0.0)
    with pytest.raises(ValueError):
        cn.price_grid(lambda S: S, 0.0, 0.0, 0.0, lambda S, t: np.ones_like(S), 1.0, 10, 10, lambda x, t: 0.0, lambda x, t: 0.0)
    with pytest.raises(ValueError):
        cn.price_grid(lambda S: S, 0.0, 0.0, 1.0, lambda S, t: np.ones_like(S), 0.0, 10, 10, lambda x, t: 0.0, lambda x, t: 0.0)
    p0, _, _ = cn.call_price(105.0, 100.0, 0.0, 0.0, 1.0, nx=20, nt=10)
    assert np.isfinite(p0) and p0 == pytest.approx(5.0, abs=1e-6)


# 10. axiom/pde/fokker_planck.py
def test_fokker_planck_fixes():
    m, v = fp.ou_moments(t=2.0, kappa=0.0, theta=5.0, s=1.5, x0=1.0, var0=0.25)
    assert m == 1.0 and v == pytest.approx(0.25 + 2.25 * 2.0)

    # Exact Pe == 2: D = 0.5*2^2 = 2, h = 1, mu*h/D = 2 => mu = 4
    grid = fp.Grid(0.0, 4.0, 4)
    with pytest.raises(ValueError, match="Pe == 2"):
        fp.discrete_stationary(grid, lambda x, t: np.full_like(x, 4.0), lambda x, t: np.full_like(x, 2.0), "central")

    # Large step reflection stays in [xmin, xmax]
    xs = fp.euler_maruyama_paths(
        lambda x, t: np.full_like(x, 100.0),
        lambda x, t: np.full_like(x, 50.0),
        np.zeros(100),
        T=1.0,
        nsteps=2,
        rng=np.random.default_rng(7),
        xmin=-1.0,
        xmax=1.0,
    )
    assert np.all((xs >= -1.0) & (xs <= 1.0))


# 11. axiom/execution/almgren_chriss.py
def test_almgren_chriss_fixes():
    # lam == 0 (TWAP limit)
    p0 = ac.ACParams(X=1000.0, T=1.0, N=10, sigma=1.0, gamma=1e-4, eta=1e-3, lam=0.0)
    E_cl, V_cl = ac.cost_variance_closed_discrete(p0)
    E_dir, V_dir = ac.cost_variance(p0, ac.discrete_trajectory(p0))
    assert E_cl == pytest.approx(E_dir, rel=1e-12)
    assert V_cl == pytest.approx(V_dir, rel=1e-12)

    # Huge k * T overflow safety
    p_big = ac.ACParams(X=1000.0, T=10.0, N=20, sigma=2.0, gamma=0.0, eta=1e-6, lam=1e3)
    E_b, V_b = ac.cost_variance_closed_discrete(p_big)
    E_bd, V_bd = ac.cost_variance(p_big, ac.discrete_trajectory(p_big))
    assert np.isfinite(E_b) and np.isfinite(V_b)
    assert E_b == pytest.approx(E_bd, rel=1e-10)
    assert V_b == pytest.approx(V_bd, rel=1e-10)

    Ec, Vc = ac.cost_variance_closed_continuous(1000.0, 10.0, 2.0, 0.0, 1e-6, 0.0, kappa=500.0)
    assert np.isfinite(Ec) and np.isfinite(Vc) and Ec > 0 and Vc > 0

    # beta < 1 Hessian floor near zero trade
    p_nl = ac.ACParams(X=100.0, T=1.0, N=5, sigma=1.0, gamma=0.0, eta=1e-2, lam=1.0)
    x_nl, res = ac.optimise_discrete(p_nl, beta=0.5, x0=np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert np.all(np.isfinite(x_nl))

    with pytest.raises(ValueError):
        ac.ow_closed_form(100.0, 0, 1.0, 1.0)


# 12. axiom/execution/mfg.py
def test_mfg_large_rho_T():
    p = mfg.MFGParams(a=1e-4, b=0.1, phi=100.0, zeta=1.0, T=10.0, s=0.1, q0_mean=1.0, q0_sd=0.1)
    t = np.linspace(0.0, p.T, 11)
    qb, nb = mfg.closed_form(p, t)
    assert np.all(np.isfinite(qb)) and np.all(np.isfinite(nb))
    assert qb[0] == pytest.approx(p.q0_mean, rel=1e-12)


# 13. axiom/execution/hjb.py
def test_hjb_fixes():
    W = np.array([-10000.0, -10000.0, -10000.0])
    qT = np.zeros(3)
    q2 = np.zeros(3)
    s = hjb.summarise(W, qT, q2, gamma=0.1, q_limit=5)
    assert np.isfinite(s["certainty_equiv"]) and s["certainty_equiv"] == pytest.approx(-10000.0)
    assert np.isnan(s["sharpe_like"])
    assert s["rms_inventory_se"] == 0.0

    # Zero-scale hjb_residual
    p0 = hjb.MMParams(A=1e-300, k=1.0, gamma=0.1, sigma=0.0, T=1.0, Q=2)
    t, th = hjb.solve_theta(p0, nt=10)
    r = hjb.hjb_residual(p0, t, th, n_times=3)
    assert np.isfinite(r["max_rel"])


# 14. axiom/statphys/ising.py
def test_ising_fixes():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert ising.onsager_energy(1e-6) == -2.0
        assert ising.onsager_energy(0.002) == -2.0
        assert ising.onsager_energy(0.004) == pytest.approx(-2.0, abs=1e-6)
        assert len(w) == 0

    ti = ising.tau_int(np.ones(100))
    assert np.isfinite(ti["tau"]) and ti["err"] >= 0.0

    with pytest.raises(ValueError):
        ising.potts_order(np.zeros((4, 4), dtype=np.int8), q=1)
    with pytest.raises(ValueError):
        ising.block_stats(np.arange(5, dtype=float), nblocks=10)
    st = ising.ising_stats(np.zeros(40), np.zeros(40), T=2.0, L=4, nblocks=4)
    assert np.isnan(st["binder"])


# 15. axiom/games/games.py
def test_games_fixes():
    # Scaled payoff matrix (1e-6) still finds Nash equilibrium via rank check
    A = np.array([[1.0, -1.0], [-1.0, 1.0]]) * 1e-6
    B = -A
    eqs = games.support_enumeration(A, B)
    assert len(eqs) == 1
    np.testing.assert_allclose(eqs[0][0], [0.5, 0.5], atol=1e-6)

    # Zero p_buy / p_sell in gm_quotes / gm_simulate
    b, a = games.gm_quotes(theta=0.0, mu=1.0, v_low=0.0, v_high=1.0)
    assert np.isfinite(b) and np.isfinite(a)
    sim = games.gm_simulate(n_paths=10, n_steps=5, theta0=0.0, mu=1.0, v_low=0.0, v_high=1.0, seed=0)
    assert np.isfinite(sim["frac_buy"])

    # Constant series in games.stylized_facts
    sf_g = games.stylized_facts(np.ones(200), np.zeros(200), block=10, max_lag=3)
    assert all(x == 0.0 for x in sf_g["acf_ret"])
    assert np.isnan(sf_g["ret_flow_corr"])


# 16. axiom/games/games_cognition.py
def test_games_cognition_fixes():
    with pytest.raises(ValueError, match="marginals"):
        gc.anchor_probs(np.array([[0.5, 0.5, 0.0, 0.0]]), np.array([0.5]))
    zero_counts = np.zeros((1, 2, 4), dtype=int)
    with pytest.raises(ValueError):
        gc.fit_saturated(zero_counts)
    with pytest.raises(ValueError):
        gc.fit_noorder(zero_counts)
    with pytest.raises(ValueError):
        gc.qq_test(zero_counts)


# 17. axiom/quantum/qfin.py
def test_qfin_fixes():
    with pytest.raises(ValueError):
        qfin.mlae_estimate([0, 1], np.array([0.0, 0.0]), n_shot=0)
    # Zero error guard when a_exact matches single estimate identically
    load = qfin.load_call(qfin.BSParams(), n=2)
    res = qfin.mlae_run(load, L=1, n_shot=10, rng=np.random.default_rng(0), reps=2)
    assert np.isfinite(res["se_rmse_boot"])


# 18. axiom/quantum/qfin_qubo.py
def test_qfin_qubo_fixes():
    inst = qq.Portfolio(Sigma=np.zeros((3, 3)), mu=np.zeros(3), K=1, lam=1.0)
    q = qq.to_qubo(inst)
    rng = np.random.default_rng(0)
    r_sa = qq.simulated_annealing(q, sweeps=3, restarts=2, rng=rng)
    assert np.all(np.isfinite(r_sa["best"]))
    r_sw = qq.simulated_annealing_swap(q, sweeps=3, restarts=2, rng=rng)
    assert np.all(np.isfinite(r_sw["best"]))
    with pytest.raises(ValueError):
        qq.sqa(q, sweeps=3, restarts=2, rng=rng, gamma1=0.0)
    r_sqa = qq.sqa(q, sweeps=2, restarts=2, rng=rng, replicas=4)
    assert np.all(np.isfinite(r_sqa["best"]))
    # E_worst == E_opt in qaoa_optimize
    diag = np.zeros(8)
    mask = np.ones(8, dtype=bool)
    qr = qq.qaoa_optimize(diag, n=3, p=1, restarts=1, rng=rng, E_opt=0.0, E_worst=0.0, opt_mask=mask, feas_mask=mask, maxiter=5)
    assert qr.ar == 1.0


# 19. axiom/quantum/tnet_pde.py
def test_tnet_pde_sv_zero():
    p = tpde.Problem(d=2, sigma=np.array([0.2, 0.2]), corr=np.array([[1.0, -1.0], [-1.0, 1.0]]), r=0.05, T=1.0, K=0.9)
    val = tpde.geometric_call_exact(p)
    assert np.isfinite(val) and val > 0.0


# 20. axiom/quantum/tnet_mps.py
def test_tnet_mps_zero_svd_guard():
    res = mps.dmrg(4, J=1.0, h=1.0, chi=4, n_sweeps=2, seed=0)
    assert np.isfinite(res["E"])


# 21. axiom/quantum/tnet.py
def test_tnet_fixes():
    with pytest.raises(ValueError, match="non-empty"):
        tnet.qtt_from_vector(np.array([]))
    # Rank-deficient matrix in maxvol
    a = np.zeros((6, 3))
    a[:, 0] = 1.0
    ix = tnet.maxvol(a)
    assert len(ix) == 3
    # Constant-zero function in tt_cross
    cores, info = tnet.tt_cross(lambda idx: np.zeros(len(idx)), (4, 4, 4), tol=1e-6, max_rank=4, seed=0)
    assert np.allclose(tnet.tt_full(cores), 0.0)


# 22. axiom/gauge/gaugeqft.py
def test_gaugeqft_fixes():
    with pytest.raises(ValueError, match="degenerate"):
        gq.pade([Fraction(0)] * 5, 2, 2)
    with pytest.raises(ValueError):
        gq.tree_solution(0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        gq.tree_solution(-1.0, 0.0, 1.0)
    assert gq.tree_solution(0.0, 1.0, 8.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        gq.autocorr_exact(0.0, 1.0, 0.5, np.array([0.0, 1.0]))


# 23. axiom/mc/qmc.py
def test_qmc_large_seed():
    x = np.arange(8, dtype=np.uint32)
    out = qmc._laine_karras(x, 2**40 + 123)
    assert out.dtype == np.uint32
    out_neg = qmc._laine_karras(x, -1)
    assert out_neg.dtype == np.uint32
