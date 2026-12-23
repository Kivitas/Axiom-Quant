"""Validation tests for Phase 3 quant, fixed-income, econometrics, macro, and risk modules.

Every test validates against closed forms, exact identities, independent numerical checks,
or seeded Monte Carlo recovery.
"""

from __future__ import annotations

import numpy as np
import pytest

from axiom.econometrics import cointegration as coint
from axiom.econometrics import factors as fac
from axiom.econometrics import iv_gmm as ivg
from axiom.econometrics import vol_multivariate as vm
from axiom.macro import recession as rec
from axiom.pricing import american_and_exotics as amex
from axiom.pricing import bs, rates, sabr
from axiom.risk import coherent_and_drawdown as crd
from axiom.stochastic import heston
from axiom.stochastic import heston_qe as hqe


# ------------------------------------------------------------------------------------------------------ SABR
def test_sabr_lognormal_and_normal_atm_and_calibration():
    p = sabr.SABRParams(alpha=0.25, beta=0.5, rho=-0.35, nu=0.45)
    F, T = 0.04, 2.0
    strikes = np.linspace(0.02, 0.07, 11)
    vols = sabr.implied_vol_lognormal(F, strikes, T, p)
    assert np.all(np.isfinite(vols)) and np.all(vols > 0)
    # Skew: negative rho makes low strikes higher vol than high strikes
    assert vols[0] > vols[-1]

    # Exact ATM limit matches nearby strike continuously
    v_atm = sabr.implied_vol_lognormal(F, F, T, p)
    v_near = sabr.implied_vol_lognormal(F, F * (1.0 + 1e-7), T, p)
    assert v_atm == pytest.approx(v_near, rel=1e-6)

    # Shifted SABR handles negative rates/forwards seamlessly
    ps = sabr.SABRParams(alpha=0.04, beta=0.5, rho=-0.2, nu=0.5, shift=0.03)
    vs = sabr.implied_vol_lognormal(-0.005, np.array([-0.01, -0.005, 0.01, 0.02]), 1.5, ps)
    assert np.all(np.isfinite(vs)) and np.all(vs > 0)

    # Normal vol at beta=0, nu=0 equals alpha
    pn = sabr.SABRParams(alpha=0.008, beta=0.0, rho=0.0, nu=0.0)
    assert sabr.implied_vol_normal(0.03, 0.01, 1.0, pn) == pytest.approx(0.008, rel=1e-12)

    # Round-trip calibration recovers true parameters accurately
    cal = sabr.calibrate(F, strikes, vols, T, beta=0.5)
    assert cal.success
    assert cal.rmse < 1e-6
    assert cal.params.alpha == pytest.approx(p.alpha, rel=1e-3)
    assert cal.params.rho == pytest.approx(p.rho, abs=1e-3)
    assert cal.params.nu == pytest.approx(p.nu, rel=1e-3)


def test_sabr_mc_matches_hagan_smile():
    p = sabr.SABRParams(alpha=0.20, beta=1.0, rho=-0.3, nu=0.35)
    F0, T = 100.0, 1.0
    rng = np.random.default_rng(7)
    FT = sabr.mc_simulate_terminal(F0, T, p, n_paths=40000, n_steps=100, rng=rng)
    assert FT.mean() == pytest.approx(F0, rel=5e-3)
    K = 100.0
    iv = sabr.implied_vol_lognormal(F0, K, T, p)
    price_hagan = sabr.black76_call(F0, K, T, iv, df=1.0)
    price_mc = float(np.mean(np.maximum(FT - K, 0.0)))
    assert price_mc == pytest.approx(price_hagan, rel=0.02)


# ----------------------------------------------------------------------------------------------------- Rates
def test_vasicek_and_cir_zcb_and_options():
    vp = rates.VasicekParams(kappa=0.5, theta=0.04, sigma=0.015)
    assert rates.vasicek_zcb(0.03, 0.0, vp) == pytest.approx(1.0)
    assert rates.vasicek_yield(0.03, 0.0, vp) == pytest.approx(0.03)
    # Put-call parity on Vasicek bond option
    c = rates.vasicek_bond_option(0.03, 1.0, 5.0, 0.85, vp, "call")
    pt = rates.vasicek_bond_option(0.03, 1.0, 5.0, 0.85, vp, "put")
    P1 = rates.vasicek_zcb(0.03, 1.0, vp)
    P5 = rates.vasicek_zcb(0.03, 5.0, vp)
    assert c - pt == pytest.approx(P5 - 0.85 * P1, abs=1e-12)

    cp = rates.CIRParams(kappa=0.6, theta=0.045, sigma=0.08)
    assert cp.feller()
    assert rates.cir_zcb(0.04, 0.0, cp) == pytest.approx(1.0)
    cc = rates.cir_bond_option(0.04, 1.0, 5.0, 0.84, cp, "call")
    cpt = rates.cir_bond_option(0.04, 1.0, 5.0, 0.84, cp, "put")
    assert cc - cpt == pytest.approx(rates.cir_zcb(0.04, 5.0, cp) - 0.84 * rates.cir_zcb(0.04, 1.0, cp), abs=1e-12)
    assert cc > 0 and cpt > 0


def test_nelson_siegel_and_bond_analytics():
    true_p = rates.NSSParams(beta0=0.045, beta1=-0.02, beta2=0.03, tau1=2.0)
    mats = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    y = rates.nss_zero_yield(mats, true_p)
    fit_p, rmse = rates.fit_nelson_siegel(mats, y)
    assert rmse < 1e-8
    assert fit_p.beta0 == pytest.approx(true_p.beta0, abs=1e-6)
    assert fit_p.tau1 == pytest.approx(true_p.tau1, rel=1e-4)

    # Bond price/YTM round-trip + numerical duration/convexity check
    p = rates.bond_price(100.0, 0.05, 10.0, 0.05, freq=2)
    assert p == pytest.approx(100.0, abs=1e-10)  # par bond!
    assert rates.bond_ytm(p, 100.0, 0.05, 10.0, freq=2) == pytest.approx(0.05, abs=1e-10)
    m = rates.bond_risk_metrics(100.0, 0.05, 10.0, 0.06, freq=2)
    eps = 1e-5
    p_up = rates.bond_price(100.0, 0.05, 10.0, 0.06 + eps, freq=2)
    p_dn = rates.bond_price(100.0, 0.05, 10.0, 0.06 - eps, freq=2)
    num_dur = -(p_up - p_dn) / (2.0 * eps * m["price"])
    num_conv = (p_up - 2.0 * m["price"] + p_dn) / (eps * eps * m["price"])
    assert m["modified_duration"] == pytest.approx(num_dur, rel=1e-6)
    assert m["convexity"] == pytest.approx(num_conv, rel=1e-5)

    # Sum of key-rate durations approximately equals parallel continuous-compounding duration
    knots = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    zfn = lambda t: np.full_like(np.asarray(t, float), 0.05)
    krds = rates.key_rate_durations(100.0, 0.05, 10.0, zfn, knots)
    times, cf = rates.bond_cashflows(100.0, 0.05, 10.0, 2)
    pv = cf * np.exp(-0.05 * times)
    par_dur = float(np.sum(times * pv) / np.sum(pv))
    assert np.sum(krds) == pytest.approx(par_dur, rel=1e-4)


# ------------------------------------------------------------------------------------ American & Barriers
def test_american_options_crr_baw_psor():
    S, K, r, sigma, T = 100.0, 105.0, 0.05, 0.25, 1.0
    # European CRR matches Black-Scholes
    c_eur = amex.crr_price(S, K, r, sigma, T, n_steps=400, kind="call", american=False)
    assert c_eur == pytest.approx(bs.call(S, K, r, sigma, T), rel=1e-3)
    # Non-dividend American call equals European call
    c_am = amex.crr_price(S, K, r, sigma, T, n_steps=200, kind="call", american=True)
    assert c_am == pytest.approx(bs.call(S, K, r, sigma, T), rel=2e-3)
    assert amex.baw_american(S, K, r, sigma, T, kind="call", q=0.0) == pytest.approx(bs.call(S, K, r, sigma, T), abs=1e-12)

    # American put: CRR, BAW, and PSOR agree closely and beat European put
    p_eur = bs.put(S, K, r, sigma, T)
    p_crr = amex.crr_price(S, K, r, sigma, T, n_steps=400, kind="put", american=True)
    p_baw = amex.baw_american(S, K, r, sigma, T, kind="put")
    p_pde = amex.psor_american(S, K, r, sigma, T, kind="put", nx=200, nt=150)
    assert p_crr > p_eur + 0.1
    assert p_baw == pytest.approx(p_crr, rel=0.015)
    assert p_pde.price == pytest.approx(p_crr, rel=0.01)
    assert np.all(np.isfinite(p_pde.exercise_boundary[-20:]))


def test_barrier_in_out_parity():
    S, K, r, sigma, T = 100.0, 100.0, 0.04, 0.22, 1.0
    c_bs = bs.call(S, K, r, sigma, T)
    p_bs = bs.put(S, K, r, sigma, T)
    assert amex.barrier_price(S, K, 85.0, r, sigma, T, "doc") + amex.barrier_price(S, K, 85.0, r, sigma, T, "dic") == pytest.approx(c_bs, rel=1e-10)
    assert amex.barrier_price(S, K, 120.0, r, sigma, T, "uoc") + amex.barrier_price(S, K, 120.0, r, sigma, T, "uic") == pytest.approx(c_bs, rel=1e-10)
    assert amex.barrier_price(S, K, 85.0, r, sigma, T, "dop") + amex.barrier_price(S, K, 85.0, r, sigma, T, "dip") == pytest.approx(p_bs, rel=1e-10)
    assert amex.barrier_price(S, K, 120.0, r, sigma, T, "uop") + amex.barrier_price(S, K, 120.0, r, sigma, T, "uip") == pytest.approx(p_bs, rel=1e-10)
    # BGK discrete monitoring relaxes knock-out barrier so discrete UOC >= continuous UOC
    uoc_c = amex.barrier_price(S, K, 120.0, r, sigma, T, "uoc")
    uoc_d = amex.barrier_price(S, K, 120.0, r, sigma, T, "uoc", n_monitor=52)
    assert uoc_d >= uoc_c


# --------------------------------------------------------------------------------------------- Heston QE
def test_heston_qe_matches_cf_feller_violated():
    # Stress case: Feller violated (2*1.5*0.04 = 0.12 < 0.8^2 = 0.64)
    p = heston.HestonParams(kappa=1.5, theta=0.04, xi=0.8, rho=-0.6, v0=0.04)
    assert not p.feller()
    cf = heston.call_price(100.0, 100.0, 0.03, 1.0, p)
    mc, se = hqe.qe_call_price(100.0, 100.0, 0.03, 1.0, p, n_paths=40000, n_steps=40, rng=np.random.default_rng(11))
    assert abs(mc - cf) < 3.5 * se + 0.05


# --------------------------------------------------------------------------------- Factor Pricing & GRS & FM
def test_factors_grs_and_fama_macbeth():
    rng = np.random.default_rng(42)
    T, N, K = 300, 10, 2
    F = rng.normal(0.005, 0.04, size=(T, K))
    betas = rng.uniform(0.3, 1.5, size=(N, K))
    eps = rng.normal(0.0, 0.02, size=(T, N))
    R = F @ betas.T + eps  # true alpha = 0

    reg = fac.factor_regression(R, F, hac_lags=4)
    assert reg.betas.shape == (N, K)
    assert np.all(np.abs(reg.betas - betas) < 0.15)
    assert np.all(reg.r2 > 0.5)

    # Under H0: alpha = 0, GRS p-value should not wildly reject
    g0 = fac.grs_test(R, F)
    assert g0.p_value > 0.01

    # Under large nonzero alphas, GRS strongly rejects
    R_alt = R + 0.015
    g1 = fac.grs_test(R_alt, F)
    assert g1.p_value < 1e-6 and g1.f_stat > g0.f_stat

    # Fama-MacBeth recovers factor risk premia ~ mean(F)
    fm = fac.fama_macbeth(R, F, include_intercept=True, hac_lags=4)
    assert fm.shanken_c >= 0.0
    assert np.all(fm.se_shanken >= fm.se_fm * 0.8)  # EIV adjustment inflates/preserves SEs
    assert fm.lambdas[0] == pytest.approx(0.0, abs=0.01)


# --------------------------------------------------------------------------------- Cointegration & VECM
def test_engle_granger_johansen_vecm():
    rng = np.random.default_rng(99)
    T = 400
    x = np.cumsum(rng.normal(0.0, 1.0, size=T))
    u = np.zeros(T)
    for t in range(1, T):
        u[t] = 0.65 * u[t - 1] + rng.normal(0.0, 0.5)
    y = 2.0 + 1.5 * x + u  # true beta = [1, -1.5]

    eg = coint.engle_granger(y, x)
    assert eg.reject_5pct
    assert eg.beta[1] == pytest.approx(-1.5, abs=0.1)
    assert 0.5 < eg.half_life < 5.0

    Y = np.column_stack([y, x])
    joh = coint.johansen_test(Y, k_ar_diff=1)
    assert joh.rank_trace_5pct == 1
    assert joh.rank_max_eig_5pct == 1

    vecm = coint.fit_vecm(Y, rank=1, k_ar_diff=1)
    assert vecm.beta[0, 0] == pytest.approx(1.0, abs=1e-10)
    assert vecm.beta[1, 0] == pytest.approx(-1.5, abs=0.15)
    A = vecm.to_var_coefs()
    assert A.shape == (2, 2, 2)


# ---------------------------------------------------------------------------------------- IV / 2SLS / GMM
def test_iv_2sls_and_gmm_recover_endogenous_slope():
    rng = np.random.default_rng(123)
    n = 2000
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    v = rng.normal(size=n)
    u = 0.7 * v + rng.normal(scale=0.7, size=n)
    x = 0.8 * z1 + 0.6 * z2 + v  # endogenous
    y = 1.0 + 2.5 * x + u

    X = np.column_stack([np.ones(n), x])
    Z = np.column_stack([np.ones(n), z1, z2])
    # Biased OLS
    b_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    assert b_ols[1] > 2.8

    res_2sls = ivg.iv_2sls(y, X, Z, cov_type="hc1", endog_idx=[1])
    res_gmm = ivg.linear_gmm(y, X, Z, cov_type="hc1", max_iter=5, endog_idx=[1])
    assert res_2sls.params[1] == pytest.approx(2.5, abs=0.1)
    assert res_gmm.params[1] == pytest.approx(2.5, abs=0.1)
    assert res_2sls.first_stage_f is not None and res_2sls.first_stage_f > 100.0
    assert res_2sls.dwh_p is not None and res_2sls.dwh_p < 1e-6  # detects endogeneity
    assert res_gmm.hansen_p is not None and res_gmm.hansen_p > 0.01  # valid overid instruments


# ------------------------------------------------------------------------------- HAR-RV & DCC-GARCH
def test_har_rv_and_dcc_garch():
    rng = np.random.default_rng(7)
    T = 500
    rv = np.empty(T)
    rv[:22] = 1.0
    for t in range(22, T):
        rv[t] = max(0.05, 0.1 + 0.35 * rv[t - 1] + 0.30 * rv[t - 5 : t].mean() + 0.25 * rv[t - 22 : t].mean() + rng.normal(0, 0.08))
    har = vm.har_rv_fit(rv)
    assert har.r2 > 0.35 and har.next_forecast > 0 and np.isfinite(har.qlike)
    assert np.allclose(har.params, [0.10, 0.35, 0.30, 0.25], atol=0.12)

    # Correlated bivariate GARCH returns
    cov = np.array([[1.0, 0.65], [0.65, 1.0]])
    R = rng.multivariate_normal([0.0, 0.0], cov, size=400)
    dcc = vm.dcc_garch_fit(R)
    assert dcc.corr_t.shape == (400, 2, 2)
    assert dcc.cov_t.shape == (400, 2, 2)
    assert 0.0 <= dcc.a + dcc.b < 1.0
    assert np.mean(dcc.corr_t[:, 0, 1]) == pytest.approx(0.65, abs=0.1)


# ----------------------------------------------------------------------- Coherent Risk, CDaR, Kelly
def test_coherent_spectral_risk_cdar_and_kelly():
    rng = np.random.default_rng(5)
    L1 = rng.normal(0.0, 1.0, size=500)
    L2 = rng.normal(0.0, 1.2, size=500)
    spec = lambda p: crd.exponential_spectrum(p, gamma=5.0)
    axioms = crd.verify_coherence_axioms(L1, L2, spec)
    assert all(axioms.values())

    # Normal Cornish-Fisher VaR matches Gaussian quantile closely
    r_norm = rng.normal(0.0, 0.02, size=50000)
    assert crd.cornish_fisher_var(r_norm, 0.99) == pytest.approx(2.3263 * 0.02, rel=0.03)

    # CDaR portfolio LP respects weights=1 and beats high-drawdown asset
    t = np.linspace(0, 10, 120)
    r_safe = np.full(120, 0.002)
    r_vol = 0.04 * np.sin(t)
    R = np.column_stack([r_safe, r_vol])
    res = crd.cdar_portfolio_min(R, alpha=0.95)
    assert res["weights"].sum() == pytest.approx(1.0, abs=1e-9)
    assert res["weights"][0] > 0.95

    # Fractional Kelly: half-Kelly gives 75% of max log-growth and much lower drawdown prob
    k_full = crd.fractional_kelly(mu=0.10, sigma=0.20, fraction=1.0, rf=0.02)
    k_half = crd.fractional_kelly(mu=0.10, sigma=0.20, fraction=0.5, rf=0.02)
    assert k_full["kelly_leverage"] == pytest.approx(2.0)
    assert k_half["log_growth"] - 0.02 == pytest.approx(0.75 * (k_full["log_growth"] - 0.02))
    assert k_half["prob_ever_below_start_50pct"] < k_full["prob_ever_below_start_50pct"]


# --------------------------------------------------------------------------- Macro Probit / Taylor / Okun
def test_macro_probit_taylor_okun():
    rng = np.random.default_rng(17)
    n = 600
    spread = rng.normal(1.0, 1.5, size=n)
    latent = -0.3 - 0.9 * spread + rng.normal(size=n)
    y = (latent > 0).astype(float)
    pr = rec.fit_probit(y, spread)
    assert pr.converged
    assert pr.params[1] < -0.6
    assert pr.roc_auc > 0.75
    assert pr.mcfadden_r2 > 0.15

    # Taylor rule recovery
    pi = rng.normal(2.5, 1.0, size=120)
    gap = rng.normal(0.0, 1.5, size=120)
    i = 2.0 + 1.5 * pi + 0.5 * gap + rng.normal(0, 0.1, size=120)
    tr = rec.estimate_taylor_rule(i, pi, gap, inertial=False)
    assert tr["phi_pi_lr"] == pytest.approx(1.5, abs=0.05)
    assert tr["taylor_principle"] is True

    # Okun's law recovery
    g = rng.normal(2.5, 2.0, size=100)
    du = 1.0 - 0.4 * g + rng.normal(0, 0.15, size=100)
    ok = rec.estimate_okuns_law(du, g)
    assert ok["beta"] == pytest.approx(-0.4, abs=0.05)
    assert ok["implied_potential_growth"] == pytest.approx(2.5, abs=0.25)


# ------------------------------------------------------------------------ Critique Agent Regressions
def test_critique_agent_regressions():
    # 1. SABR normal implied vol leading term matches Black-76 converted to Bachelier vol within <0.2%
    p_bs = sabr.SABRParams(alpha=0.25, beta=1.0, rho=0.0, nu=0.0)
    vn = sabr.implied_vol_normal(100.0, 60.0, 1.0, p_bs)
    assert vn == pytest.approx(19.525, rel=0.002)

    # 2. PSOR exercise boundary excludes deep-OTM zero-payoff nodes and has exact terminal boundary
    pc = amex.psor_american(100.0, 100.0, 0.08, 0.2, 1.0, kind="call", q=0.02, nx=120, nt=60)
    assert pc.exercise_boundary[-1] == pytest.approx(400.0)
    assert np.all(pc.exercise_boundary[~np.isnan(pc.exercise_boundary)] >= 100.0)
    pp = amex.psor_american(100.0, 100.0, 0.02, 0.2, 1.0, kind="put", q=0.08, nx=120, nt=60)
    assert pp.exercise_boundary[-1] == pytest.approx(25.0)
    assert np.all(pp.exercise_boundary[~np.isnan(pp.exercise_boundary)] <= 100.0)

    # 3. CIR bond option does not overflow for large h * T_opt
    val_big = rates.cir_bond_option(0.05, 400.0, 401.0, 0.9, rates.CIRParams(2.0, 0.05, 0.3), "call")
    assert np.isfinite(val_big) and val_big >= 0.0

    # 4. Johansen distinguishes Case 1 (det_order=-1) vs Case 3 (det_order=0) and rejects n > 5
    rng = np.random.default_rng(7)
    Y2 = np.cumsum(rng.normal(size=(120, 2)), axis=0)
    j0 = coint.johansen_test(Y2, det_order=0)
    j1 = coint.johansen_test(Y2, det_order=-1)
    assert not np.allclose(j0.trace_cv_95, j1.trace_cv_95)
    with pytest.raises(ValueError, match="n=5"):
        coint.johansen_test(np.cumsum(rng.normal(size=(120, 6)), axis=0))

    # 5. Barrier n_monitor <= 0 raises ValueError
    with pytest.raises(ValueError, match="n_monitor"):
        amex.barrier_price(100.0, 100.0, 120.0, 0.05, 0.2, 1.0, "uoc", n_monitor=0)

    # 6. Zero spectral risk spectrum raises ValueError instead of returning NaN
    with pytest.raises(ValueError, match="positive"):
        crd.spectral_risk(np.array([1.0, 2.0, 3.0]), lambda p: np.zeros_like(p))

    # 7. Constant Taylor policy rate returns NaN R^2 instead of negative garbage
    tr_const = rec.estimate_taylor_rule(np.full(20, 0.02), rng.normal(size=20), rng.normal(size=20), inertial=False)
    assert np.isnan(tr_const["r2"])
    # 8. Constant Okun growth does not crash LinAlgError
    ok_const = rec.estimate_okuns_law(rng.normal(size=20), np.full(20, 2.0))
    assert np.isfinite(ok_const["alpha"])
    # 9. Heston QE rejects kappa == 0 with xi > 0
    with pytest.raises(ValueError, match="kappa"):
        hqe.qe_simulate(100.0, 0.02, 1.0, heston.HestonParams(0.0, 0.04, 0.3, -0.5, 0.04), 100, 10, rng)
    # 10. NSSParams rejects non-positive tau1
    with pytest.raises(ValueError, match="tau1"):
        rates.NSSParams(0.04, -0.01, 0.01, tau1=0.0)

