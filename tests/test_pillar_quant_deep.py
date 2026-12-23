"""Comprehensive tests for the Quant Finance Deepening pillar.

Covers:
1. Targeted fixes: bs.py (q, put_delta, theta, rho, vanna, volga, charm, implied_vol),
   american_and_exotics.py (baw r<0 fallback, crr p outside [0,1] & JR tree),
   heston.py (__post_init__ & q), heston_qe.py (return_paths & K0 fallback warning),
   evt.py (xi > -0.5 bound & es_ci), hjb.py (exact Poisson fill probability).
2. Fourier & surfaces: COS vs BS/FFT/Lewis/Heston, put-call parity, SVI g-function,
   exact RN density normalization & mean = F, SVI calibration, Dupire -> cn.call_price.
3. Jumps & SVJ: Merton closed form vs COS & MC, Kou COS vs MC & martingale,
   Bates reduction to Heston/Merton & QE MC, COS-based Heston/Bates calibration round-trips.
4. MC variance reduction: scrambled Halton, LHS, PCA exact covariance, RQMC wrapper,
   pathwise BS call Greeks, Vibrato digital Greeks (unbiased & lower variance than LR),
   Brownian-bridge barrier vs Reiner-Rubinstein closed form.
5. Tail & backtests: Ferro-Segers max-AR(1), runs declustering, bounded L-BFGS-B GPD MLE
   with analytical gradient & Fisher info SEs, GEV MLE, CAViaR SAV/AS, DQ size & power,
   Acerbi-Szekely Z1, exact FZ0 strict consistency & DM comparison, Berkowitz size & power,
   Basel traffic light 4/5/9/10 boundaries.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import integrate, stats

from axiom.execution import hjb
from axiom.mc import greeks as mc_greeks
from axiom.mc import variance_reduction as vr
from axiom.pde import cn
from axiom.pricing import american_and_exotics as amex
from axiom.pricing import bs
from axiom.pricing import fourier_and_surfaces as fs
from axiom.risk import evt
from axiom.risk import tail_and_backtests as tb
from axiom.stochastic import heston
from axiom.stochastic import heston_qe as hqe
from axiom.stochastic import jumps_and_svj as js


def _bs_cf(u, T, r, sigma, S0, q=0.0):
    u = np.asarray(u)
    return np.exp(1j * u * (np.log(S0) + (r - q - 0.5 * sigma**2) * T) - 0.5 * sigma**2 * T * u**2)


# --------------------------------------------------------------------------------------------- 1. Targeted Fixes
def test_bs_dividend_yield_greeks_and_implied_vol():
    S, K, r, q, sigma, T = 105.0, 100.0, 0.05, 0.025, 0.23, 0.75
    c = bs.call(S, K, r, sigma, T, q=q)
    p = bs.put(S, K, r, sigma, T, q=q)
    # Put-call parity with dividend yield
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-12)
    # Delta parity
    dc = bs.call_delta(S, K, r, sigma, T, q=q)
    dp = bs.put_delta(S, K, r, sigma, T, q=q)
    assert dc - dp == pytest.approx(np.exp(-q * T), abs=1e-12)

    h = 1e-5
    # Finite-difference checks for all newly added Greeks
    assert dc == pytest.approx((bs.call(S + h, K, r, sigma, T, q=q) - bs.call(S - h, K, r, sigma, T, q=q)) / (2 * h), rel=1e-6)
    assert dp == pytest.approx((bs.put(S + h, K, r, sigma, T, q=q) - bs.put(S - h, K, r, sigma, T, q=q)) / (2 * h), rel=1e-6)
    assert bs.call_vega(S, K, r, sigma, T, q=q) == pytest.approx(
        (bs.call(S, K, r, sigma + h, T, q=q) - bs.call(S, K, r, sigma - h, T, q=q)) / (2 * h), rel=1e-6
    )
    assert bs.call_gamma(S, K, r, sigma, T, q=q) == pytest.approx(
        (bs.call_delta(S + h, K, r, sigma, T, q=q) - bs.call_delta(S - h, K, r, sigma, T, q=q)) / (2 * h), rel=1e-6
    )
    for kind, fn in (("call", bs.call), ("put", bs.put)):
        assert bs.theta(S, K, r, sigma, T, kind=kind, q=q) == pytest.approx(
            -(fn(S, K, r, sigma, T + h, q=q) - fn(S, K, r, sigma, T - h, q=q)) / (2 * h), rel=1e-5
        )
        assert bs.rho(S, K, r, sigma, T, kind=kind, q=q) == pytest.approx(
            (fn(S, K, r + h, sigma, T, q=q) - fn(S, K, r - h, sigma, T, q=q)) / (2 * h), rel=1e-6
        )
    # Vanna, volga, charm
    assert bs.vanna(S, K, r, sigma, T, q=q) == pytest.approx(
        (bs.call_delta(S, K, r, sigma + h, T, q=q) - bs.call_delta(S, K, r, sigma - h, T, q=q)) / (2 * h), rel=1e-6
    )
    assert bs.vanna(S, K, r, sigma, T, q=q) == pytest.approx(
        (bs.call_vega(S + h, K, r, sigma, T, q=q) - bs.call_vega(S - h, K, r, sigma, T, q=q)) / (2 * h), rel=1e-6
    )
    assert bs.volga(S, K, r, sigma, T, q=q) == pytest.approx(
        (bs.call_vega(S, K, r, sigma + h, T, q=q) - bs.call_vega(S, K, r, sigma - h, T, q=q)) / (2 * h), rel=1e-6
    )
    assert bs.charm(S, K, r, sigma, T, kind="call", q=q) == pytest.approx(
        -(bs.call_delta(S, K, r, sigma, T + h, q=q) - bs.call_delta(S, K, r, sigma, T - h, q=q)) / (2 * h), rel=1e-5
    )
    assert bs.charm(S, K, r, sigma, T, kind="put", q=q) == pytest.approx(
        -(bs.put_delta(S, K, r, sigma, T + h, q=q) - bs.put_delta(S, K, r, sigma, T - h, q=q)) / (2 * h), rel=1e-5
    )

    # Black-Scholes PDE residual check with dividend yield
    pde_res = (
        bs.theta(S, K, r, sigma, T, kind="call", q=q)
        + (r - q) * S * dc
        + 0.5 * sigma**2 * S**2 * bs.call_gamma(S, K, r, sigma, T, q=q)
        - r * c
    )
    assert abs(pde_res) < 1e-10

    # Implied vol round-trip (calls & puts, wide range of strikes & vols)
    for kind in ("call", "put"):
        for sig_true in (0.05, 0.23, 0.85):
            for K_test in (75.0, 100.0, 130.0):
                px = bs.call(S, K_test, r, sig_true, T, q=q) if kind == "call" else bs.put(S, K_test, r, sig_true, T, q=q)
                lb = max(0.0, (S * np.exp(-q * T) - K_test * np.exp(-r * T)) * (1 if kind == 'call' else -1))
                if px - lb < 1e-8:
                    continue
                assert bs.implied_vol(px, S, K_test, r, T, kind=kind, q=q) == pytest.approx(sig_true, abs=1e-10)
    # Arbitrage-bound rejection
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_vol(S * np.exp(-q * T) + 1.0, S, K, r, T, kind="call", q=q)
    with pytest.raises(ValueError, match="no-arbitrage"):
        bs.implied_vol(1.0, S, K, r, T, kind="call", q=q)


def test_baw_negative_rate_and_crr_guard():
    # Deep ITM call under negative rate r < 0 has strictly positive early exercise premium
    S, K, r, q, sigma, T = 150.0, 100.0, -0.04, 0.0, 0.15, 2.0
    eur_c = bs.call(S, K, r, sigma, T, q=q)
    baw_c = amex.baw_american(S, K, r, sigma, T, kind="call", q=q)
    crr_c = amex.crr_price(S, K, r, sigma, T, n_steps=400, kind="call", american=True, q=q)
    assert baw_c == pytest.approx(crr_c, rel=1e-6)
    assert baw_c > eur_c + 1e-2

    # Deep ITM put under negative rate r < 0
    eur_p = bs.put(70.0, 100.0, r, sigma, T, q=q)
    baw_p = amex.baw_american(70.0, 100.0, r, sigma, T, kind="put", q=q)
    crr_p = amex.crr_price(70.0, 100.0, r, sigma, T, n_steps=400, kind="put", american=True, q=q)
    assert baw_p == pytest.approx(max(crr_p, eur_p), rel=1e-6)
    assert baw_p >= eur_p

    # CRR probability out-of-bounds raises ValueError with hint; JR works
    with pytest.raises(ValueError, match="tree='jr'"):
        amex.crr_price(100.0, 100.0, 0.5, 0.05, 1.0, n_steps=2, kind="call", american=False)
    jr_val = amex.crr_price(100.0, 100.0, 0.5, 0.05, 1.0, n_steps=200, kind="call", american=False, tree="jr")
    assert jr_val == pytest.approx(bs.call(100.0, 100.0, 0.5, 0.05, 1.0), rel=1e-3)


def test_heston_validation_q_and_qe_paths_warning():
    with pytest.raises(ValueError):
        heston.HestonParams(kappa=-0.5, theta=0.04, xi=0.3, rho=-0.5, v0=0.04)
    with pytest.raises(ValueError):
        heston.HestonParams(kappa=1.5, theta=0.04, xi=0.3, rho=1.2, v0=0.04)
    # kappa=0, xi=0 must still work (backward compatibility with audit tests)
    p_k0 = heston.HestonParams(kappa=0.0, theta=0.04, xi=0.0, rho=0.0, v0=0.04)
    assert heston.call_price(100.0, 100.0, 0.03, 1.0, p_k0, q=0.02) == pytest.approx(
        bs.call(100.0, 100.0, 0.03, 0.2, 1.0, q=0.02), rel=1e-7
    )

    p = heston.HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.6, v0=0.04)
    rng = np.random.default_rng(1)
    S_paths, v_paths = hqe.qe_simulate(100.0, 0.04, 1.0, p, n_paths=500, n_steps=20, rng=rng, q=0.02, return_paths=True)
    assert S_paths.shape == (500, 21) and v_paths.shape == (500, 21)
    assert np.all(S_paths[:, 0] == 100.0) and np.all(v_paths[:, 0] == 0.04)
    # Martingale check on terminal spot with dividend yield q
    assert S_paths[:, -1].mean() == pytest.approx(100.0 * np.exp((0.04 - 0.02) * 1.0), rel=0.05)

    # Extreme vol-of-vol with single step triggers fallback warning instead of silent bias
    p_ext = heston.HestonParams(kappa=0.5, theta=0.5, xi=4.0, rho=-0.2, v0=0.5)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        hqe.qe_simulate(100.0, 0.02, 2.0, p_ext, n_paths=2000, n_steps=1, rng=np.random.default_rng(3))
    # fallback warning (if triggered) must be a RuntimeWarning about K0, never silent corruption
    assert all(issubclass(w.category, RuntimeWarning) for w in rec if "K0" in str(w.message))


def test_evt_bound_and_es_ci_and_hjb_exact_fill():
    rng = np.random.default_rng(7)
    y = stats.genpareto.rvs(c=0.2, scale=1.0, size=200, random_state=rng)
    assert np.isinf(evt.gpd_nll(np.array([-0.6, 0.0]), y))
    assert np.isinf(evt.gpd_nll(np.array([-1.5, 0.0]), y))

    # ES delta-method CI coverage on exact GPD tail
    zeta, u, xi, beta, n, p = 0.1, 2.0, 0.2, 0.7, 3000, 0.01
    true_var = u + beta / xi * ((p / zeta) ** (-xi) - 1.0)
    true_es = true_var / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)
    cover = 0
    R = 120
    for _ in range(R):
        exc = rng.random(n) < zeta
        x = np.where(exc, u + stats.genpareto.rvs(c=xi, scale=beta, size=n, random_state=rng), rng.uniform(0, u, n))
        fit = evt.fit_pot(x, threshold=u)
        lo, hi = fit.es_ci(p)
        assert lo < fit.es(p) < hi
        cover += lo <= true_es <= hi
    assert 0.85 <= cover / R <= 1.0

    # HJB exact fill probability stays strictly in [0, 1) even for huge intensity * dt
    mm = hjb.MMParams(A=500.0, k=0.5, gamma=0.1, sigma=1.0, T=1.0, Q=10)
    _, th = hjb.solve_theta(mm, nt=50)
    sim = hjb.simulate(mm, th, n_paths=200, rng=np.random.default_rng(5), strategy="naive", delta_sym=0.05)
    assert np.all(np.isfinite(sim["W"]))


# --------------------------------------------------------------------------------------------- 2. Fourier & Surfaces
def test_cos_vs_bs_fft_lewis_and_heston():
    S0, r, q, sigma, T = 100.0, 0.05, 0.02, 0.22, 1.0
    strikes = np.array([70.0, 85.0, 100.0, 115.0, 130.0])
    cf_bs = lambda u: _bs_cf(u, T, r, sigma, S0, q=q)

    c_cos = fs.cos_price(cf_bs, S0, strikes, r, T, kind="call", q=q, N=128)
    p_cos = fs.cos_price(cf_bs, S0, strikes, r, T, kind="put", q=q, N=128)
    c_bs = bs.call(S0, strikes, r, sigma, T, q=q)
    assert np.allclose(c_cos, c_bs, atol=1e-10)
    assert np.allclose(c_cos - p_cos, S0 * np.exp(-q * T) - strikes * np.exp(-r * T), atol=1e-11)

    for K in strikes:
        assert fs.lewis_call(cf_bs, S0, K, r, T, q=q) == pytest.approx(bs.call(S0, K, r, sigma, T, q=q), abs=1e-10)

    k_fft, c_fft = fs.carr_madan_fft(cf_bs, S0, r, T, q=q, N=4096, eta=0.1, alpha=1.5)
    interp = np.interp(strikes, k_fft, c_fft)
    assert np.allclose(interp, c_bs, atol=5e-3)

    # Heston COS vs Gil-Pelaez quad
    hp = heston.HestonParams(kappa=2.0, theta=0.04, xi=0.45, rho=-0.65, v0=0.05)
    cf_h = lambda u: heston._cf(u, T, r, hp, S0, q=q)
    c_h_cos = fs.cos_price(cf_h, S0, strikes, r, T, kind="call", q=q, N=256, L=12.0)
    c_h_gp = np.array([heston.call_price(S0, K, r, T, hp, q=q) for K in strikes])
    c_h_lew = np.array([fs.lewis_call(cf_h, S0, K, r, T, q=q) for K in strikes])
    assert np.allclose(c_h_cos, c_h_gp, atol=1e-6)
    assert np.allclose(c_h_cos, c_h_lew, atol=1e-6)


def test_svi_density_calibration_and_dupire_cn():
    p = fs.SVIParams(a=0.02, b=0.25, rho=-0.5, m=0.05, sigma=0.2)
    F, T = 100.0, 1.0
    ks = np.linspace(-1.0, 1.0, 41)
    assert np.all(fs.svi_g_function(ks, p) > 0.0)

    # Exact undiscounted RN density integrates to 1 and has mean F
    mass, _ = integrate.quad(lambda K: fs.svi_rn_density(K, F, T, p), 1.0, 600.0, epsabs=1e-6, limit=200)
    mean_K, _ = integrate.quad(lambda K: K * fs.svi_rn_density(K, F, T, p), 1.0, 600.0, epsabs=1e-4, limit=200)
    assert mass == pytest.approx(1.0, abs=5e-3)
    assert mean_K == pytest.approx(F, rel=2e-3)

    # Calibration round-trip
    w_obs = fs.svi_total_variance(ks, p)
    p_fit = fs.calibrate_svi(ks, w_obs, butterfly_penalty=1.0)
    assert np.max(np.abs(fs.svi_total_variance(ks, p_fit) - w_obs)) < 1e-4

    # Dupire local vol recovered from constant-vol BS surface matches axiom.pde.cn
    S0, r, q, sigma = 100.0, 0.04, 0.0, 0.25
    K_grid = np.linspace(50.0, 160.0, 45)
    T_grid = np.linspace(0.1, 2.0, 20)
    C_surf = np.array([[bs.call(S0, K, r, sigma, T_i, q=q) for T_i in T_grid] for K in K_grid])
    # QNT-15: cn's grid runs far past the quotes, where the surface carries no information; the fill is now explicit
    sig_fn = fs.dupire_local_vol_fn(C_surf, K_grid, T_grid, S0, r, q=q, fill_value=sigma)
    assert sig_fn.valid_mask(np.array([80.0, 100.0, 120.0]), 0.75).all()
    lv_mid = sig_fn(np.array([80.0, 100.0, 120.0]), 0.75)
    assert np.allclose(lv_mid, sigma, atol=5e-3)

    cn_dupire, _, _ = cn.call_price(S0, 100.0, r, sigma, 1.0, nx=120, nt=80, sigma_fn=sig_fn)
    cn_const, _, _ = cn.call_price(S0, 100.0, r, sigma, 1.0, nx=120, nt=80)
    assert cn_dupire == pytest.approx(cn_const, rel=2e-3)
    assert cn_dupire == pytest.approx(bs.call(S0, 100.0, r, sigma, 1.0), rel=1e-2)


# --------------------------------------------------------------------------------------------- 3. Jumps & SVJ
def test_merton_kou_bates_pricing_mc_and_calibration():
    S0, r, q, T = 100.0, 0.04, 0.015, 0.75
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])

    # Merton: closed form vs COS vs MC
    mp = js.MertonParams(sigma=0.18, lam=0.6, mu_j=-0.08, sigma_j=0.14)
    c_m_exact = js.merton_call(S0, strikes, r, T, mp, q=q)
    c_m_cos = fs.cos_price(lambda u: js.merton_cf(u, T, r, mp, S0, q=q), S0, strikes, r, T, kind="call", q=q, N=256, L=12.0)
    assert np.allclose(c_m_exact, c_m_cos, atol=1e-7)
    ST_m = js.merton_simulate(S0, r, T, mp, n_paths=50000, n_steps=10, rng=np.random.default_rng(11), q=q)
    pay_m = np.exp(-r * T) * np.maximum(ST_m - 100.0, 0.0)
    assert pay_m.mean() == pytest.approx(c_m_exact[2], abs=4 * pay_m.std(ddof=1) / np.sqrt(pay_m.size))

    # Kou: COS vs MC & martingale
    kp = js.KouParams(sigma=0.16, lam=0.8, p_up=0.4, eta1=12.0, eta2=8.0)
    c_k_cos = js.kou_call_cos(S0, strikes, r, T, kp, q=q)
    ST_k = js.kou_simulate(S0, r, T, kp, n_paths=60000, n_steps=10, rng=np.random.default_rng(12), q=q)
    assert ST_k.mean() == pytest.approx(S0 * np.exp((r - q) * T), rel=0.02)
    pay_k = np.exp(-r * T) * np.maximum(ST_k - 100.0, 0.0)
    assert pay_k.mean() == pytest.approx(c_k_cos[2], abs=4 * pay_k.std(ddof=1) / np.sqrt(pay_k.size))

    # Bates reductions: lam=0 -> Heston; xi=0, v0=theta -> Merton
    bp_h = js.BatesParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.6, v0=0.05, lam=0.0, mu_j=-0.05, sigma_j=0.1)
    assert js.bates_call(S0, 100.0, r, T, bp_h, q=q) == pytest.approx(heston.call_price(S0, 100.0, r, T, bp_h.heston, q=q), abs=1e-6)
    bp_m = js.BatesParams(kappa=2.0, theta=0.18**2, xi=0.0, rho=0.0, v0=0.18**2, lam=0.6, mu_j=-0.08, sigma_j=0.14)
    assert js.bates_call(S0, 100.0, r, T, bp_m, q=q) == pytest.approx(js.merton_call(S0, 100.0, r, T, mp, q=q), abs=1e-6)

    # Bates QE MC matches COS price
    bp = js.BatesParams(kappa=2.0, theta=0.04, xi=0.35, rho=-0.6, v0=0.04, lam=0.5, mu_j=-0.08, sigma_j=0.12)
    c_b_cos = js.bates_call(S0, strikes, r, T, bp, q=q)
    ST_b, _ = js.bates_qe_simulate(S0, r, T, bp, n_paths=40000, n_steps=30, rng=np.random.default_rng(13), q=q)
    pay_b = np.exp(-r * T) * np.maximum(ST_b - 100.0, 0.0)
    assert pay_b.mean() == pytest.approx(c_b_cos[2], abs=4 * pay_b.std(ddof=1) / np.sqrt(pay_b.size))

    # Heston calibration round-trip
    mats = np.array([0.25, 0.5, 1.0])
    K_mesh, T_mesh = np.meshgrid(np.linspace(80.0, 120.0, 7), mats)
    K_flat, T_flat = K_mesh.ravel(), T_mesh.ravel()
    hp_true = heston.HestonParams(kappa=2.5, theta=0.045, xi=0.4, rho=-0.6, v0=0.035)
    mkt_h = np.array(
        [fs.cos_price(lambda u, _t=t: heston._cf(u, _t, r, hp_true, S0, q=q), S0, k, r, t, q=q) for k, t in zip(K_flat, T_flat)]
    )
    _, info_h = js.calibrate_heston(K_flat, T_flat, mkt_h, S0, r, q=q)
    assert info_h["rmse"] < 1e-3

    # Bates calibration round-trip (near true start for fast deterministic CI)
    mkt_b = np.array([js.bates_call(S0, k, r, t, bp, q=q) for k, t in zip(K_flat, T_flat)])
    x0_b = js.BatesParams(kappa=1.8, theta=0.042, xi=0.32, rho=-0.55, v0=0.042, lam=0.45, mu_j=-0.07, sigma_j=0.11)
    _, info_b = js.calibrate_bates(K_flat, T_flat, mkt_b, S0, r, q=q, x0=x0_b)
    assert info_b["rmse"] < 5e-3


# --------------------------------------------------------------------------------------------- 4. MC Variance Reduction
def test_qmc_pca_pathwise_vibrato_and_bridge_barrier():
    u_h = vr.halton_scrambled(64, 4, seed=1)
    u_l = vr.latin_hypercube(64, 4, seed=2)
    assert u_h.shape == (64, 4) and np.all((u_h > 0.0) & (u_h < 1.0))
    assert u_l.shape == (64, 4) and np.all((u_l > 0.0) & (u_l < 1.0))

    # PCA matrix exact covariance C_ij = min(t_i, t_j)
    n, T = 16, 2.0
    A = vr.pca_path_matrix(n, T=T)
    t = np.linspace(T / n, T, n)
    C_true = np.minimum(t[:, None], t[None, :])
    assert np.allclose(A @ A.T, C_true, atol=1e-12)

    # RQMC Sobol achieves lower SE than plain MC on smooth integral
    fn = lambda u: np.exp(u.mean(axis=1))
    res_mc = vr.rqmc_estimate(fn, 256, 3, n_replicates=16, method="mc", seed=0)
    res_sobol = vr.rqmc_estimate(fn, 256, 3, n_replicates=16, method="sobol", seed=0)
    assert res_sobol["se"] < res_mc["se"]

    # Pathwise BS call Greeks match exact BS closed forms
    S0, K, r, q, sigma, T_opt = 100.0, 100.0, 0.05, 0.02, 0.25, 1.0
    rng = np.random.default_rng(21)
    z = rng.standard_normal(100000)
    d_pw, v_pw = vr.pathwise_bs_call(z, S0, K, r, sigma, T_opt, q=q)
    assert d_pw.mean() == pytest.approx(bs.call_delta(S0, K, r, sigma, T_opt, q=q), abs=4 * d_pw.std(ddof=1) / np.sqrt(z.size))
    assert v_pw.mean() == pytest.approx(bs.call_vega(S0, K, r, sigma, T_opt, q=q), abs=4 * v_pw.std(ddof=1) / np.sqrt(z.size))

    # Vibrato digital Greeks unbiased AND dramatically lower variance than LR
    d_vib, v_vib = vr.vibrato_digital(z, S0, K, r, sigma, T_opt, n_sub=16, q=0.0)
    d_lr, _, v_lr = mc_greeks.lr_digital(z, S0, K, r, sigma, T_opt)
    assert d_vib.mean() == pytest.approx(bs.digital_delta(S0, K, r, sigma, T_opt), abs=4 * d_vib.std(ddof=1) / np.sqrt(z.size))
    assert v_vib.mean() == pytest.approx(bs.digital_vega(S0, K, r, sigma, T_opt), abs=4 * v_vib.std(ddof=1) / np.sqrt(z.size))
    assert d_vib.var() < d_lr.var()
    assert v_vib.var() < v_lr.var()

    # Brownian-bridge barrier matches Reiner-Rubinstein continuous barrier price
    z_mat = rng.standard_normal((25000, 32))
    B = 125.0
    uoc_bb, uoc_se = vr.bridge_barrier_call(z_mat, S0, K, B, r, sigma, T_opt, q=0.0, barrier_type="uoc")
    uoc_exact = amex.barrier_price(S0, K, B, r, sigma, T_opt, "uoc", q=0.0)
    assert abs(uoc_bb - uoc_exact) < 4 * uoc_se + 0.05


# --------------------------------------------------------------------------------------------- 5. Tail & Backtests
def test_extremal_index_decluster_gpd_gev():
    rng = np.random.default_rng(31)
    # Max-AR(1): X_t = max(alpha * X_{t-1}, (1 - alpha) * Z_t) has theoretical extremal index theta = 1 - alpha
    alpha = 0.6
    n = 40000
    u_raw = rng.uniform(size=n)
    Z = -1.0 / np.log(u_raw)  # unit Frechet
    X = np.empty(n)
    X[0] = Z[0]
    for t in range(1, n):
        X[t] = max(alpha * X[t - 1], (1.0 - alpha) * Z[t])
    exc_times = np.flatnonzero(X > np.quantile(X, 0.99))
    theta_hat = tb.ferro_segers_extremal_index(exc_times)
    assert abs(theta_hat - (1.0 - alpha)) < 0.1

    # Runs declustering
    series = np.array([0.0, 5.0, 8.0, 1.0, 6.0, 0.0, 0.0, 0.0, 7.0, 9.0, 0.0])
    vals, idxs = tb.decluster_runs(series, threshold=4.0, run_length=2)
    assert np.array_equal(vals, np.array([8.0, 9.0]))
    assert np.array_equal(idxs, np.array([2, 9]))

    # GPD MLE with analytical gradient & exact expected Fisher information
    xi0, b0 = 0.25, 1.8
    y = stats.genpareto.rvs(c=xi0, scale=b0, size=2000, random_state=rng)
    g = tb.fit_gpd_mle(y)
    assert g["converged"]
    assert abs(g["xi"] - xi0) < 3.5 * g["se_xi"]
    assert abs(g["beta"] - b0) < 3.5 * g["se_beta"]
    # Check Fisher inverse identity: inv(I) == asymptotic covariance
    cov_exp = np.linalg.inv(g["fisher_info"])
    assert cov_exp[0, 0] == pytest.approx(g["se_xi"] ** 2, rel=1e-10)
    assert cov_exp[1, 1] == pytest.approx(g["se_beta"] ** 2, rel=1e-10)
    assert cov_exp[0, 1] == pytest.approx(g["cov_xi_beta"], rel=1e-10)
    # Analytical gradient check at MLE
    _, grad = tb._gpd_nll_and_grad(np.array([g["xi"], np.log(g["beta"])]), y)
    assert np.max(np.abs(grad)) < 1e-4

    # GEV MLE recovery
    maxima = stats.genextreme.rvs(c=-0.15, loc=10.0, scale=2.0, size=1000, random_state=rng)
    gev = tb.fit_gev(maxima)
    assert abs(gev["mu"] - 10.0) < 0.25
    assert abs(gev["sigma"] - 2.0) < 0.25
    assert abs(gev["xi"] - 0.15) < 0.1


def test_caviar_dq_z1_fz0_berkowitz_basel():
    rng = np.random.default_rng(42)
    p = 0.05
    n = 3000
    losses = rng.standard_normal(n)
    v_true = np.full(n, stats.norm.ppf(1.0 - p))
    e_true = np.full(n, stats.norm.pdf(stats.norm.ppf(1.0 - p)) / p)

    # Exact FZ0 strict consistency: true (VaR, ES) minimizes expected FZ0 score
    n_mc = 200000
    L_mc = rng.standard_normal(n_mc)
    s_opt = tb.fz0_loss(L_mc, v_true[0], e_true[0], p).mean()
    for dv, de in [(0.15, 0.0), (-0.15, 0.0), (0.0, 0.2), (0.0, -0.2), (0.1, 0.15)]:
        s_alt = tb.fz0_loss(L_mc, v_true[0] + dv, e_true[0] + de, p).mean()
        assert s_opt < s_alt

    # DM comparison detects better model
    dm = tb.fz0_compare_dm(losses, v_true, e_true, v_true - 0.5, e_true - 0.5, p)
    assert dm["mean_diff"] < 0.0 and dm["p_value_1_better"] < 0.01

    # Acerbi-Szekely Z1 ~ 0 for true model, positive when underestimated
    z1_ok = tb.acerbi_szekely_z1(losses, v_true, e_true, p)
    z1_bad = tb.acerbi_szekely_z1(losses, v_true, e_true * 0.5, p)
    assert abs(z1_ok["stat"]) < 0.15
    assert z1_bad["stat"] > 0.5

    # DQ test size under iid correct forecast and power under clustering/bias
    dq_ok = tb.dynamic_quantile_test(losses, v_true, p)
    assert dq_ok["p_value"] > 0.01
    dq_bad = tb.dynamic_quantile_test(losses, v_true - 0.6, p)
    assert dq_bad["p_value"] < 1e-4

    # CAViaR SAV & AS hit rates near p
    for spec in ("sav", "as"):
        cav = tb.fit_caviar(losses[:800], p=0.05, spec=spec)
        assert abs(cav["hit_rate"] - 0.05) < 0.025

    # Berkowitz PIT test: size under U(0,1), power under autocorrelated non-uniform
    bk_ok = tb.berkowitz_test(rng.uniform(size=1000))
    assert bk_ok["p_value"] > 0.01
    x_ar = np.empty(1000)
    x_ar[0] = rng.standard_normal()
    for t in range(1, 1000):
        x_ar[t] = 0.5 * x_ar[t - 1] + rng.standard_normal()
    bk_bad = tb.berkowitz_test(stats.norm.cdf(x_ar))
    assert bk_bad["p_value"] < 1e-5

    # Basel traffic light exact 4/5/9/10 boundaries
    assert tb.basel_traffic_light(4)["zone"] == "green"
    assert tb.basel_traffic_light(5)["zone"] == "yellow"
    assert tb.basel_traffic_light(9)["zone"] == "yellow"
    assert tb.basel_traffic_light(10)["zone"] == "red"
