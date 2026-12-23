"""Regression tests for docs/overhaul/QUANT_RESEARCH_AUDIT.md (QNT-01..22). References are independent of the code."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from axiom.app import analyses_quant_v2 as aq
from axiom.app import simlab_pairs, simlab_quant_v2, strategy
from axiom.app.analyses import Resolved, validate_params
from axiom.portfolio.optimizers import cvar_min
from axiom.pricing import american_and_exotics as amex
from axiom.pricing import bs, rates, sabr
from axiom.pricing import fourier_and_surfaces as fs
from axiom.pricing.asian import geometric_asian_call
from axiom.risk import coherent_and_drawdown as crd
from axiom.stochastic import heston
from axiom.stochastic import jumps_and_svj as js


def _bs(S, K, r, s, T, kind="call"):
    phi = 1.0 if kind == "call" else -1.0
    d1 = (math.log(S / K) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
    return phi * (S * ndtr(phi * d1) - K * math.exp(-r * T) * ndtr(phi * (d1 - s * math.sqrt(T))))


def test_qnt01_app_kelly_uses_simple_returns():
    rng = np.random.default_rng(0)
    simple = rng.normal(0.10 / 252, 0.40 / math.sqrt(252), 3000)
    price = 100.0 * np.cumprod(np.concatenate([[1.0], 1.0 + simple]))
    res = Resolved(["close"], pd.DataFrame({"close": price}), [], [], False)
    p = {"input_kind": "price", "alpha": 0.95, "gamma": 10.0, "kelly_fraction": 1.0, "rf_annual": 0.0}
    out = aq._run_coherent_risk(res, p)
    kv = dict(next(t for t in out["tables"] if "Kelly" in t["title"])["rows"])
    expected = simple.mean() * 252 / (simple.var(ddof=1) * 252)
    assert kv["kelly_leverage"] == pytest.approx(expected, rel=1e-9)


def test_qnt02_drawdown_probability_is_labelled_and_right_with_rf():
    out = crd.fractional_kelly(0.08, 0.2, 1.0, rf=0.02)
    assert "prob_drawdown_20pct" not in out
    # Monte Carlo of P(log wealth ever below log 0.8), Brownian-bridge corrected
    f = out["leverage"]
    nu, s = 0.02 + f * 0.06 - 0.5 * (f * 0.2) ** 2, f * 0.2
    rng = np.random.default_rng(1)
    n, dt, b = 20000, 0.25, math.log(0.8)
    x, alive = np.zeros(n), np.ones(n)
    for _ in range(int(150 / dt)):
        y = x + nu * dt + s * math.sqrt(dt) * rng.standard_normal(n)
        alive *= np.where((y > b) & (x > b), 1.0 - np.exp(-2 * np.maximum(x - b, 0) * np.maximum(y - b, 0) / (s * s * dt)), 0.0)
        x = y
    assert out["prob_ever_below_start_20pct"] == pytest.approx(1.0 - alive.mean(), abs=0.012)


def test_qnt03_raw_price_pairs_hedge_is_share_ratio():
    px = np.array([48.0, 48.0, 58.0, 58.0])
    py = 200.0 + 3.0 * px
    r = simlab_pairs.simulate_pair(py, px, np.full(4, 3.0), np.array([1, 1, 1, 1]), cash0=10000.0, cost=0.0,
                                   borrow_per_bar=0.0, frac=1.0, log=False)
    assert np.allclose(r["equity"], 10000.0, atol=1e-8, rtol=0)


@pytest.mark.parametrize("T", [0.2, 1.25, 1.75])
def test_qnt04_off_grid_bond_schedule_and_accrued(T):
    times, cf = rates.bond_cashflows(100.0, 0.06, T, 2)
    n = math.ceil(T * 2 - 1e-9)
    assert len(times) == n
    assert np.allclose(times, [T - 0.5 * k for k in range(n - 1, -1, -1)])
    m = rates.bond_risk_metrics(100.0, 0.06, T, 0.06, 2)
    dirty = sum(c * 1.03 ** (-2 * t) for t, c in zip(times, cf))
    assert m["price"] == pytest.approx(dirty)
    assert m["accrued_interest"] == pytest.approx(3.0 * (n - 2 * T))
    assert m["clean_price"] == pytest.approx(100.0, abs=0.05)


@pytest.mark.parametrize("lam,T", [(50.0, 1.0), (20.0, 5.0)])
def test_qnt05_merton_series_not_truncated(lam, T):
    p = js.MertonParams(sigma=0.2, lam=lam, mu_j=-0.02, sigma_j=0.1)
    ref = fs.lewis_call(lambda u: js.merton_cf(u, T, 0.03, p, 100.0), 100.0, 100.0, 0.03, T)
    assert js.merton_call(100.0, 100.0, 0.03, T, p) == pytest.approx(ref, abs=1e-7)
    with pytest.raises(ValueError):
        js.merton_call(100.0, 100.0, 0.03, T, p, n_terms=40)


@pytest.mark.parametrize("tau", [0.15, 0.5, 2.0, 8.0])
def test_qnt06_nelson_siegel_global_fit(tau):
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30.0])
    x = t / tau
    l1 = (1 - np.exp(-x)) / x
    y = 0.04 - 0.02 * l1 + 0.03 * (l1 - np.exp(-x))
    p, rmse = rates.fit_nelson_siegel(t, y)
    assert rmse < 1e-6
    assert p.tau1 == pytest.approx(tau, rel=1e-3)


@pytest.mark.parametrize("S,K,r,q,kind", [(80, 100, 0.1, 0.0, "put"), (100, 100, 0.02, 0.06, "call"),
                                          (90, 100, 0.08, 0.03, "put"), (120, 100, 0.01, 0.05, "call")])
def test_qnt07_american_zero_vol_is_best_exercise_time(S, K, r, q, kind):
    phi = 1 if kind == "call" else -1
    t = np.linspace(0, 1, 200001)
    ref = float(np.max(np.maximum(phi * (S * np.exp(-q * t) - K * np.exp(-r * t)), 0)))
    for v in (amex.crr_price(S, K, r, 0.0, 1.0, kind=kind, q=q), amex.baw_american(S, K, r, 0.0, 1.0, kind=kind, q=q)):
        assert v == pytest.approx(ref, abs=1e-8)


def _bs_cf(S, r, s, T):
    return lambda u: np.exp(1j * u * (math.log(S) + (r - 0.5 * s * s) * T) - 0.5 * s * s * u * u * T)


@pytest.mark.parametrize("s", [0.01, 0.05, 0.2, 1.0, 2.0])
@pytest.mark.parametrize("T", [1 / 8760, 1 / 365, 0.1, 1.0, 30.0])
def test_qnt08_cos_default_accuracy_or_warning(s, T):
    K = np.array([80.0, 100.0, 120.0])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = fs.cos_price(_bs_cf(100.0, 0.03, s, T), 100.0, K, 0.03, T)
    ref = np.array([_bs(100.0, k, 0.03, s, T) for k in K])
    assert np.max(np.abs(got - ref)) < 1e-6 or any("converge" in str(x.message) for x in w)


def test_qnt08_cos_wide_strikes_and_long_heston():
    K = np.array([1.0, 100.0, 10000.0])
    got = fs.cos_price(_bs_cf(100.0, 0.0, 0.2, 0.1), 100.0, K, 0.0, 0.1)
    assert np.allclose(got, [99.0, _bs(100, 100, 0.0, 0.2, 0.1), 0.0], atol=1e-6)
    hp = heston.HestonParams(kappa=0.5, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
    cf = lambda u: heston._cf(u, 10.0, 0.0, hp, 100.0)
    ref = fs.cos_price(cf, 100.0, 100.0, 0.0, 10.0, N=16384, L=20.0)
    assert fs.cos_price(cf, 100.0, 100.0, 0.0, 10.0) == pytest.approx(ref, abs=1e-4)


def test_qnt09_benchmark_shares_first_tradable_bar():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))
    res = Resolved(["close"], pd.DataFrame({"close": c}), [], [], False)
    p = validate_params(strategy.PARAMS, {"rule": "sma_cross"})
    out = strategy.run(res, p)
    kv = {row[0]: row[1:] for row in out["tables"][0]["rows"]}
    w = p["sma_slow"]  # signal first defined at bar w-1, first possible fill at bar w
    bh_eq = np.asarray(next(s for s in out["series"] if s["title"].startswith("Equity: strategy"))["columns"]["buy and hold"])
    assert np.all(bh_eq[:w] == p["initial_cash"]) and bh_eq[w] != p["initial_cash"]
    r = bh_eq[w:] / bh_eq[w - 1:-1] - 1.0
    assert kv["Sharpe ratio (risk-free rate 0)"][1] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(p["periods_per_year"]))


@pytest.mark.parametrize("s,K,T", [(0.2, 160, 0.1), (0.2, 150, 0.08), (0.3, 170, 0.05), (0.1, 200, 0.25)])
def test_qnt10_implied_vol_tiny_prices(s, K, T):
    price = float(_bs(100.0, K, 0.0, s, T))
    # direct formula: price is representable even when tiny
    assert bs.implied_vol(price, 100.0, K, 0.0, T) == pytest.approx(s, abs=1e-6)


def test_qnt10_implied_vol_roundtrip_or_raise():
    for s in (0.01, 0.1, 0.5, 2.0):
        for K in (20, 60, 90, 100, 110, 160, 500):
            for T in (0.01, 0.25, 2.0):
                for kind in ("call", "put"):
                    fn = bs.call if kind == "call" else bs.put
                    price = fn(100.0, K, 0.03, s, T)
                    try:
                        iv = bs.implied_vol(price, 100.0, K, 0.03, T, kind=kind)
                    except ValueError:
                        continue
                    assert iv == pytest.approx(s, abs=1e-6), (s, K, T, kind)


def test_qnt11_small_kappa_and_sigma_limits():
    r, th, s, tau = 0.03, 0.04, 0.01, 5.0
    lim = math.exp(-r * tau + s * s * tau**3 / 6)
    for k in (1e-12, 1e-10, 1e-7):
        assert rates.vasicek_zcb(r, tau, rates.VasicekParams(k, th, s)) == pytest.approx(lim, abs=1e-6)
    for k in (0.0019999, 0.002, 0.0020001):  # around the series switch
        B = (1 - math.exp(-k * tau)) / k
        ref = math.exp((th - s * s / (2 * k * k)) * (B - tau) - s * s * B * B / (4 * k) - B * r)
        assert rates.vasicek_zcb(r, tau, rates.VasicekParams(k, th, s)) == pytest.approx(ref, abs=1e-8)
    z0 = rates.cir_zcb(r, tau, rates.CIRParams(0.5, th, 0.0))
    for sig in (1e-10, 1e-7, 1e-5):
        assert rates.cir_zcb(r, tau, rates.CIRParams(0.5, th, sig)) == pytest.approx(z0, abs=1e-9)
    K = 0.8
    o0 = rates.cir_bond_option(r, 1.0, 5.0, K, rates.CIRParams(0.5, th, 0.0))
    for sig in (1e-7, 1e-5):
        assert rates.cir_bond_option(r, 1.0, 5.0, K, rates.CIRParams(0.5, th, sig)) == pytest.approx(o0, abs=1e-6)


def test_qnt12_heston_small_xi_and_expiry():
    def price(xi):
        return heston.call_price(100, 100, 0.03, 1.0, heston.HestonParams(1.5, 0.04, xi, -0.5, 0.04))

    ref = _bs(100, 100, 0.03, 0.2, 1.0)
    for xi in (0.0, 1e-12, 1e-10, 2e-8, 1e-6, 1e-4):
        assert price(xi) == pytest.approx(ref, abs=2e-4), xi
    p = heston.HestonParams(1.5, 0.04, 0.3, -0.5, 0.04)
    assert heston.call_price(110, 100, 0.03, 0.0, p) == 10.0
    assert heston.call_price(100, 200, 0.03, 0.02, p) >= 0.0


def test_qnt13_psor_reports_non_convergence():
    assert amex.psor_american(100, 100, 0.05, 0.2, 1.0, nx=80, nt=40).converged
    with pytest.warns(RuntimeWarning, match="PSOR"):
        res = amex.psor_american(100, 100, 0.05, 0.2, 1.0, nx=80, nt=40, max_iter=1)
    assert not res.converged and res.residual > 1e-9


@pytest.mark.parametrize("i", range(6))
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_qnt14_non_finite_inputs_raise(i, bad):
    a = [100.0, 100.0, 0.02, 0.2, 1.0, 0.0]
    a[i] = bad
    for fn in (bs.call, bs.put):
        with pytest.raises(ValueError):
            fn(*a[:5], q=a[5])
    with pytest.raises(ValueError):
        bs.implied_vol(8.0, a[0], a[1], a[2], a[4], q=a[5]) if i != 3 else bs.implied_vol(bad, 100, 100, 0.02, 1.0)


def test_qnt14_put_accepts_list_spot():
    got = bs.put([90.0, 110.0], 100.0, 0.02, 0.2, 1.0)
    assert np.allclose(got, [_bs(s, 100, 0.02, 0.2, 1.0, "put") for s in (90, 110)])


def test_qnt15_dupire_never_substitutes():
    K, T = np.linspace(40, 250, 85), np.linspace(0.05, 2.0, 40)
    C = np.array([[_bs(100, k, 0.0, 0.2, t) for t in T] for k in K])
    fn = fs.dupire_local_vol_fn(C, K, T, 100.0, 0.0)
    for t in (0.05, 0.5, 1.5):
        lv = fn(K, t)
        ok = np.isfinite(lv)
        assert np.all(np.abs(lv[ok] - 0.2) < 0.01), (t, lv[ok].min(), lv[ok].max())
        assert ok.any() and (t < 1 or ok[(K >= 80) & (K <= 140)].all())
        assert np.array_equal(fn.valid_mask(K, t), ok)
    filled = fs.dupire_local_vol_fn(C, K, T, 100.0, 0.0, fill_value=0.33)
    assert filled(np.array([40.0]), 0.05)[0] == 0.33


@pytest.mark.parametrize("scale", [1e-4, 1e-3, 1.0, 10.0])
def test_qnt16_svi_fit_is_scale_invariant(scale):
    k = np.linspace(-0.4, 0.4, 21)
    w = scale * (0.02 + 0.1 * (-0.5 * k + np.sqrt(k * k + 0.01)))
    p = fs.calibrate_svi(k, w)
    assert np.max(np.abs(fs.svi_total_variance(k, p) / w - 1)) < 1e-3


def test_qnt17_geometric_asian_zero_vol():
    assert geometric_asian_call(100, 100, 0.0, 0.0, 1.0, 12) == pytest.approx(0.0, abs=1e-10)
    mean_t = np.mean(np.arange(1, 13) / 12)
    ref = math.exp(-0.05) * (100 * math.exp(0.05 * mean_t) - 90)
    assert geometric_asian_call(100, 90, 0.05, 0.0, 1.0, 12) == pytest.approx(ref)


def test_qnt18_barrier_negative_rate_without_rebate():
    a = dict(S=100, K=100, H=90, r=-0.03, sigma=0.2, T=1.0, q=-0.01)
    out = amex.barrier_price(barrier_type="doc", **a)
    # in/out parity against the vanilla
    vanilla = _bs_q_ref(100, 100, -0.03, -0.01, 0.2, 1.0)
    assert out + amex.barrier_price(barrier_type="dic", **a) == pytest.approx(vanilla)
    assert 0 < out < vanilla


def _bs_q_ref(S, K, r, q, s, T):
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * math.sqrt(T))
    return S * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d1 - s * math.sqrt(T))


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_qnt19_gap_through_take_profit_fills_at_open(side):
    far = 120.0 if side > 0 else 80.0
    o, h = np.array([100, 100, far]), np.array([100, 101, 125.0])
    low, c = np.array([100, 99, 75.0]), np.array([100, 100, 100.0])
    bt = strategy.simulate(o, h, low, c, side * np.ones(3), initial_cash=1000.0, fee_bps=0, slippage_bps=0,
                           stop_loss_pct=10.0, take_profit_pct=10.0)
    assert (bt.fills[1]["price"], bt.fills[1]["reason"]) == (far, "take-profit")


def test_qnt20_short_weights_respect_max_weight():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.01, 300)
    R = np.column_stack([m + d + rng.normal(0, 0.001, 300) for d in (0.004, 0.004, 0.004, 0.004, -0.004)])
    out = cvar_min(R, 0.95, long_only=False, max_weight=0.5)
    assert np.all(np.abs(out["w"]) <= 0.5 + 1e-9)
    cd = crd.cdar_portfolio_min(R, alpha=0.95, long_only=False, max_weight=0.5)
    assert np.all(np.abs(cd["weights"]) <= 0.5 + 1e-9)


def test_qnt21_sabr_rejects_non_positive_vol():
    with pytest.raises(ValueError, match="non-positive"):
        sabr.implied_vol_lognormal(0.03, 0.03, 30.0, sabr.SABRParams(alpha=0.02, beta=0.5, rho=-0.9, nu=3.0))


def test_qnt22_cir_substitution_is_not_silent():
    p = validate_params(next(s for s in simlab_quant_v2.SIMULATORS_EXT if s.id == "rates_bond_lab").params, {"r0": -0.01})
    out = simlab_quant_v2._run_rates_bond_lab(p, 1)
    cols = next(s for s in out["series"] if "Zero Yield" in s["title"])["columns"]
    assert "cir" not in cols
    assert any("CIR" in t and "omitted" in t for t in out["text"])
