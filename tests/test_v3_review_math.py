"""Review findings on v0.3 mathematics. All numbers are seeded TEST DATA built here."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

from axiom.app import analyses  # noqa: F401  (must be imported before the packs)
from axiom.backtest import sharpe_inference as SI
from axiom.econometrics.causal import sun_abraham
from axiom.risk.tail_and_backtests import fit_gpd_mle
from axiom.rmt.core import mp_cdf, mp_edges
from tests.test_v3_validation_pack import kv, res_of, run, table


def few_active() -> np.ndarray:
    x = np.zeros(250)
    x[50:53] = 1.0
    return x


# ------------------------------------------------------------------------------------------------ Sharpe inference
def test_sharpe_inference_keeps_the_fields_that_are_defined():
    out = SI.sharpe_inference(few_active())
    assert list(out["undefined"]) == ["min_detectable_sr"] and "no positive variance" in out["undefined"]["min_detectable_sr"]
    assert math.isnan(out["min_detectable_sr"])
    assert all(math.isfinite(out[k]) for k in ("se", "se_null", "z", "psr", "p_value", "min_trl"))
    high = SI.sharpe_inference(few_active(), sr_star=0.3)  # V(SR0) <= 0, V at the estimate is positive
    assert set(high["undefined"]) == {"se_null", "z", "psr", "p_value", "min_trl", "min_detectable_sr"}
    assert all(math.isnan(high[k]) for k in high["undefined"]) and math.isfinite(high["se"])
    assert SI.sharpe_inference(np.random.default_rng(0).standard_normal(100))["undefined"] == {}
    with pytest.raises(ValueError, match="rho"):
        SI.sharpe_inference(few_active(), rho=1.5)
    with pytest.raises(ValueError, match="power"):
        SI.sharpe_inference(few_active(), power=1.5)


def test_sharpe_inference_raises_when_nothing_is_defined(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("no positive variance")

    monkeypatch.setattr(SI, "sharpe_variance", fail)
    with pytest.raises(ValueError, match="no positive variance"):
        SI.sharpe_inference(few_active())


def test_sharpe_analysis_says_not_defined():
    out = run("sharpe_inference", res_of(few_active()), n_trials=50)
    s = kv(table(out, "Sharpe ratio"))
    assert s["minimum detectable Sharpe (ann.) at power 0.8"] == "not defined"
    assert 0 < s["probabilistic Sharpe ratio (PSR)"] <= 1
    assert table(out, "Effect")["rows"][0][-1] == "not defined"
    d = kv(table(out, "Deflated"))
    assert d["deflated PSR: confidence that the Sharpe exceeds it"] == "not defined"
    assert d["deflated benchmark Sharpe (ann.)"] > 0
    assert any("not defined" in t and "outside its domain" in t for t in out["text"])

    high = run("sharpe_inference", res_of(few_active()), sr_benchmark=0.3 * math.sqrt(252))
    s = kv(table(high, "Sharpe ratio"))
    for key in ("probabilistic Sharpe ratio (PSR)", "one-sided p-value", "minimum track record at 0.05 (observations)",
                "minimum track record (years)", "held / needed", "minimum detectable Sharpe (ann.) at power 0.8"):
        assert s[key] == "not defined", key
    assert table(high, "Effect")["rows"][0][2:] == ["not defined"] * 4

    clean = run("sharpe_inference", res_of(np.random.default_rng(1).standard_normal(100) * 0.01))
    assert not any("not defined" in t for t in clean["text"])


# ------------------------------------------------------------------------------------------------ GPD fit
@pytest.mark.parametrize("scale", [1e-15, 1e12])
def test_gpd_fit_does_not_depend_on_the_units(scale):
    y = stats.genpareto.rvs(1 / 3, scale=1 / 3, size=100, random_state=np.random.default_rng(0))
    a, b = fit_gpd_mle(y), fit_gpd_mle(y * scale)
    assert b["converged"] and b["xi"] == pytest.approx(a["xi"], abs=1e-6)
    assert b["beta"] == pytest.approx(a["beta"] * scale, rel=1e-6)
    assert b["se_beta"] == pytest.approx(a["se_beta"] * scale, rel=1e-6)
    assert b["loglik"] == pytest.approx(a["loglik"] - 100 * math.log(scale), abs=1e-6)
    assert a["loglik"] == pytest.approx(stats.genpareto.logpdf(y, a["xi"], 0.0, a["beta"]).sum(), abs=1e-8)


# ------------------------------------------------------------------------------------------------ Marchenko-Pastur CDF
@pytest.mark.parametrize("q", [1e-6, 0.01, 0.5, 0.999999, 1.0, 1.000001, 2.0])
def test_mp_cdf_matches_quadrature(q):
    lo, hi = mp_edges(q)
    half = 0.5 * (hi - lo)

    def dens(a):  # x = lo + half (1 - cos a)
        return (half * math.sin(a)) ** 2 / (lo + 2 * half * math.sin(a / 2) ** 2) / (2 * math.pi * q) if a else 0.0

    zero, mass = max(0.0, 1 - 1 / q), min(1.0, 1 / q)
    for x in [lo + f * (hi - lo) for f in (1e-4, 0.3, 0.9)] + ([0.04] if lo < 0.04 < hi else []):
        a = 2 * math.asin(math.sqrt((x - lo) / (2 * half)))
        points = [p for p in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3) if p < a]
        ref = quad(dens, 0, a, points=points or None, limit=200, epsabs=1e-12, epsrel=1e-12)[0]
        assert mp_cdf(x, q) == pytest.approx(zero + ref, abs=1e-8)
    assert mp_cdf(hi, q) == pytest.approx(1.0, abs=1e-12) and mp_cdf(hi + 1, q) == pytest.approx(1.0, abs=1e-12)
    assert mp_cdf(lo, q) == pytest.approx(zero, abs=1e-12) and mp_cdf(-1.0, q) == 0.0
    grid = mp_cdf(np.linspace(0, hi * 1.1, 500), q)
    assert np.all(np.diff(grid) >= -1e-12) and grid.max() <= zero + mass + 1e-12


# ------------------------------------------------------------------------------------------------ Sun-Abraham
def test_sun_abraham_does_not_count_nested_unit_effects():
    """CR1 on the within-transformed panel: unit effects are nested in the clusters, so K = regressors + time effects."""
    N, T = 60, 6
    u, t = np.repeat(np.arange(N), T), np.tile(np.arange(1, T + 1), N)
    g = np.repeat(np.r_[np.zeros(20), np.full(20, 3.0), np.full(20, 5.0)], T)
    y = np.random.default_rng(0).normal(size=N * T)
    fit = sun_abraham(y, u, t, g)

    cells = list(fit["catt"])
    D = np.column_stack([(g == c) & (np.where(g > 0, t - g, 0) == e) for c, e in cells]).astype(float)

    def within(a):  # two-way demeaning, exact on a balanced panel
        a = a.reshape(N, T, -1)
        return (a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean((0, 1), keepdims=True)).reshape(N * T, -1)

    X, yd = within(D), within(y)[:, 0]
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ yd
    scores = np.add.reduceat(X * (yd - X @ beta)[:, None], np.arange(0, N * T, T))
    K = len(cells) + (T - 1) + 1
    V = N / (N - 1) * (N * T - 1) / (N * T - K) * bread @ scores.T @ scores @ bread
    assert [fit["catt"][c] for c in cells] == pytest.approx(beta, abs=1e-10)
    assert [fit["catt_se"][c] for c in cells] == pytest.approx(np.sqrt(np.diag(V)), rel=1e-10)
