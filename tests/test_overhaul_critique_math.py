"""Regression tests for docs/overhaul/FINAL_CRITIQUE/MATHEMATICS_CRITIQUE.md (CM-01..10, 12), against independent references."""

import numpy as np
import pytest
from statsmodels.tsa.adfvalues import mackinnoncrit

from axiom.app import analyses_quant_v2 as q2
from axiom.app import simlab_quant_v2 as sq
from axiom.econometrics import causal, cointegration, diagnostics_panel, unitroot
from axiom.econometrics import vol_multivariate as vm


def test_cm01_log_har_forecasts_the_mean_variance():
    # reference: iid N(0, s^2) returns have E r^2 = s^2
    r = np.random.default_rng(0).normal(0, 0.01, 5000)
    assert vm.har_rv_fit(r * r, log_space=True).next_forecast == pytest.approx(1e-4, rel=0.2)
    rv = r * r
    rv[10] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        vm.har_rv_fit(rv, log_space=True)
    params = {p["name"]: p["default"] for a in q2.ANALYSES_EXT if a.id == "har_rv" for p in a.params}
    assert params["log_space"] is False


def _panel(cohorts, per=20, T=10, effect=2.0, seed=0):
    g = np.repeat(np.array(cohorts, float), per)
    unit = np.repeat(np.arange(g.size), T)
    t = np.tile(np.arange(1, T + 1), g.size)
    gg = g[unit]
    y = t + effect * ((gg > 0) & (t >= gg)) + np.random.default_rng(seed).normal(0, 0.01, unit.size)
    return y, unit, t, gg


def test_cm02_sun_abraham_refuses_without_never_treated():
    with pytest.raises(ValueError, match="never-treated"):
        causal.sun_abraham(*_panel([4, 7]))
    with pytest.raises(ValueError, match="not identified"):
        causal.sun_abraham(*_panel([0, 1]))  # cohort treated in every period
    es = causal.sun_abraham(*_panel([0, 4, 7]))["event_study"]
    assert all(v == pytest.approx(2.0 if e >= 0 else 0.0, abs=0.05) for e, v in es.items())


def test_cm03_not_yet_treated_excludes_own_cohort():
    g = np.repeat([6.0, 0.0], 20)
    unit, t = np.repeat(np.arange(40), 10), np.tile(np.arange(1, 11), 40)
    y = np.where(g[unit] == 6, t, 0).astype(float)  # by hand: every one-period pre-trend difference is exactly 1
    for cg in ("never_treated", "not_yet_treated"):
        att = causal.callaway_santanna(y, unit, t, g[unit], control_group=cg)["att_gt"]
        assert all(att[(6.0, float(s))] == pytest.approx(1.0) for s in range(2, 6))


@pytest.mark.parametrize("n", [200, 1000, 10000])
def test_cm04_mccrary_size_and_power(n):
    rng = np.random.default_rng(1)
    rej = np.mean([causal.mccrary_density_test(rng.standard_normal(n))["p_value"] < 0.05 for _ in range(300)])
    assert rej < 0.10
    x = rng.standard_normal(max(n, 2000))
    x[(x < 0) & (rng.random(x.size) < 0.5)] *= -1  # manipulation: half the left mass moves right
    assert causal.mccrary_density_test(x)["p_value"] < 0.01


def test_cm05_johansen_app_rank_on_driftless_walks(monkeypatch):
    monkeypatch.setattr(q2, "_raw_panel", lambda res, *a, **k: (res, list("abcde"), None, []))
    params = {"input_kind": "level", "det_order": 0, "k_ar_diff": 1, "rank": 0}
    rng = np.random.default_rng(2)
    used = []
    for _ in range(100):
        out = q2._run_johansen_vecm(np.cumsum(rng.standard_normal((60, 5)), axis=0), params)
        used.append(dict(out["tables"][0]["rows"])["rank_used"])
    assert np.mean(np.array(used) > 0) < 0.13  # was 0.24 with asymptotic drift-case values
    assert any("drift" in t for t in out["text"])


def test_cm06_engle_granger_finite_sample_cvs():
    rng = np.random.default_rng(3)
    for T, k in ((30, 1), (100, 2), (500, 4)):
        eg = cointegration.engle_granger(rng.standard_normal(T), rng.standard_normal((T, k)))
        ref = mackinnoncrit(N=k + 1, regression="c", nobs=T - 1)
        assert [eg.critical_values[s] for s in ("1%", "5%", "10%")] == pytest.approx(list(ref), abs=1e-8)


@pytest.mark.parametrize("fn", [unitroot.adf, unitroot.kpss, unitroot.pp])
def test_cm07_constant_series_refused(fn):
    for v in (0.0, 0.1, 1e6 / 3):
        with pytest.raises(ValueError, match="constant"):
            fn(np.full(100, v))


def test_cm08_mcs_pvalues_are_sequential():
    losses = np.random.default_rng(0).standard_normal((300, 4))
    out = diagnostics_panel.model_confidence_set(losses, alpha=0.10)
    p = sorted(out["p_values"].values())
    assert p.count(1.0) == 1  # HLN: only the last surviving model has p = 1
    assert out["included"] == [m for m in range(4) if m not in out["eliminated"]]
    assert all(out["p_values"][m] >= 0.10 for m in out["included"])


def _kv(out):
    return dict(out["tables"][0]["rows"])


def test_cm09_krd_sum_is_macaulay_duration():
    p = dict(r0=0.03, kappa=0.5, theta=0.04, sigma=0.01, face=100, coupon_rate=0.05, maturity=10, ytm=0.045, freq=2)
    out = sq._run_rates_bond_lab(p, 0)
    t = np.arange(1, 21) / 2
    cf = np.full(20, 2.5)
    cf[-1] += 100
    pv = cf / (1 + 0.045 / 2) ** (2 * t)
    mac = float(t @ pv / pv.sum())  # textbook Macaulay duration
    assert sum(r[1] for r in out["tables"][1]["rows"]) == pytest.approx(mac, abs=1e-5)


@pytest.mark.parametrize("n_steps", [200, 201])
def test_cm10_no_dividend_call_has_zero_exercise_premium(n_steps):
    p = dict(S0=100, K=100, r=0.05, q=0.0, sigma=0.2, T=1.0, kind="call", n_steps=n_steps, barrier_H=80, barrier_type="doc")
    assert _kv(sq._run_american_exotics(p, 0))["early_exercise_premium"] == pytest.approx(0.0, abs=1e-9)


def test_cm12_grs_output_states_excess_return_requirement(monkeypatch):
    R = np.random.default_rng(4).normal(0, 0.01, (120, 4))
    monkeypatch.setattr(q2, "_ret_panel", lambda *a, **k: (R, list("abcf"), None, []))
    out = q2._run_factor_grs_fmb(None, {"input_kind": "return", "n_factors": 1, "hac_lags": 4, "include_intercept": True})
    assert any("EXCESS" in t and "input_kind" in t for t in out["text"])
