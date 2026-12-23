"""Regressions for defects the workstreams handed to each other during the 2026-12 overhaul."""

import numpy as np
import pandas as pd

from axiom.app import simlab_quant_v2
from axiom.portfolio import optimizers as O
from axiom.portfolio.study import Study


def test_risk_parity_is_stable_under_one_ulp_perturbations():
    rng = np.random.default_rng(4)  # a case where the line search used to stall 6e-10 away from the optimum
    S = np.cov(rng.standard_normal((250, 12)) * 0.01, rowvar=False)
    S2 = S * (1.0 + np.finfo(float).eps * rng.choice([-1.0, 1.0], S.shape))
    S2 = 0.5 * (S2 + S2.T)
    assert np.abs(O.risk_parity(S) - O.risk_parity(S2)).max() < 1e-13


def test_study_cache_distinguishes_panels_that_differ_only_early():
    idx = pd.bdate_range("2020-01-01", periods=420)
    X = np.random.default_rng(3).standard_normal((420, 4)) * 0.01
    panel = pd.DataFrame(X, index=idx)
    other = panel.copy()
    other.iloc[:200] *= 3.0
    study = Study(pd.Series(0.0, index=idx))
    first = study.build_all(panel)
    second = study.build_all(other)
    fresh = study.build_all(other, use_cache=False)
    assert second is not first
    for name in fresh:
        np.testing.assert_array_equal(second[name], fresh[name])


def test_heston_lab_analytic_curve_uses_the_dividend_yield():
    p = {"S0": 100.0, "r": 0.03, "q": 0.04, "T": 1.0, "kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.6,
         "v0": 0.04, "n_paths": 20000, "n_steps": 50}
    curve = simlab_quant_v2._run_heston_qe_lab(p, seed=1)["series"][0]["columns"]
    mc, cf = np.array(curve["qe_mc"]), np.array(curve["cf_exact"])
    assert not np.array_equal(mc, cf)  # an independent analytic value, not the Monte Carlo copied over
    assert np.abs(mc - cf).max() < 0.4


def test_var_backtest_reports_how_many_rolling_fits_did_not_converge():
    from test_overhaul_backend import client, upload

    idx = pd.bdate_range("2020-01-01", periods=700)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(5).standard_normal(700) * 0.01))
    c = client()
    did = upload(c, pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "close": close}))
    r = c.post("/api/analyses/var_es/run", json={"dataset_id": did, "column": "close"})
    assert r.status_code == 200, r.text
    assert "non-converged rolling fits" in r.text
