"""Portfolio / stress / scenario analyses (axiom/app/analyses_portfolio.py) validated against closed forms, scikit-learn, statsmodels
and independent implementations. All inputs are seeded TEST DATA built here, not app content.

NOTE: axiom.app.analyses must be imported BEFORE axiom.app.analyses_portfolio (the pack is auto-discovered by analyses)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import optimize, stats

from axiom.app import analyses  # `analyses` is listed first: it must be imported before the pack
from axiom.app import analyses_portfolio as ap
from axiom.app.analyses import ANALYSES, Resolved, validate_params
from axiom.app.server import create_app
from axiom.app.state import InvalidInputError

DATES = lambda n: pd.bdate_range("2015-01-01", periods=n)  # noqa: E731


def panel(R: np.ndarray, names=None, dates=True) -> Resolved:
    names = names or [f"A{i}" for i in range(R.shape[1])]
    idx = DATES(len(R)) if dates else pd.RangeIndex(len(R))
    return Resolved(list(names), pd.DataFrame(R, columns=names, index=idx), [], [], dates)


def run(aid: str, res: Resolved, **params):
    a = ANALYSES[aid]
    out = a.fn(res, validate_params(a.params, {"input_kind": "return", **params} if any(
        s["name"] == "input_kind" for s in a.params) else params))
    return analyses.clean(out)


def table(out, title_start: str):
    return next(t for t in out["tables"] if t["title"].startswith(title_start))


def kv(t) -> dict:
    return {r[0]: r[1] for r in t["rows"]}


def corr_returns(n, k, rho, seed, vol=0.01, mu=0.0004):
    r = np.random.default_rng(seed)
    f = r.standard_normal((n, 1))
    Z = math.sqrt(rho) * f + math.sqrt(1 - rho) * r.standard_normal((n, k))
    return mu + vol * Z * (1 + 0.3 * np.arange(k) / k)


# ------------------------------------------------------------------------------------------------ registry / loading
def test_pack_loads_through_analyses_registry():
    ids = {"pf_frontier", "pf_risk", "pf_hrp", "pf_black_litterman", "pf_factor", "st_historical", "st_scenario", "st_reverse",
           "st_tail_dependence", "st_es_contribution", "rb_bootstrap", "rb_walkforward", "rb_trade_mc", "rb_kelly"}
    assert ids <= set(ANALYSES)
    assert {a.id for a in ap.ANALYSES_EXT} == ids
    assert all(ANALYSES[i] is a for a in ap.ANALYSES_EXT for i in [a.id])
    metas = {m["id"]: m for m in analyses.list_analyses()} if hasattr(analyses, "list_analyses") else {}
    for a in ap.ANALYSES_EXT:
        assert a.meta()["description"] and a.params
        assert validate_params(a.params, {})  # every default validates
        assert any(w in a.description.lower() for w in ("noisy", "no costs", "assum", "rest on", "least reliable", "understate", "heuristic", "depends", "only shows", "not a ", "not causal", "likely", "says nothing", "warning"))
    assert metas == {} or ids <= set(metas)


def test_api_runs_pack_on_uploaded_panel_and_empty_state():
    c = TestClient(create_app())
    r = c.post("/api/analyses/pf_risk/run", json={"dataset_id": "x"})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"
    R = corr_returns(400, 4, 0.4, 1)
    df = pd.DataFrame(R, columns=list("ABCD"))
    df.insert(0, "date", DATES(400).strftime("%Y-%m-%d"))
    up = c.post("/api/uploads", files={"file": ("p.csv", df.to_csv(index=False).encode(), "text/csv")})
    did = up.json()["dataset_id"]
    for aid, extra in [("pf_frontier", {}), ("pf_risk", {}), ("pf_hrp", {}), ("st_historical", {}), ("st_es_contribution", {}),
                       ("pf_black_litterman", {"views": '[{"weights": {"A": 1}, "value": 0.05}]'}),
                       ("st_scenario", {"shocks": '{"A": -0.05}'}), ("st_reverse", {})]:
        r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, "columns": list("ABCD"), "params": {"input_kind": "return", **extra}})
        assert r.status_code == 200, (aid, r.text)
        body = r.json()
        assert body["provenance"][-1]["analysis"] == aid and body["provenance"][0]["kind"] == "upload"
        assert body["result"]["tables"] and body["result"]["text"]
    bad = c.post("/api/analyses/st_scenario/run", json={"dataset_id": did, "columns": list("ABCD"), "params": {"input_kind": "return", "shocks": "{bad"}})
    assert bad.status_code == 422 or bad.status_code == 400
    assert "JSON" in bad.text


# ------------------------------------------------------------------------------------------------ covariance shrinkage
@pytest.mark.parametrize("shape", [(80, 5), (300, 12), (40, 30)])
def test_lw_identity_and_oas_match_scikit_learn(shape):
    from sklearn.covariance import OAS, LedoitWolf

    X = np.random.default_rng(shape[0]).standard_normal(shape) @ np.random.default_rng(1).standard_normal((shape[1], shape[1])) * 0.01
    S, d = ap.lw_identity(X)
    lw = LedoitWolf(assume_centered=False).fit(X)
    assert d == pytest.approx(lw.shrinkage_, rel=1e-9, abs=1e-12)
    assert np.allclose(S, lw.covariance_, rtol=1e-9, atol=1e-14)
    S2, d2 = ap.oas(X)
    o = OAS(assume_centered=False).fit(X)
    assert d2 == pytest.approx(o.shrinkage_, rel=1e-9, abs=1e-12)
    assert np.allclose(S2, o.covariance_, rtol=1e-9, atol=1e-14)


def lw_cc_loops(X):
    """Independent triple-loop implementation of the Ledoit-Wolf (2003) constant-correlation intensity from its definitions."""
    T, n = X.shape
    Xc = X - X.mean(0)
    S = np.array([[sum(Xc[t, i] * Xc[t, j] for t in range(T)) / T for j in range(n)] for i in range(n)])
    sd = np.sqrt(np.diag(S))
    rbar = np.mean([S[i, j] / (sd[i] * sd[j]) for i in range(n) for j in range(n) if i != j])
    F = np.array([[S[i, i] if i == j else rbar * sd[i] * sd[j] for j in range(n)] for i in range(n)])
    pi = sum(np.mean([(Xc[t, i] * Xc[t, j] - S[i, j]) ** 2 for t in range(T)]) for i in range(n) for j in range(n))
    rho = sum(np.mean([(Xc[t, i] * Xc[t, i] - S[i, i]) ** 2 for t in range(T)]) for i in range(n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            th = np.mean([(Xc[t, i] ** 2 - S[i, i]) * (Xc[t, i] * Xc[t, j] - S[i, j]) for t in range(T)])
            rho += rbar / 2.0 * (sd[j] / sd[i] * th + sd[i] / sd[j] * np.mean(
                [(Xc[t, j] ** 2 - S[j, j]) * (Xc[t, i] * Xc[t, j] - S[i, j]) for t in range(T)]))
    gamma = np.sum((F - S) ** 2)
    delta = max(0.0, min(1.0, (pi - rho) / gamma / T))
    return delta * F + (1 - delta) * S, delta


def test_lw_constant_correlation_matches_loop_implementation_and_properties():
    X = np.random.default_rng(5).standard_normal((120, 6)) @ np.random.default_rng(6).standard_normal((6, 6)) * 0.01
    S, d = ap.lw_constant_corr(X)
    S0, d0 = lw_cc_loops(X)
    assert d == pytest.approx(d0, rel=1e-9, abs=1e-12) and np.allclose(S, S0, rtol=1e-9, atol=1e-15)
    assert 0 < d < 1
    Sm = np.cov(X, rowvar=False, ddof=0)
    assert np.allclose(np.diag(S), np.diag(Sm))  # the target keeps the sample variances
    assert np.linalg.eigvalsh(S).min() > 0


def test_lw_constant_correlation_lowers_error_on_constant_correlation_population():
    n, k, rho = 60, 20, 0.4
    sd = np.linspace(0.8, 1.6, k)
    C = (rho * np.ones((k, k)) + (1 - rho) * np.eye(k)) * np.outer(sd, sd)
    L = np.linalg.cholesky(C)
    err_s, err_f, ds = [], [], []
    for seed in range(40):
        X = np.random.default_rng(seed).standard_normal((n, k)) @ L.T
        S, d = ap.lw_constant_corr(X)
        err_s.append(np.sum((np.cov(X, rowvar=False, ddof=0) - C) ** 2))
        err_f.append(np.sum((S - C) ** 2))
        ds.append(d)
    assert np.mean(err_f) < 0.6 * np.mean(err_s)  # measured ratio is much lower; population IS the target so shrinkage must help a lot
    assert np.mean(ds) > 0.5


def test_singular_sample_covariance_is_refused_but_shrinkage_works():
    R = corr_returns(60, 70, 0.3, 2)
    with pytest.raises(InvalidInputError, match="singular"):
        run("pf_risk", panel(R), cov_method="sample")
    out = run("pf_risk", panel(R), cov_method="lw_identity")
    assert out["tables"]


# ------------------------------------------------------------------------------------------------ frontier
def moments(seed=3, n=500, k=5):
    R = corr_returns(n, k, 0.35, seed, mu=0.0005) + np.linspace(-0.0002, 0.0006, k)
    return R, 252 * R.mean(0), 252 * np.cov(R, rowvar=False)


def test_unconstrained_frontier_closed_form():
    _, mu, S = moments()
    one = np.ones(len(mu))
    Si = np.linalg.inv(S)
    A, B, C = one @ Si @ one, one @ Si @ mu, mu @ Si @ mu
    D = A * C - B**2
    targets = np.linspace(mu.mean(), mu.max(), 6)
    W = ap.frontier_unconstrained(mu, S, targets)
    assert np.allclose(W.sum(1), 1) and np.allclose(W @ mu, targets)
    var = np.einsum("ij,jk,ik->i", W, S, W)
    assert np.allclose(var, (A * targets**2 - 2 * B * targets + C) / D, rtol=1e-10)  # Merton's frontier parabola
    for w in W:  # optimality: no other feasible portfolio has lower variance (random feasible perturbations)
        rng = np.random.default_rng(0)
        for _ in range(50):
            d = rng.standard_normal(len(mu))
            d -= np.linalg.lstsq(np.vstack([one, mu]).T, d, rcond=None)[0] @ np.vstack([one, mu])  # project onto {1'd=0, mu'd=0}
            assert (w + 1e-3 * d) @ S @ (w + 1e-3 * d) >= w @ S @ w - 1e-15


def test_tangency_minvar_maxdiv_closed_forms_and_long_only_optimality():
    _, mu, S = moments()
    rf = 0.01
    ex = mu - rf
    n = len(mu)
    one = np.ones(n)
    sig = np.sqrt(np.diag(S))
    # unconstrained min variance
    wmv = ap.opt.min_variance(S, False)
    assert np.allclose(wmv, np.linalg.solve(S, one) / (one @ np.linalg.solve(S, one)))
    # unconstrained tangency: Sharpe = sqrt(ex' S^-1 ex)
    wt = np.linalg.solve(S, ex)
    wt /= wt.sum()
    assert ap.port_stats(wt, mu, S, rf)["sharpe"] == pytest.approx(math.sqrt(ex @ np.linalg.solve(S, ex)), rel=1e-10)
    # unconstrained max diversification: DR^2 = sigma' S^-1 sigma = 1' corr^-1 1
    wd = ap.max_diversification(S, False)
    dr = ap.port_stats(wd, mu, S)["diversification_ratio"]
    corr = S / np.outer(sig, sig)
    assert dr**2 == pytest.approx(one @ np.linalg.solve(corr, one), rel=1e-10)
    # long-only: >= every random long-only portfolio and >= SLSQP from several starts; KKT via the active-set multipliers
    wl = ap.opt.max_sharpe(ex, S, True)
    assert wl is not None and wl.min() >= -1e-12 and wl.sum() == pytest.approx(1)
    rng = np.random.default_rng(0)
    best = ap.port_stats(wl, mu, S, rf)["sharpe"]
    for w in rng.dirichlet(np.ones(n), 3000):
        assert ap.port_stats(w, mu, S, rf)["sharpe"] <= best + 1e-9
    for obj, w_star in ((lambda w: -ap.port_stats(w, mu, S, rf)["sharpe"], wl),
                        (lambda w: -ap.port_stats(w, mu, S)["diversification_ratio"], ap.max_diversification(S, True))):
        for _ in range(4):
            x0 = rng.dirichlet(np.ones(n))
            r = optimize.minimize(obj, x0, bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP",
                                  options={"ftol": 1e-14, "maxiter": 500})
            assert obj(w_star) <= r.fun + 1e-8
    wlm = ap.opt.min_variance(S, True)
    r = optimize.minimize(lambda w: w @ S @ w, np.full(n, 1 / n), bounds=[(0, 1)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                          method="SLSQP", options={"ftol": 1e-15})
    assert np.allclose(wlm, r.x, atol=1e-5)


def test_frontier_analysis_output_is_consistent():
    R, mu, S = moments()
    out = run("pf_frontier", panel(R), cov_method="sample", rf=0.0, n_points=15)
    t = table(out, "Portfolios")
    names = [r[0] for r in t["rows"]]
    assert "tangency (max Sharpe) | long-only" in names and "max-diversification | unconstrained (shorts allowed)" in names
    for r in t["rows"]:
        assert sum(r[6:]) == pytest.approx(1.0)
    row = {r[0]: r for r in t["rows"]}
    assert row["min-variance | long-only"][3] >= row["min-variance | unconstrained (shorts allowed)"][3] - 1e-12  # constraint cannot lower variance
    assert row["tangency (max Sharpe) | unconstrained (shorts allowed)"][4] >= row["tangency (max Sharpe) | long-only"][4] - 1e-12
    rc = table(out, "Risk contribution")
    for j in range(1, len(rc["columns"])):
        assert sum(r[j] for r in rc["rows"]) == pytest.approx(1.0)
    lo = next(s for s in out["series"] if "long-only" in s["title"])
    assert all(np.diff(lo["x"]) > 0) and all(np.diff(lo["columns"]["expected return"]) >= -1e-12)  # efficient: return rises with risk
    assert "noisy" in " ".join(out["text"]).lower() or "imprecise" in " ".join(out["text"]).lower()


# ------------------------------------------------------------------------------------------------ risk decomposition, HRP
def test_risk_decomposition_euler_and_finite_differences():
    _, _, S = moments()
    w = np.array([0.3, 0.1, 0.25, 0.2, 0.15])
    rd = ap.risk_decomposition(w, S)
    assert rd["component"].sum() == pytest.approx(rd["vol"]) and rd["fraction"].sum() == pytest.approx(1)
    for i in range(5):
        e = np.zeros(5)
        e[i] = 1e-6
        fd = (math.sqrt((w + e) @ S @ (w + e)) - math.sqrt((w - e) @ S @ (w - e))) / 2e-6
        assert rd["marginal"][i] == pytest.approx(fd, rel=1e-6)
    R = moments()[0]
    out = run("pf_risk", panel(R), cov_method="sample", weights='{"A0": 3, "A1": 1, "A2": 2.5, "A3": 2, "A4": 1.5}')
    t = table(out, "Risk decomposition")
    assert sum(r[1] for r in t["rows"]) == pytest.approx(1.0)  # weights rescaled and reported
    assert any("rescaled" in s for s in out["text"])
    assert np.allclose([r[5] for r in t["rows"]], rd["fraction"])
    dr = kv(table(out, "Portfolio"))["diversification ratio"]
    assert dr == pytest.approx(ap.port_stats(w, np.zeros(5), S * 252)["diversification_ratio"], rel=1e-9)
    with pytest.raises(InvalidInputError, match="unknown column"):
        run("pf_risk", panel(R), weights='{"Z": 1}')


def test_hrp_order_groups_correlated_blocks_and_weights_valid():
    rng = np.random.default_rng(0)
    n = 800
    f1, f2 = rng.standard_normal((n, 1)), rng.standard_normal((n, 1))
    cols = [0.9 * f1 + 0.3 * rng.standard_normal((n, 1)) for _ in range(3)] + [0.9 * f2 + 0.3 * rng.standard_normal((n, 1)) for _ in range(3)]
    R = 0.01 * np.hstack(cols)[:, [0, 3, 1, 4, 2, 5]]  # interleave the two blocks
    out = run("pf_hrp", panel(R), cov_method="sample", linkage="average")
    order = [int(r[1][1:]) for r in table(out, "Dendrogram leaf order")["rows"]]
    assert sorted(order) == list(range(6))
    block = [0 if i in (0, 2, 4) else 1 for i in order]
    assert sum(block[k] != block[k + 1] for k in range(5)) == 1  # each block is contiguous in the leaf order
    w = [r[1] for r in table(out, "HRP weights")["rows"]]
    assert sum(w) == pytest.approx(1.0) and min(w) > 0
    link = table(out, "Linkage")["rows"]
    assert len(link) == 5 and link[-1][4] == 6 and all(link[k][3] <= link[k + 1][3] + 1e-12 for k in range(4))


# ------------------------------------------------------------------------------------------------ Black-Litterman
def test_black_litterman_matches_closed_form_and_limits():
    R, _, _ = moments(seed=8)
    ppy, delta, tau = 252, 2.5, 0.05
    S = np.cov(R, rowvar=False) * ppy
    wm = np.full(5, 0.2)
    views = '[{"weights": {"A0": 1, "A1": -1}, "value": 0.03, "sd": 0.02}, {"weights": {"A3": 1}, "value": 0.12}]'
    out = run("pf_black_litterman", panel(R), cov_method="sample", delta=delta, tau=tau, views=views, omega_scale=1.0)
    t = table(out, "Prior vs posterior")
    pi = delta * S @ wm
    Pm = np.zeros((2, 5))
    Pm[0, 0], Pm[0, 1], Pm[1, 3] = 1, -1, 1
    Q = np.array([0.03, 0.12])
    Om = np.diag([0.02**2, 1.0 * (Pm @ (tau * S) @ Pm.T)[1, 1]])
    # closed form, written independently (standard / "Theil mixed estimation" form with explicit inverses)
    tS = tau * S
    post = np.linalg.solve(np.linalg.inv(tS) + Pm.T @ np.linalg.inv(Om) @ Pm, np.linalg.inv(tS) @ pi + Pm.T @ np.linalg.inv(Om) @ Q)
    assert np.allclose([r[3] for r in t["rows"]], post, rtol=1e-9, atol=1e-12)
    assert np.allclose([r[2] for r in t["rows"]], pi)
    # one absolute view by hand: mu_i = pi_i + (tau S_i1)/(tau S_11 + omega) (q - pi_1)
    out1 = run("pf_black_litterman", panel(R), cov_method="sample", delta=delta, tau=tau,
               views='[{"weights": {"A0": 1}, "value": 0.10, "sd": 0.05}]')
    post1 = [r[3] for r in table(out1, "Prior vs posterior")["rows"]]
    for i in range(5):
        assert post1[i] == pytest.approx(pi[i] + tau * S[i, 0] / (tau * S[0, 0] + 0.05**2) * (0.10 - pi[0]), rel=1e-9)
    # limits: certain view -> P mu = q ; useless view (huge sd) -> prior
    tight = run("pf_black_litterman", panel(R), cov_method="sample", delta=delta, tau=tau, views='[{"weights": {"A2": 1}, "value": 0.2, "sd": 1e-9}]')
    assert table(tight, "Prior vs posterior")["rows"][2][3] == pytest.approx(0.2, abs=1e-6)
    loose = run("pf_black_litterman", panel(R), cov_method="sample", delta=delta, tau=tau, views='[{"weights": {"A2": 1}, "value": 0.2, "sd": 1e6}]')
    assert np.allclose([r[3] for r in table(loose, "Prior vs posterior")["rows"]], pi, atol=1e-6)
    # prior weights reproduce the typed (here equal) market weights
    assert np.allclose([r[1] for r in table(tight, "Unconstrained")["rows"]], wm, atol=1e-9)
    assert any("equal weights" in s for s in out["text"])  # the stand-in prior is disclosed
    with pytest.raises(InvalidInputError, match="unknown column"):
        run("pf_black_litterman", panel(R), views='[{"weights": {"Q": 1}, "value": 0.1}]')


# ------------------------------------------------------------------------------------------------ factor regression
def hac_loop(y, Z, L):
    T, k = Z.shape
    b = np.linalg.solve(Z.T @ Z, Z.T @ y)
    e = y - Z @ b
    S = np.zeros((k, k))
    for t in range(T):
        S += e[t] ** 2 * np.outer(Z[t], Z[t])
    for lag in range(1, L + 1):
        G = np.zeros((k, k))
        for t in range(lag, T):
            G += e[t] * e[t - lag] * np.outer(Z[t], Z[t - lag])
        S += (1 - lag / (L + 1)) * (G + G.T)
    Zi = np.linalg.inv(Z.T @ Z)
    return b, np.sqrt(np.diag(Zi @ S @ Zi))


def factor_data(n=1500, seed=4):
    r = np.random.default_rng(seed)
    F = 0.01 * r.standard_normal((n, 2))
    for t in range(1, n):
        F[t] += 0.8 * F[t - 1]  # autocorrelated factors: with autocorrelated residuals this is when naive OLS s.e. fail
    e = np.zeros(n)
    z = r.standard_normal(n)
    for t in range(1, n):
        e[t] = 0.7 * e[t - 1] + z[t]  # autocorrelated residuals so HAC matters
    y1 = 0.0002 + F @ np.array([0.8, -0.3]) + 0.005 * e
    y2 = F @ np.array([0.2, 0.9]) + 0.006 * r.standard_normal(n)
    return np.column_stack([y1, y2, F]), ["Y1", "Y2", "F1", "F2"]


def test_factor_regression_matches_loop_hac_statsmodels_and_attribution_identity():
    M, names = factor_data()
    out = run("pf_factor", panel(M, names), factor_columns='["F1", "F2"]', hac_lags=6, rolling_window=0)
    row = table(out, "Factor regression")["rows"][0]
    Z = np.column_stack([np.ones(len(M)), M[:, 2:]])
    b, se = hac_loop(M[:, 0], Z, 6)
    assert row[1] == pytest.approx(b[0] * 252, rel=1e-9) and row[2] == pytest.approx(b[0] / se[0], rel=1e-8)
    assert row[3] == pytest.approx(b[1], rel=1e-9) and row[4] == pytest.approx(b[1] / se[1], rel=1e-8)
    assert row[5] == pytest.approx(b[2], rel=1e-9) and row[6] == pytest.approx(b[2] / se[2], rel=1e-8)
    sm = pytest.importorskip("statsmodels.api")
    fit = sm.OLS(M[:, 0], Z).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    assert np.allclose(fit.params, b) and np.allclose(fit.bse, se, rtol=1e-8)
    assert row[7] == pytest.approx(fit.rsquared, rel=1e-10) and row[8] == pytest.approx(fit.rsquared_adj, rel=1e-10)
    # truth recovery: true beta within 3 HAC s.e. (and the naive OLS s.e. is too small for this autocorrelated noise)
    assert abs(row[3] - 0.8) < 3 * se[1] and abs(row[5] + 0.3) < 3 * se[2]
    ols_se = np.sqrt(np.diag(np.linalg.inv(Z.T @ Z)) * np.var(M[:, 0] - Z @ b, ddof=3))
    assert se[1] > 1.2 * ols_se[1]
    att = table(out, "Return attribution")["rows"]
    for r in att:
        assert r[1] == pytest.approx(r[2] + r[3] + r[4], rel=1e-9, abs=1e-12)  # mean return = alpha + sum beta_k mean(F_k) exactly
    with pytest.raises(InvalidInputError, match="factor_columns"):
        run("pf_factor", panel(M, names), factor_columns="")


def test_rolling_exposure_tracks_a_known_beta_shift():
    r = np.random.default_rng(9)
    n = 1200
    f = 0.01 * r.standard_normal(n)
    beta = np.where(np.arange(n) < 600, 0.5, 1.5)
    y = beta * f + 0.002 * r.standard_normal(n)
    out = run("pf_factor", panel(np.column_stack([y, f]), ["Y", "F"]), factor_columns='["F"]', rolling_window=150)
    ser = out["series"][0]["columns"]["beta F"]
    assert ser[:149] == [None] * 149
    assert abs(np.mean(ser[200:560]) - 0.5) < 0.08 and abs(np.mean(ser[760:]) - 1.5) < 0.08


# ------------------------------------------------------------------------------------------------ stress
def test_historical_stress_finds_planted_crash_and_contributions_add_up():
    R = corr_returns(600, 3, 0.3, 12, vol=0.005, mu=0.0)
    R[301:306, 0] = -0.04
    R[301:306, 1] = -0.02
    R[301:306, 2] = 0.003
    w = np.array([0.5, 0.3, 0.2])
    out = run("st_historical", panel(R), window=5, n_worst=3, weights='{"A0": 0.5, "A1": 0.3, "A2": 0.2}')
    rows = table(out, "Worst")["rows"]
    assert rows[0][1] == DATES(600)[301].strftime("%Y-%m-%d") and rows[0][2] == DATES(600)[305].strftime("%Y-%m-%d")
    want = sum(w * (np.prod(1 + R[301:306], axis=0) - 1))
    assert rows[0][3] == pytest.approx(want, rel=1e-9)
    for r in rows:
        assert sum(r[4:]) == pytest.approx(r[3], rel=1e-9, abs=1e-12)
    starts = [DATES(600).get_loc(pd.Timestamp(r[1])) for r in rows]
    assert all(abs(a - b) >= 5 for i, a in enumerate(starts) for b in starts[i + 1:])  # non-overlapping
    # brute force over all windows agrees on the minimum
    allw = [sum(w * (np.prod(1 + R[s:s + 5], axis=0) - 1)) for s in range(600 - 4)]
    assert rows[0][3] == pytest.approx(min(allw), rel=1e-9)
    assert rows[0][3] <= rows[1][3] <= rows[2][3]


def test_scenario_propagation_equals_ols_slopes_and_is_exact_for_shocked_assets():
    R = corr_returns(900, 4, 0.5, 13, mu=0.0003)
    out = run("st_scenario", panel(R), cov_method="sample", shocks='{"A0": -0.06, "A1": -0.03}', weights='{"A0": 0.4, "A1": 0.1, "A2": 0.3, "A3": 0.2}')
    t = table(out, "Scenario 'scenario': asset")
    got = np.array([r[2] for r in t["rows"]])
    X = np.column_stack([np.ones(len(R)), R[:, :2]])
    for j in (2, 3):
        beta = np.linalg.lstsq(X, R[:, j], rcond=None)[0]
        assert got[j] == pytest.approx(beta @ [1, -0.06, -0.03], rel=1e-9)  # E[r_j | shocks] from regression with intercept
    assert got[0] == -0.06 and got[1] == -0.03
    assert [r[1] for r in t["rows"]] == ["typed shock", "typed shock", "implied by estimated betas", "implied by estimated betas"]
    w = np.array([0.4, 0.1, 0.3, 0.2])
    summ = table(out, "Scenario results")["rows"][0]
    assert summ[2] == pytest.approx(w @ got) and summ[3] > 0 and summ[4] < summ[2] < summ[5]
    # the residual s.d. equals the OLS residual covariance
    res_cov = np.cov(np.column_stack([R[:, 2] - X @ np.linalg.lstsq(X, R[:, 2], rcond=None)[0], R[:, 3] - X @ np.linalg.lstsq(X, R[:, 3], rcond=None)[0]]).T)
    assert summ[3] == pytest.approx(math.sqrt(np.array([0.3, 0.2]) @ res_cov @ np.array([0.3, 0.2])), rel=0.01)
    assert any("UNDERSTATES" in s for s in out["text"])
    with pytest.raises(InvalidInputError, match="leave at least one"):
        run("st_scenario", panel(R), shocks='{"A0": -0.1, "A1": -0.1, "A2": -0.1, "A3": -0.1}')


def test_reverse_stress_closed_form_against_constrained_minimiser():
    R = corr_returns(700, 4, 0.4, 14, mu=0.0004)
    mu, S = R.mean(0), np.cov(R, rowvar=False)
    w = np.array([0.4, 0.3, 0.2, 0.1])
    L = 0.05
    r = ap.reverse_stress(mu, S, w, L)
    assert w @ r["x"] == pytest.approx(-L, abs=1e-12)
    Si = np.linalg.inv(S)
    dist = math.sqrt((r["x"] - mu) @ Si @ (r["x"] - mu))
    assert dist == pytest.approx(r["distance"], rel=1e-10)
    sol = optimize.minimize(lambda x: (x - mu) @ Si @ (x - mu), np.full(4, -L), constraints={"type": "eq", "fun": lambda x: w @ x + L},
                            method="SLSQP", options={"ftol": 1e-16, "maxiter": 500})
    assert np.allclose(sol.x, r["x"], atol=1e-5)
    out = run("st_reverse", panel(R), cov_method="sample", weights='{"A0": 0.4, "A1": 0.3, "A2": 0.2, "A3": 0.1}', target_loss=L, horizon=1)
    kvs = kv(table(out, "Target"))
    assert kvs["Mahalanobis distance (sigma units of the joint move)"] == pytest.approx(r["distance"], rel=1e-9)
    assert kvs["Gaussian probability of a loss at least this large"] == pytest.approx(stats.norm.cdf(-(L + w @ mu) / math.sqrt(w @ S @ w)), rel=1e-9)
    emp = next(v for k, v in kvs.items() if k.startswith("empirical frequency"))
    assert emp == pytest.approx(np.mean(R @ w <= -L))
    # Gaussian data: model probability and empirical frequency agree within binomial error for a moderate loss
    Rg = np.random.default_rng(1).multivariate_normal(np.zeros(4), np.cov(R, rowvar=False), 60000)
    o2 = run("st_reverse", panel(Rg), cov_method="sample", weights='{"A0": 0.4, "A1": 0.3, "A2": 0.2, "A3": 0.1}', target_loss=0.02)
    k2 = kv(table(o2, "Target"))
    pm = k2["Gaussian probability of a loss at least this large"]
    pe = next(v for k, v in k2.items() if k.startswith("empirical frequency"))
    assert abs(pm - pe) < 4 * math.sqrt(pm * (1 - pm) / 60000 * 8)  # x8: generous allowance (no serial dependence, so it is conservative)


# ------------------------------------------------------------------------------------------------ tail dependence
def to_returns(u, vol=0.01):
    return stats.norm.ppf(u) * vol


def test_gumbel_sampler_and_density_have_known_truth():
    for theta in (1.5, 3.0):
        u = ap.sim_gumbel(40000, theta, np.random.default_rng(1))
        assert stats.kendalltau(u[:, 0], u[:, 1])[0] == pytest.approx(1 - 1 / theta, abs=0.01)  # tau = 1 - 1/theta
        assert ap.fit_gumbel(u).params["theta"] == pytest.approx(theta, rel=0.04)
        # finite-q upper tail: P(U>1-q, V>1-q)/q = (2q - 1 + (1-q)^(2^(1/theta)))/q
        q = 0.05
        ex = (2 * q - 1 + (1 - q) ** (2 ** (1 / theta))) / q
        big = ap.sim_gumbel(300000, theta, np.random.default_rng(2))
        assert ap.tail_curve_row(big, q)["upper"] == pytest.approx(ex, abs=0.01)
    g = np.linspace(0.0005, 0.9995, 1000)  # density integrates to ~1 over the unit square (midpoint rule)
    U = np.array(np.meshgrid(g, g)).reshape(2, -1).T
    assert ap.gumbel_logc(U, 2.0).dtype == float
    assert np.exp(ap.gumbel_logc(U, 2.0)).sum() / len(U) == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("family,params,expect", [("t", {"rho": 0.5, "nu": 3.0}, "t"), ("clayton", {"theta": 2.0}, "clayton"),
                                                 ("gumbel", {"theta": 2.0}, "gumbel")])
def test_copula_selection_recovers_known_family(family, params, expect):
    rng = np.random.default_rng(21)
    if family == "gumbel":
        u = ap.sim_gumbel(2500, params["theta"], rng)
    else:
        u = ap.cop.simulate(family, 2500, rng, **params)
    R = np.column_stack([to_returns(u[:, 0]), to_returns(u[:, 1]), 0.01 * np.random.default_rng(2).standard_normal(2500)])
    out = run("st_tail_dependence", panel(R), col_a="A0", col_b="A1", q=0.05)
    f = {r[0]: r for r in table(out, "Copula fits")["rows"]}
    assert min(f, key=lambda k: f[k][3]) == expect
    assert f[expect][11] > 0.9  # fit score: reproduces the empirical copula
    assert f["gaussian"][11] <= f[expect][11] + 0.05
    if family == "clayton":
        assert f["clayton"][6] == pytest.approx(2 ** (-0.5), abs=0.1) and f["clayton"][7] == 0.0
    assert out["series"][0]["columns"]["empirical lower"][0] is not None
    assert "few joint events" in ANALYSES["st_tail_dependence"].description or "very few" in ANALYSES["st_tail_dependence"].description
    assert any("joint events" in s for s in out["text"])


def test_empirical_tail_dependence_matches_exact_clayton_curve():
    theta = 2.0
    u = ap.cop.simulate("clayton", 400000, np.random.default_rng(5), theta=theta)
    for q in (0.01, 0.05):
        ex = (2 * q ** -theta - 1) ** (-1 / theta) / q  # C(q,q)/q
        row = ap.tail_curve_row(u, q)
        assert row["lower"] == pytest.approx(ex, abs=0.01)
        assert row["lower_lo"] <= ex <= row["lower_hi"]
        assert row["upper"] < 0.2  # Clayton has no upper-tail dependence
    ind = np.random.default_rng(6).random((200000, 2))  # independence: both curves ~ q
    r = ap.tail_curve_row(ind, 0.05)
    assert r["lower"] == pytest.approx(0.05, abs=0.01) and r["upper"] == pytest.approx(0.05, abs=0.01)


# ------------------------------------------------------------------------------------------------ ES contribution
def test_es_contribution_sums_to_es_euler_and_matches_direct_computation():
    R = corr_returns(1500, 4, 0.5, 30, mu=0.0002)
    R[R[:, 0] < -0.02, 1] -= 0.01  # tail co-movement so contributions differ from variance shares
    w = np.array([0.4, 0.3, 0.2, 0.1])
    out = run("st_es_contribution", panel(R), cov_method="sample", weights='{"A0": 0.4, "A1": 0.3, "A2": 0.2, "A3": 0.1}', p=0.05)
    k = math.ceil(0.05 * 1500)
    rp = R @ w
    tail = np.argsort(rp)[:k]
    es = -rp[tail].mean()
    t = table(out, "Expected shortfall contribution")["rows"]
    assert sum(r[2] for r in t) == pytest.approx(es, rel=1e-10)
    assert np.allclose([r[2] for r in t], -(w * R[tail]).mean(0))
    assert sum(r[4] for r in t) == pytest.approx(kv(table(out, "Portfolio"))["Gaussian ES"], rel=1e-10)
    # Euler: Gaussian ES is positively homogeneous of degree 1, so sum_i w_i dES/dw_i = ES and components equal w_i dES/dw_i
    mu, S = R.mean(0), np.cov(R, rowvar=False)
    g = ap.es_gauss(w, mu, S, 0.05)
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1e-6
        d = (ap.es_gauss(w + e, mu, S, 0.05)["es"] - ap.es_gauss(w - e, mu, S, 0.05)["es"]) / 2e-6
        assert g["component"][i] == pytest.approx(w[i] * d, rel=1e-6)
    # closed form: Gaussian ES of a standard normal = phi(z_a)/a
    one = ap.es_gauss(np.array([1.0]), np.array([0.0]), np.array([[1.0]]), 0.025)
    assert one["es"] == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.025)) / 0.025, rel=1e-12)
    Rg = np.random.default_rng(3).standard_normal((200000, 1))
    assert np.sort(Rg[:, 0])[:5000].mean() * -1 == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.025)) / 0.025, rel=0.01)
