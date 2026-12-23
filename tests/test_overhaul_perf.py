"""Equivalence of the optimised kernels with the straightforward implementations they replaced (copied below)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import signal
from scipy.optimize import least_squares

from axiom.app import analyses_pairs as ap
from axiom.app import analyses_portfolio as apf
from axiom.app import analyses_structure as ast
from axiom.app import analyses_vol as av
from axiom.app.server import create_app
from axiom.econometrics import regime_switching as rs
from axiom.econometrics import vol_multivariate as vm
from axiom.risk import var_es


def rng(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------------------ regime switching
def _old_filter(E, p, P):
    n, K = E.shape
    pred, filt, ssum = np.zeros((n, K)), np.zeros((n, K)), np.ones(n)
    for t in range(n):
        pred[t] = p
        f = p * E[t]
        s = f.sum()
        ssum[t] = s
        f /= s
        filt[t] = f
        p = f @ P
    return pred, filt, ssum


@pytest.mark.parametrize("K", [2, 3, 4])
def test_filter_and_smoother_match_numpy_loops(K):
    g = rng(K)
    P = g.random((K, K)) + 3 * np.eye(K)
    P /= P.sum(1, keepdims=True)
    mu, s2 = g.standard_normal(K), g.uniform(0.5, 2.0, K)
    y = g.standard_normal(3000)
    y[100:105] = np.nan
    got = rs.hamilton_filter(y, mu, s2, P)
    ld = rs._log_dens(np.nan_to_num(y), mu, s2)
    mx = ld.max(1)
    E = np.exp(ld - mx[:, None])
    E[np.isnan(y)] = 1.0
    pred, filt, ssum = _old_filter(E, rs.ergodic_distribution(P), P)
    # tolerance: the scalar path may differ by an ulp per step where BLAS or math.fma differ from this machine's
    np.testing.assert_allclose(got["pred"], pred, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(got["filt"], filt, rtol=1e-12, atol=1e-15)
    llt = np.where(~np.isnan(y), mx + np.log(ssum), 0.0)
    assert got["loglik"] == pytest.approx(llt.sum(), rel=1e-13)

    sm = np.zeros_like(filt)
    sm[-1] = filt[-1]
    inv = 1.0 / np.maximum(pred, 1e-300)
    for t in range(len(y) - 2, -1, -1):
        sm[t] = filt[t] * (P @ (sm[t + 1] * inv[t + 1]))
    np.testing.assert_allclose(rs.kim_smoother(filt, pred, P), sm, rtol=1e-12, atol=1e-15)


# ------------------------------------------------------------------------------------------------ DCC
def _old_dcc(z, Qbar, a, b, consistent):
    T, N = z.shape
    c = 1.0 - a - b
    Qt = vm._cdcc_qbar(z, a, b)[0] if consistent else Qbar
    Q = Qt.copy()
    R_t, ll = np.empty((T, N, N)), 0.0
    for t in range(T):
        d = np.sqrt(np.maximum(np.diag(Q), 1e-12))
        R = Q / np.outer(d, d)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
        R_t[t] = R
        logdet = np.linalg.slogdet(R)[1]
        ll -= 0.5 * (logdet + float(z[t] @ np.linalg.solve(R, z[t])))
        ze = d * z[t] if consistent else z[t]
        Q = c * Qt + a * np.outer(ze, ze) + b * Q
    return R_t, ll


@pytest.mark.parametrize("consistent", [False, True])
@pytest.mark.parametrize("ab", [(0.02, 0.95), (0.2, 0.5), (0.0, 0.99)])
def test_dcc_filter_matches_loop(consistent, ab):
    g = rng(5)
    z = g.standard_normal((600, 4)) + 0.6 * g.standard_normal((600, 1))
    Qbar = np.corrcoef(z, rowvar=False)
    R, ll, _ = vm._dcc_filter(z, Qbar, *ab, consistent=consistent)
    R0, ll0 = _old_dcc(z, Qbar, *ab, consistent)
    np.testing.assert_allclose(R, R0, rtol=1e-12, atol=1e-14)
    assert ll == pytest.approx(ll0, rel=1e-12)


def test_dcc_filter_rejects_singular():
    z = rng(1).standard_normal((120, 2))
    assert vm._dcc_filter(z, np.ones((2, 2)), 0.0, 0.5)[1] == -1e18


# ------------------------------------------------------------------------------------------------ GARCH QML
def test_garch_nll_matches_reference():
    r = rng(2).standard_normal(1000) * 1.3
    g = var_es.Garch11()
    for th in ([0.01, 0.05, 0.08, 0.9], [0.0, 1.0, 0.0, 0.0], [-0.2, 0.01, 0.3, 0.69]):
        mu, w, a, b = th
        e = r - mu
        u = np.r_[r.var(), w + a * e**2]
        s2 = signal.lfilter([1.0], [1.0, -b], u)[:-1]
        ref = 0.5 * float(np.sum(np.log(s2) + e**2 / s2))
        assert g._nll(np.array(th), r) == pytest.approx(ref, rel=1e-14)
        assert g._nll(np.array(th), r, r.var()) == g._nll(np.array(th), r)


# ------------------------------------------------------------------------------------------------ DFA, ties
def test_dfa_matches_projector_form():
    x = rng(3).standard_t(4, 4000)
    sizes = np.array([10, 37, 150, 1000])
    s, f = ast.dfa_curve(x, sizes)
    y = np.cumsum(x - x.mean())
    for size, got in zip(s, f):
        t = np.arange(size, dtype=float)
        X = np.vander((t - t.mean()) / size, 2)
        m = len(y) // size
        res = y[: m * size].reshape(m, size) @ (np.eye(size) - X @ np.linalg.pinv(X))
        assert got == pytest.approx(math.sqrt(np.mean(res**2)), rel=1e-9)


def test_permutation_tie_fraction_exact():
    x = rng(4).integers(0, 9, 7000).astype(float)
    for order, delay in ((3, 1), (5, 2)):
        n = len(x) - (order - 1) * delay
        win = np.stack([x[i * delay : i * delay + n] for i in range(order)], axis=1)
        ref = float(np.mean([len(np.unique(w)) < order for w in win[:5000]]))
        assert ast.permutation_entropy(x, order, delay)[1] == ref


# ------------------------------------------------------------------------------------------------ ADF lag selection
def _old_lag(u):
    n = len(u)
    pmax = min(int(12 * (n / 100) ** 0.25), n // 4)
    du = np.diff(u)
    bics = []
    for p in range(pmax + 1):
        y = du[pmax:]
        X = np.column_stack([u[pmax : n - 1]] + [du[pmax - i : n - 1 - i] for i in range(1, p + 1)])
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        bics.append(len(y) * math.log(float(e @ e) / len(y)) + (p + 1) * math.log(len(y)))
    return int(np.argmin(bics))


@pytest.mark.parametrize("seed", range(12))
def test_adf_lag_and_stat_match_per_lag_lstsq(seed):
    g = rng(seed)
    e = g.standard_normal(100 + 150 * seed)
    u = signal.lfilter([1.0, 0.6, -0.3][: 1 + seed % 3], [1.0, -(0.5 + 0.04 * seed)], e)
    lag = _old_lag(u)
    assert ap.adf_resid(u) == (float(ap._adf_batch(u[None], lag)[0]), lag)


def test_nested_rss_rank_deficient_fallback():
    g = rng(0)
    a = g.standard_normal(50)
    X = np.column_stack([a, 2 * a, g.standard_normal(50)])
    y = g.standard_normal(50)
    ref = [float(np.sum((y - X[:, :j] @ np.linalg.lstsq(X[:, :j], y, rcond=None)[0]) ** 2)) for j in (1, 2, 3)]
    np.testing.assert_allclose(ap._nested_rss(X, y), ref, rtol=1e-12)


# ------------------------------------------------------------------------------------------------ bootstraps
@pytest.mark.parametrize("method", ["iid", "circular_block", "stationary"])
@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_chunked_bootstrap_indices_are_the_same_stream(method, chunk):
    a, b = rng(9), rng(9)
    whole = apf.boot_indices(501, 40, method, 8.0, a)
    parts = np.concatenate(list(apf.iter_boot_indices(501, 40, method, 8.0, b, chunk=chunk)))
    np.testing.assert_array_equal(parts, whole)
    np.testing.assert_array_equal(a.integers(0, 10**6, 20), b.integers(0, 10**6, 20))  # same state afterwards


def test_ou_bootstrap_chunked_equals_dense():
    x = signal.lfilter([1.0], [1.0, -0.9], rng(6).standard_normal(20_000))
    n, B = len(x), 250  # chunk = 100: three pieces
    got = ap.ou_bootstrap(x, B, rng(11))["b_boot"]
    fit = ap.ou_fit(x)
    a, b = fit["a"], fit["b"]
    e = x[1:] - np.column_stack([np.ones(n - 1), x[:-1]]) @ np.array([a, b])
    draws = rng(11).choice(e - e.mean(), size=(B, n - 1))
    path = np.empty((B, n))
    path[:, 0] = x[0]
    for t in range(n - 1):
        path[:, t + 1] = a + b * path[:, t] + draws[:, t]
    xl, xn = path[:, :-1], path[:, 1:]
    xlc, xnc = xl - xl.mean(1, keepdims=True), xn - xn.mean(1, keepdims=True)
    np.testing.assert_array_equal(got, (xlc * xnc).sum(1) / (xlc * xlc).sum(1))


@pytest.mark.parametrize("window", [7, 3000])
def test_causal_zscore_chunked_equals_dense(window):
    x = rng(8).standard_normal(9000).cumsum()
    w = np.lib.stride_tricks.sliding_window_view(x, window)
    ref = np.r_[np.full(window - 1, np.nan), (x[window - 1 :] - w.mean(1)) / w.std(1, ddof=1)]
    np.testing.assert_array_equal(ap.causal_zscore(x, window), ref)


# ------------------------------------------------------------------------------------------------ SVI
@pytest.mark.parametrize("seed", range(4))
def test_svi_fit_matches_scipy_two_point_jacobian(seed, monkeypatch):
    g = rng(seed)
    k = np.sort(g.uniform(-0.4, 0.3, 15))
    w = av.svi_w(k, 0.01, 0.1, -0.4, 0.02, 0.15) * (1 + 0.01 * g.standard_normal(15))
    got = av.svi_fit(k, w)

    def two_point(fun, x0, jac, **kw):
        return least_squares(fun, x0, **kw)

    monkeypatch.setattr(av, "least_squares", two_point)
    ref = av.svi_fit(k, w)
    for key in ("a", "b", "rho", "m", "s", "rmse_w"):
        assert got[key] == pytest.approx(ref[key], rel=1e-9, abs=1e-12), key


# ------------------------------------------------------------------------------------------------ compression
def test_gzip_only_for_remote_hosts_and_security_still_applies():
    app = create_app(allowed_hosts=["axiom.example"])
    client = TestClient(app)
    csv = pd.DataFrame({"close": rng(0).random(20_000) + 1}).to_csv(index=False).encode()
    up = client.post("/api/uploads", files={"file": ("x.csv", csv)})
    assert up.status_code == 200, up.text
    url = f"/api/datasets/{up.json()['dataset_id']}?limit=20000"
    local = client.get(url, headers={"host": "127.0.0.1:8000", "accept-encoding": "gzip"})
    remote = client.get(url, headers={"host": "axiom.example", "accept-encoding": "gzip"})
    assert "content-encoding" not in local.headers
    assert remote.headers["content-encoding"] == "gzip"
    assert "content-security-policy" in remote.headers
    assert remote.json() == local.json()
    assert client.get(url, headers={"host": "evil.example", "accept-encoding": "gzip"}).status_code == 400
    big = client.post("/api/analyses/describe/run", content=b"x" * (3 * 1024 * 1024), headers={"host": "axiom.example"})
    assert big.status_code == 413


# ------------------------------------------------------------------------------------------------ raised row caps
def test_row_caps():
    from axiom.app import limits

    for aid, ok, bad, params, panel in (
        ("regimes", 10_000, 10_001, {}, False),
        ("regimes", 3_333, 3_334, {"n_regimes": 3}, False),
        ("dcc_garch", 10_000, 10_001, {}, True),
        ("hurst", 100_000, 100_001, {}, False),
    ):
        limits.check_size(aid, ok, 5, params, panel)
        with pytest.raises(limits.TooLargeError):
            limits.check_size(aid, bad, 5, params, panel)


@pytest.mark.parametrize("K", [2, 3])
def test_filter_without_fma_stays_within_tolerance(K, monkeypatch):
    """Python < 3.13 has no math.fma: the unfused fallback must agree to rounding."""
    g = rng(K)
    P = g.random((K, K)) + 3 * np.eye(K)
    P /= P.sum(1, keepdims=True)
    mu, s2, y = g.standard_normal(K), g.uniform(0.5, 2.0, K), g.standard_normal(5000)
    a = rs.hamilton_filter(y, mu, s2, P)
    sa = rs.kim_smoother(a["filt"], a["pred"], P)
    monkeypatch.setattr(rs, "_fma", lambda p, q, r: p * q + r)
    b = rs.hamilton_filter(y, mu, s2, P)
    assert b["loglik"] == pytest.approx(a["loglik"], rel=1e-13)
    np.testing.assert_allclose(rs.kim_smoother(b["filt"], b["pred"], P), sa, rtol=1e-12, atol=1e-15)
