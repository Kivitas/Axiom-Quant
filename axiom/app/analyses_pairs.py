"""Pairs / statistical-arbitrage and two-series analyses (pack ``pairs``).

Computed ONLY from the user's own dataset(s) (docs/APP_DATA_POLICY.md); no data lives here.  Validated in
``tests/test_app_pairs.py`` against planted truths (a planted VAR, cointegrated pairs, Ornstein-Uhlenbeck paths with known
half-life, constant and time-varying betas) and, where installed, against statsmodels.

* ``rolling_beta``  rolling beta and correlation of each column against a benchmark column, plus full-sample beta with HAC s.e.
* ``lead_lag``      cross-correlation of two series with significance bands (raw and pre-whitened).
* ``granger``       Granger-causality F tests (and a robust Wald) with BIC lag selection, both directions.
* ``cointegration`` Engle-Granger (both orderings; Monte-Carlo critical values for the residual-based ADF) and Johansen trace /
  max-eigenvalue tests with Monte-Carlo critical values.
* ``kalman_hedge``  dynamic hedge ratio by a random-walk-coefficient Kalman filter (variances by maximum likelihood).
* ``ou_fit``        Ornstein-Uhlenbeck fit of a (spread) series: half-life with a residual-bootstrap CI and a z-score signal.
* ``pairs_spread``  hedge-ratio spread of two columns with OU fit, z-score and the Engle-Granger test.

The numerical engines (``eg_test``, ``johansen``, ``kalman_hedge_filter``, ``ou_fit``, ``hedge_signals``) are re-used by the
``pairs_tester`` simulator in ``simlab_pairs.py``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import optimize, stats
from scipy.linalg import eigh

from axiom.app.kernel import (
    SEED,
    Analysis,
    P,
    Resolved,
    indexed_block,
    iso_dates,
    kv_block,
    need_rows,
    prep_panel,
    series_block,
    table_block,
)
from axiom.app.state import InsufficientDataError, InvalidInputError

PANEL_KIND = P("input_kind", "str", "price", choices=["price", "return"],
               description="price: simple returns are computed; return: columns already hold returns")


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _pick_two(names: list[str], a: str, b: str, what: tuple[str, str]) -> tuple[int, int]:
    def find(s: str) -> int:
        if s in names:
            return names.index(s)
        hits = [i for i, n in enumerate(names) if n.split(":")[-1] == s]
        if len(hits) == 1:
            return hits[0]
        raise InvalidInputError(f"{what[0] if s == a else what[1]} {s!r} is not one of the selected columns: {names}")

    if a == "" and b == "":
        if len(names) != 2:
            raise InvalidInputError(f"select exactly two columns or name them with the {what[0]} / {what[1]} parameters; got {names}")
        return 0, 1
    if a == "" or b == "":
        raise InvalidInputError(f"give both {what[0]} and {what[1]}, or neither (then exactly two columns must be selected)")
    i, j = find(a), find(b)
    if i == j:
        raise InvalidInputError(f"{what[0]} and {what[1]} must be different columns")
    return i, j


def levels_panel(res: Resolved, log: bool) -> tuple[np.ndarray, list[str] | None, list[str], int, int]:
    """Listwise-complete levels (log or raw) of the selected columns.  Returns (matrix, ISO dates, notes, n_dropped, n_raw)."""
    f = res.frame
    ok = f.notna().all(axis=1).to_numpy() & np.isfinite(f.to_numpy()).all(axis=1)
    notes = list(res.notes)
    nd = int((~ok).sum())
    if nd:
        notes.append(f"{nd} of {len(f)} rows have a missing value in a selected column: dropped for this computation "
                     "(stored data unchanged; the rows on either side of a gap become adjacent)")
    x = f.to_numpy(float)[ok]
    if log:
        if np.any(x <= 0):
            raise InvalidInputError("log prices need strictly positive values; set log=false for spreads that can be <= 0")
        x = np.log(x)
        notes.append("levels: natural log of the selected columns")
    else:
        notes.append("levels: the selected columns as given (no log)")
    return x, iso_dates(f.index[ok]), notes, nd, len(f)


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = float(e @ e) / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return b, e, cov


def _nw_cov(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    XtXi = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        G = u[k:].T @ u[:-k]
        S += (1.0 - k / (lags + 1.0)) * (G + G.T)
    return XtXi @ S @ XtXi


# --------------------------------------------------------------------------------------------------------------------
# rolling beta / correlation vs a benchmark
# --------------------------------------------------------------------------------------------------------------------
def rolling_beta_corr(y: np.ndarray, b: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling OLS beta = cov(y, b) / var(b) and Pearson correlation over windows of ``window`` observations ending at each t
    (NaN for t < window - 1).  Every window is computed on its own values (no running sums), so a value depends only on its window."""
    n = len(y)
    beta = np.full(n, np.nan)
    corr = np.full(n, np.nan)
    wy = sliding_window_view(y, window)
    wb = sliding_window_view(b, window)
    yc = wy - wy.mean(1, keepdims=True)
    bc = wb - wb.mean(1, keepdims=True)
    sxy = (yc * bc).sum(1)
    sxx = (bc * bc).sum(1)
    syy = (yc * yc).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta[window - 1:] = sxy / sxx
        corr[window - 1:] = sxy / np.sqrt(sxx * syy)
    return beta, corr


def a_rolling_beta(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_panel(res, p["input_kind"])
    R, names = pr.values, pr.names
    bm = p["benchmark"]
    if bm == "":
        raise InvalidInputError(f"choose the benchmark column with the 'benchmark' parameter; selected columns: {names}")
    hits = [i for i, n in enumerate(names) if n == bm or n.split(":")[-1] == bm]
    if len(hits) != 1:
        raise InvalidInputError(f"benchmark {bm!r} must match exactly one selected column: {names}")
    ib = hits[0]
    T = R.shape[0]
    w = p["window"]
    need_rows(T, w + 10, f"rolling beta with window {w}")
    others = [i for i in range(len(names)) if i != ib]
    betas, corrs, rows = {}, {}, []
    lags = int(4 * (T / 100) ** (2 / 9))
    for i in others:
        beta, corr = rolling_beta_corr(R[:, i], R[:, ib], w)
        betas[names[i]], corrs[names[i]] = beta, corr
        X = np.column_stack([np.ones(T), R[:, ib]])
        coef, e, cov = _ols(R[:, i], X)
        se_h = math.sqrt(_nw_cov(X, e, lags)[1, 1])
        rb = beta[~np.isnan(beta)]
        rows.append([names[i], float(coef[1]), float(math.sqrt(cov[1, 1])), se_h, float(coef[0]),
                     float(1 - e @ e / np.sum((R[:, i] - R[:, i].mean()) ** 2)), float(np.corrcoef(R[:, i], R[:, ib])[0, 1]),
                     float(rb.min()), float(np.median(rb)), float(rb.max()), float(rb[-1])])
    tab = table_block(f"Beta and correlation versus {names[ib]}", ["column", "full-sample beta", "OLS s.e.", f"Newey-West s.e. ({lags} lags)",
                                                            "alpha per period", "R^2", "correlation", "rolling beta min",
                                                            "rolling beta median", "rolling beta max", "latest rolling beta"], rows,
               f"Rolling window {w} observations; the first {w - 1} are undefined.")
    text = pr.notes + [
        "Beta is an OLS slope of the column's returns on the benchmark's returns (same-period, no lag, no intercept constraint); it is "
        "a descriptive sensitivity of this sample, not a hedge guarantee.  Rolling betas are noisy (standard error ~ 1/sqrt(window)); "
        "they lag true changes by about half a window; asynchronous closes (different markets) bias betas towards zero; and "
        "a window of heavy-tailed returns is dominated by a few days.",
    ]
    return {"tables": [tab],
            "series": [indexed_block("Rolling beta", betas, pr.index, T), indexed_block("Rolling correlation", corrs, pr.index, T)],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# lead-lag cross-correlation
# --------------------------------------------------------------------------------------------------------------------
def ccf(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """corr(a_t, b_{t+k}) for k = -max_lag..max_lag (k > 0: a leads b).  Returns (lags, ccf, n used per lag)."""
    ks = np.arange(-max_lag, max_lag + 1)
    n = len(a)
    out, cnt = [], []
    for k in ks:
        x, y = (a[: n - k], b[k:]) if k >= 0 else (a[-k:], b[: n + k])
        out.append(float(np.corrcoef(x, y)[0, 1]))
        cnt.append(len(x))
    return ks, np.array(out), np.array(cnt)


def ar_fit_bic(x: np.ndarray, max_ar: int) -> np.ndarray:
    """AR(p) coefficients by OLS with a constant, p in 0..max_ar chosen by BIC on a common sample."""
    xc = x - x.mean()
    n = len(xc)
    best, bic_best = np.zeros(0), math.inf
    for p in range(0, max_ar + 1):
        y = xc[max_ar:]
        X = np.column_stack([xc[max_ar - k:n - k] for k in range(1, p + 1)]) if p else np.zeros((len(y), 0))
        b = np.linalg.lstsq(X, y, rcond=None)[0] if p else np.zeros(0)
        e = y - X @ b
        bic = len(y) * math.log(float(e @ e) / len(y)) + p * math.log(len(y))
        if bic < bic_best:
            best, bic_best = b, bic
    return best


def prewhiten(x: np.ndarray, phi: np.ndarray) -> np.ndarray:
    xc = x - x.mean()
    p = len(phi)
    if p == 0:
        return xc
    out = xc[p:].copy()
    for k in range(1, p + 1):
        out -= phi[k - 1] * xc[p - k:len(xc) - k]
    return out


def a_lead_lag(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_panel(res, p["input_kind"])
    i, j = _pick_two(pr.names, p["series_a"], p["series_b"], ("series_a", "series_b"))
    a, b = pr.values[:, i], pr.values[:, j]
    K = p["max_lag"]
    need_rows(len(a), 5 * K + 30, "lead-lag analysis")
    ks, c, cnt = ccf(a, b, K)
    phi = ar_fit_bic(a, p["max_ar"])
    aw, bw = prewhiten(a, phi), prewhiten(b, phi)
    _, cw, cntw = ccf(aw, bw, K)
    band, bandw = 1.96 / np.sqrt(cnt), 1.96 / np.sqrt(cntw)
    sig_raw, sig_w = np.abs(c) > band, np.abs(cw) > bandw
    best = int(np.argmax(np.abs(cw)))
    na, nb = pr.names[i], pr.names[j]
    tab = table_block(f"Cross-correlation corr({na}_t, {nb}_t+k)", ["lag k", "ccf", "95% band", "significant", "pre-whitened ccf", "95% band (pw)",
                                                              "significant (pw)"],
               [[int(k), float(c[m]), float(band[m]), bool(sig_raw[m]), float(cw[m]), float(bandw[m]), bool(sig_w[m])]
                for m, k in enumerate(ks)], f"k > 0: {na} leads {nb} by k periods; k < 0: {nb} leads {na}.")
    summ = kv_block("Summary", {
        "n": len(a), "AR order used to pre-whiten (BIC, fitted on the first series)": len(phi),
        "lags with |ccf| outside the raw band": int(sig_raw.sum()), "lags with |ccf| outside the pre-whitened band": int(sig_w.sum()),
        "lags tested": len(ks), "expected outside the band by chance (5%)": 0.05 * len(ks),
        "largest pre-whitened |ccf| at lag": int(ks[best]), "its value": float(cw[best])},
        "Pre-whitening filters both series with the AR filter of the first series (Box-Jenkins) so that serial correlation does not "
        "create spurious cross-correlation.")
    text = pr.notes + [
        f"{len(ks)} lags are tested at 5% each: about {0.05 * len(ks):.1f} will fall outside the band by chance, so a single "
        "marginal lag is not evidence of lead-lag.  The raw band assumes at least one series is white noise; for persistent series "
        "it is far too narrow (spurious cross-correlation) - rely on the pre-whitened column.  Correlation at a lag is not "
        "predictability net of costs, and non-synchronous timestamps (different closing times) create apparent lags.",
    ]
    return {"tables": [summ, tab],
            "series": [series_block("Cross-correlation", {"ccf": c, "upper 95%": band, "lower 95%": -band, "pre-whitened ccf": cw},
                            x=[int(k) for k in ks], x_label=f"lag k ({na} leads {nb} for k > 0)")],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# Granger causality
# --------------------------------------------------------------------------------------------------------------------
def _lagmat(x: np.ndarray, p: int, start: int) -> np.ndarray:
    n = len(x)
    return np.column_stack([x[start - k:n - k] for k in range(1, p + 1)]) if p else np.zeros((n - start, 0))


def granger_f(effect: np.ndarray, cause: np.ndarray, p: int, start: int | None = None) -> dict[str, float]:
    """F-test that p lags of ``cause`` add nothing to an AR(p) of ``effect`` (with constant): F = ((RSS_r - RSS_u)/p) / (RSS_u/(n-2p-1)).
    Also returns a heteroskedasticity-robust (HC0) Wald chi2(p) for the same restriction.  ``start`` fixes the common sample."""
    start = p if start is None else start
    y = effect[start:]
    n = len(y)
    Xr = np.column_stack([np.ones(n), _lagmat(effect, p, start)])
    Xu = np.column_stack([Xr, _lagmat(cause, p, start)])
    br, er, _ = _ols(y, Xr)
    bu, eu, _ = _ols(y, Xu)
    rss_r, rss_u = float(er @ er), float(eu @ eu)
    dof = n - Xu.shape[1]
    F = ((rss_r - rss_u) / p) / (rss_u / dof)
    XtXi = np.linalg.inv(Xu.T @ Xu)
    cov = XtXi @ ((Xu * eu[:, None]).T @ (Xu * eu[:, None])) @ XtXi
    idx = np.arange(Xr.shape[1], Xu.shape[1])
    wald = float(bu[idx] @ np.linalg.solve(cov[np.ix_(idx, idx)], bu[idx]))
    return {"F": float(F), "p": float(stats.f.sf(F, p, dof)), "wald": wald, "p_wald": float(stats.chi2.sf(wald, p)), "n": n,
            "sum_cause_coef": float(bu[idx].sum()), "rss_u": rss_u, "rss_r": rss_r}


def var_bic(x: np.ndarray, y: np.ndarray, p: int, start: int) -> float:
    """BIC of the bivariate VAR(p) with constants on the common sample starting at ``start``: n ln|Sigma| + (2(2p+1)) ln n."""
    n = len(x) - start
    X = np.column_stack([np.ones(n), _lagmat(x, p, start), _lagmat(y, p, start)])
    E = np.column_stack([x[start:] - X @ np.linalg.lstsq(X, x[start:], rcond=None)[0],
                         y[start:] - X @ np.linalg.lstsq(X, y[start:], rcond=None)[0]])
    ld = math.log(np.linalg.det(E.T @ E / n))
    return n * ld + 2 * (2 * p + 1) * math.log(n)


def select_var_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> int:
    bics = [var_bic(x, y, p, max_lag) for p in range(1, max_lag + 1)]
    return int(np.argmin(bics)) + 1


def a_granger(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_panel(res, p["input_kind"])
    i, j = _pick_two(pr.names, p["series_a"], p["series_b"], ("series_a", "series_b"))
    a, b = pr.values[:, i], pr.values[:, j]
    L = p["max_lag"]
    need_rows(len(a), 10 * L + 30, "Granger causality")
    lag = p["lag"] if p["lag"] > 0 else select_var_lag(a, b, L)
    na, nb = pr.names[i], pr.names[j]
    rows = []
    for cause, effect, nc, ne in ((a, b, na, nb), (b, a, nb, na)):
        g = granger_f(effect, cause, lag, L)
        rows.append([f"{nc} -> {ne}", lag, g["F"], g["p"], g["wald"], g["p_wald"], g["sum_cause_coef"], g["n"]])
    by_lag = []
    for q in range(1, L + 1):
        g1, g2 = granger_f(b, a, q, L), granger_f(a, b, q, L)
        by_lag.append([q, var_bic(a, b, q, L), g1["p"], g2["p"]])
    tab = table_block("Granger causality (F test; heteroskedasticity-robust Wald alongside)",
               ["direction", "lags", "F", "p (F)", "robust Wald chi2", "p (Wald)", "sum of cause coefficients", "n"], rows,
               "H0: the lags of the first series have no coefficient in the equation of the second (given the second's own lags).")
    tl = table_block("Sensitivity to the lag order (common sample)", ["lags", "VAR BIC", f"p {na} -> {nb}", f"p {nb} -> {na}"], by_lag,
              f"Lag {lag} " + ("fixed by you." if p["lag"] > 0 else "minimises the VAR BIC over 1.." + str(L) + "."))
    text = pr.notes + [
        "Granger causality means 'past values help predict', nothing more: it is not causation (omitted common drivers, "
        "non-synchronous timestamps and sampling frequency all create it).  The F test assumes stationary series with "
        "homoskedastic errors (the robust Wald relaxes the latter); it is sensitive to the lag order (see the sensitivity table) and "
        "two directions are tested, so expect false positives.  Use returns, not price levels (levels need a cointegration "
        "treatment).",
    ]
    return {"tables": [tab, tl], "series": [], "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# cointegration: Engle-Granger and Johansen with Monte-Carlo critical values
# --------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    return np.unique(np.round(np.geomspace(50, 3000, 12)).astype(int))


def _bucket(n: int) -> int:
    g = _grid()
    return int(g[np.argmin(np.abs(np.log(g) - math.log(max(n, 20))))])


def _adf_batch(U: np.ndarray, p: int) -> np.ndarray:
    """No-deterministics ADF t-statistic on each row of U (S x n): du_t = g u_{t-1} + sum_{i<=p} phi_i du_{t-i} + e_t."""
    S, n = U.shape
    du = np.diff(U, axis=1)
    y = du[:, p:]
    cols = [U[:, p:n - 1]] + [du[:, p - i:n - 1 - i] for i in range(1, p + 1)]
    X = np.stack(cols, axis=2)  # S x m x (p+1)
    XtX = np.einsum("smi,smj->sij", X, X)
    Xty = np.einsum("smi,sm->si", X, y)
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    e = y - np.einsum("smi,si->sm", X, beta)
    s2 = (e**2).sum(1) / (y.shape[1] - (p + 1))
    inv00 = np.linalg.inv(XtX)[:, 0, 0]
    return beta[:, 0] / np.sqrt(s2 * inv00)


def _eg_resid_batch(Z: np.ndarray) -> np.ndarray:
    """Residuals of the first series regressed on a constant and the others, for a batch Z (S x n x (k+1))."""
    S, n, m = Z.shape
    y = Z[:, :, 0]
    X = np.concatenate([np.ones((S, n, 1)), Z[:, :, 1:]], axis=2)
    XtX = np.einsum("sni,snj->sij", X, X)
    Xty = np.einsum("sni,sn->si", X, y)
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    return y - np.einsum("sni,si->sn", X, beta)


@lru_cache(maxsize=64)
def eg_null(n: int, n_regressors: int, lag: int, n_sim: int = 2000, seed: int = 20240) -> np.ndarray:
    """Sorted null distribution of the Engle-Granger residual-ADF t-statistic: independent Gaussian random walks of length ``n``
    (bucketed by the caller), the first regressed on a constant and ``n_regressors`` others, ADF with ``lag`` lagged differences.
    Computed here by simulation: critical values are Monte-Carlo, not read from a published table."""
    rng = np.random.default_rng(seed + 7919 * n_regressors + 31 * lag)
    out = []
    chunk = max(1, int(4e6 // (n * (n_regressors + 1))))
    left = n_sim
    while left > 0:
        s = min(chunk, left)
        Z = np.cumsum(rng.standard_normal((s, n, n_regressors + 1)), axis=1)
        out.append(_adf_batch(_eg_resid_batch(Z), lag))
        left -= s
    return np.sort(np.concatenate(out))


def _left_p(null: np.ndarray, stat: float) -> float:
    return float((1 + np.searchsorted(null, stat, side="right")) / (len(null) + 1))


def _crit(null: np.ndarray) -> dict[str, float]:
    return {"1%": float(np.quantile(null, 0.01)), "5%": float(np.quantile(null, 0.05)), "10%": float(np.quantile(null, 0.10))}


def _nested_rss(X: np.ndarray, y: np.ndarray) -> list[float]:
    """Residual sum of squares of ``y`` on the first 1, 2, ..., k columns of ``X``, from one QR of ``[X, y]``.  Falls back
    to one least-squares solve per model when ``X`` is (nearly) rank deficient."""
    k = X.shape[1]
    R = np.linalg.qr(np.column_stack([X, y]), mode="r")
    if len(y) > k and np.all(np.abs(np.diag(R)[:k]) > 1e-8 * np.linalg.norm(X, axis=0)):
        tail = np.cumsum((R[:, -1] ** 2)[::-1])[::-1]
        return [float(v) for v in tail[1 : k + 1]]
    out = []
    for j in range(1, k + 1):
        e = y - X[:, :j] @ np.linalg.lstsq(X[:, :j], y, rcond=None)[0]
        out.append(float(e @ e))
    return out


def adf_resid(u: np.ndarray, max_lag: int | None = None, fixed_lag: int | None = None) -> tuple[float, int]:
    """No-deterministics ADF t-statistic on ``u`` with the lag chosen by BIC on a common sample (or ``fixed_lag``)."""
    n = len(u)
    pmax = int(12 * (n / 100) ** 0.25) if max_lag is None else max_lag
    pmax = min(pmax, n // 4)
    if fixed_lag is not None:
        return float(_adf_batch(u[None], fixed_lag)[0]), fixed_lag
    du = np.diff(u)
    y = du[pmax:]
    X = np.column_stack([u[pmax:n - 1]] + [du[pmax - i:n - 1 - i] for i in range(1, pmax + 1)])
    best, bic_best = 0, math.inf
    for p, rss in enumerate(_nested_rss(X, y)):
        bic = len(y) * math.log(rss / len(y)) + (p + 1) * math.log(len(y))
        if bic < bic_best:
            best, bic_best = p, bic
    return float(_adf_batch(u[None], best)[0]), best


def eg_test(y: np.ndarray, X: np.ndarray, max_lag: int | None = None, fixed_lag: int | None = None, n_sim: int = 2000) -> dict[str, Any]:
    """Engle-Granger two-step test.  Step 1: OLS y = a + X b + u.  Step 2: ADF t-statistic on u (no deterministic terms; lags by BIC).
    The p-value and critical values come from ``eg_null`` (Monte Carlo with the same number of regressors and lags, length
    bucketed to the nearest of a geometric grid, asymptotic beyond the largest).  H0: no cointegration."""
    X = X.reshape(len(y), -1)
    if len(y) < 30:
        raise InsufficientDataError(f"Engle-Granger test: {len(y)} usable observations, at least 30 required")
    D = np.column_stack([np.ones(len(y)), X])
    b, u, _ = _ols(y, D)
    stat, lag = adf_resid(u, max_lag, fixed_lag)
    nb = _bucket(len(y))
    null = eg_null(nb, X.shape[1], lag, n_sim)
    return {"alpha": float(b[0]), "beta": b[1:], "resid": u, "stat": stat, "lag": lag, "p": _left_p(null, stat), "crit": _crit(null),
            "null_n": nb, "n": len(y)}


@lru_cache(maxsize=16)
def johansen_null(n: int, m: int, n_sim: int = 1000, seed: int = 4242, lags: int = 0) -> np.ndarray:
    """Sorted null distribution of the Johansen trace statistic for ``m`` common stochastic trends (= k - r): m independent Gaussian
    random walks of length ``n``, VECM with an unrestricted constant and ``lags`` lagged differences (the statistic is invariant
    to drift because Y_{t-1} is detrended)."""
    rng = np.random.default_rng(seed + 101 * m)
    out = []
    chunk = max(1, int(3e6 // (n * m)))
    left = n_sim
    while left > 0:
        s = min(chunk, left)
        Y = np.cumsum(rng.standard_normal((s, n, m)), axis=1)
        out.append(_trace_batch(Y, lags))
        left -= s
    return np.sort(np.concatenate(out))


def _detrend_basis(n: int) -> np.ndarray:
    """Orthonormal basis (n x 2) of the span of a constant and a linear trend."""
    t = np.arange(n, dtype=float)
    return np.linalg.qr(np.column_stack([np.ones(n), t - t.mean()]))[0]


def _trace_batch(Y: np.ndarray, p: int = 0) -> np.ndarray:
    S, n, m = Y.shape
    dY = np.diff(Y, axis=1)
    T = n - 1 - p
    Y1 = Y[:, p:-1, :]
    if p == 0:
        R0 = dY - dY.mean(1, keepdims=True)
        Q = _detrend_basis(n - 1)
        R1 = Y1 - np.einsum("ni,sij->snj", Q, np.einsum("ni,snj->sij", Q, Y1))
    else:
        lagd = np.concatenate([dY[:, p - i : n - 1 - i] for i in range(1, p + 1)], axis=2)
        const = np.ones((S, T, 1))
        trend = np.broadcast_to((np.arange(T) - (T - 1) / 2.0)[None, :, None], (S, T, 1))
        Q0 = np.linalg.qr(np.concatenate([const, lagd], axis=2))[0]
        Q1 = np.linalg.qr(np.concatenate([const, trend, lagd], axis=2))[0]
        R0 = dY[:, p:] - Q0 @ (Q0.transpose(0, 2, 1) @ dY[:, p:])
        R1 = Y1 - Q1 @ (Q1.transpose(0, 2, 1) @ Y1)
    S00 = np.einsum("sni,snj->sij", R0, R0) / T
    S01 = np.einsum("sni,snj->sij", R0, R1) / T
    S11 = np.einsum("sni,snj->sij", R1, R1) / T
    M = np.linalg.solve(S11, np.einsum("sij,sjk->sik", S01.transpose(0, 2, 1), np.linalg.solve(S00, S01)))
    lam = np.clip(np.linalg.eigvals(M).real, 1e-12, 1 - 1e-12)
    return -T * np.log1p(-lam).sum(1)


LAGGED_NULL_BUDGET = 3_000_000  # n * k * (k p + 2)^2; about ten seconds of simulation


def johansen(Y: np.ndarray, k_ar_diff: int = 1, n_sim: int = 1000, lagged_null: bool = False) -> dict[str, Any]:
    """Johansen (1988, 1991) trace and maximum-eigenvalue tests for the cointegrating rank of the k columns of ``Y`` (levels).

    VECM dY_t = c + Pi Y_{t-1} + sum_{i<=k_ar_diff} G_i dY_{t-i} + e_t; the constant is unrestricted and Y_{t-1} is detrended so
    that the statistic does not depend on drift (this makes the 5% critical values larger than the textbook 'unrestricted constant'
    tables, which assume non-zero drift: e.g. ~11.6 vs 3.8 for one trend, ~24 vs 15.5 for two).  Critical values and p-values for H0: rank <= r are Monte Carlo (see
    ``johansen_null``) for k - r common trends at the bucketed sample size, with no lagged differences (asymptotically
    irrelevant; in finite samples lags make the test over-reject).  Returns eigenvalues, statistics, p-values and the
    cointegrating vectors (columns of beta, normalised on the first variable).  ``lagged_null=True`` simulates the null at the
    exact sample size with the same number of lagged differences instead; when that would cost more than
    ``LAGGED_NULL_BUDGET`` the lag-free null is used and the trace statistic is scaled by (T - k p)/T (Reinsel and Ahn 1992).
    ``null_method`` in the result says which was used."""
    n, k = Y.shape
    p = k_ar_diff
    if n < 40 + 5 * p:
        raise InsufficientDataError(f"Johansen test: {n} usable observations, at least {40 + 5 * p} required")
    dY = np.diff(Y, axis=0)
    T = n - 1 - p
    y0 = dY[p:]
    lagd = [dY[p - i:n - 1 - i] for i in range(1, p + 1)]
    A = np.column_stack([np.ones(T)] + lagd)
    t = np.arange(p + 1, n, dtype=float)
    A1 = np.column_stack([np.ones(T), t - t.mean()] + lagd)
    R0 = y0 - A @ np.linalg.lstsq(A, y0, rcond=None)[0]
    Y1 = Y[p:-1]
    R1 = Y1 - A1 @ np.linalg.lstsq(A1, Y1, rcond=None)[0]
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T
    lam, V = eigh(S01.T @ np.linalg.solve(S00, S01), S11)
    order = np.argsort(lam)[::-1]
    lam, V = np.clip(lam[order], 1e-12, 1 - 1e-12), V[:, order]
    trace = np.array([-T * np.log1p(-lam[r:]).sum() for r in range(k)])
    maxeig = -T * np.log1p(-lam)
    simulate_lags = lagged_null and n <= 5000 and n * k * (k * p + 2) ** 2 <= LAGGED_NULL_BUDGET
    nb = n if simulate_lags else _bucket(T + 1)
    scale, method = 1.0, "simulated_lags" if simulate_lags else "lag_free"
    if lagged_null and not simulate_lags and p:
        scale, method = (T - k * p) / T, "reinsel_ahn"
    p_trace, crit5 = [], []
    for r in range(k):
        nl = johansen_null(nb, k - r, n_sim, lags=p if simulate_lags else 0)
        p_trace.append(float((1 + np.sum(nl >= scale * trace[r])) / (len(nl) + 1)))
        crit5.append(float(np.quantile(nl, 0.95)) / scale)  # on the scale of the raw statistic
    rank = 0
    while rank < k and p_trace[rank] < 0.05:
        rank += 1
    B = V / V[0:1, :]
    return {"eig": lam, "trace": trace, "maxeig": maxeig, "p_trace": p_trace, "crit5_trace": crit5, "rank": rank, "beta": B, "T": T,
            "null_n": nb, "null_method": method}


def a_cointegration(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    Y, idx, notes, nd, nraw = levels_panel(res, p["log"])
    k = Y.shape[1]
    if k > 4:
        raise InvalidInputError("the cointegration analysis supports 2 to 4 columns")
    need_rows(len(Y), 60, "cointegration tests")
    names = res.names
    tabs = []
    rows = []
    for dep in range(min(k, 2) if k == 2 else 1):  # both orderings for a pair; the first column dependent for k > 2
        order = [dep] + [c for c in range(k) if c != dep]
        e = eg_test(Y[:, order[0]], Y[:, order[1:]], fixed_lag=None if p["adf_lags"] < 0 else p["adf_lags"], n_sim=p["n_sim"])
        rows.append([f"{names[order[0]]} on " + ", ".join(names[c] for c in order[1:]), e["stat"], e["lag"], e["p"],
                     e["crit"]["1%"], e["crit"]["5%"], e["crit"]["10%"], float(e["alpha"]),
                     ", ".join(f"{names[c]}: {b:.6g}" for c, b in zip(order[1:], e["beta"]))])
    tabs.append(table_block("Engle-Granger residual-based test (H0: no cointegration)",
                     ["regression", "ADF t on residual", "lags (BIC)", "p-value (Monte Carlo)", "crit 1%", "crit 5%", "crit 10%",
                      "intercept", "hedge coefficient(s)"], rows,
                     f"Critical values simulated from independent random walks at length ~{e['null_n']} (this sample: {e['n']}); the "
                     "usual Dickey-Fuller values are NOT valid for residuals. The coefficient is super-consistent but has a non-standard "
                     "distribution: its OLS s.e. is not reported because it is not valid."))
    j = johansen(Y, p["k_ar_diff"], p["n_sim"])
    tabs.append(table_block("Johansen trace and maximum-eigenvalue tests (H0: rank <= r)",
                     ["r", "eigenvalue", "trace statistic", "5% critical (MC)", "p-value (MC)", "max-eigenvalue statistic"],
                     [[r, float(j["eig"][r]), float(j["trace"][r]), j["crit5_trace"][r], j["p_trace"][r], float(j["maxeig"][r])]
                      for r in range(k)],
                     f"{j['T']} effective observations, {p['k_ar_diff']} lagged difference(s), unrestricted constant; estimated "
                     f"rank (sequential 5% trace) = {j['rank']}."))
    tabs.append(table_block("Johansen cointegrating vectors (columns normalised on the first variable)", ["variable"] + [f"beta_{r + 1}" for r in range(k)],
                     [[names[i]] + [float(j["beta"][i, r]) for r in range(k)] for i in range(k)],
                     "Only the first rank-many vectors are meaningful; the intercept of the relation is not identified here."))
    text = notes + [
        f"Both tests run on {'log ' if p['log'] else ''}levels of the selected columns. 'Not rejected' is not evidence of no "
        "cointegration: with a spread half-life of tens of periods and a few hundred observations the power of both tests is "
        "low (measured in the test-suite).  Screening many pairs and keeping those that pass guarantees spurious "
        "'cointegrated' pairs (about 5% of independent random-walk pairs pass at the 5% level).",
        "Engle-Granger depends on which series is the dependent one; Johansen is symmetric but needs the VAR lag order and its "
        "critical values here ignore lagged differences (finite-sample over-rejection with many lags).  Both assume a stable "
        "relationship: a structural break in the hedge ratio destroys cointegration in the sample.",
    ]
    return {"tables": tabs, "series": [], "text": text, "missing": {"n_missing": nd, "n_observations": nraw}}


# --------------------------------------------------------------------------------------------------------------------
# Kalman-filter dynamic hedge ratio
# --------------------------------------------------------------------------------------------------------------------
def kalman_hedge_filter(y: np.ndarray, x: np.ndarray, qa: float, qb: float, r: float, theta0: np.ndarray, P0: np.ndarray,
                        start: int, adaptive_r: bool = False, q_rel: float = 0.0
                        ) -> dict[str, np.ndarray | float]:
    """Random-walk-coefficient regression  y_t = a_t + b_t x_t + v_t,  (a_t, b_t) = (a_{t-1}, b_{t-1}) + w_t,  v ~ N(0, R),
    w ~ N(0, diag(qa, qb)).  Standard Kalman recursions with scalar arithmetic.  Returns arrays over t = start..n-1:
    the PREDICTED coefficients (before seeing y_t), the innovation e_t = y_t - a_{t|t-1} - b_{t|t-1} x_t, its variance S_t,
    the Gaussian log-likelihood and, in ``adaptive_r`` mode, R_t = running mean of e^2 (causal) with q = q_rel * R_t."""
    n = len(y)
    a, b = float(theta0[0]), float(theta0[1])
    p00, p01, p11 = float(P0[0, 0]), float(P0[0, 1]), float(P0[1, 1])
    m = n - start
    A, B, E, Sv = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    ll = 0.0
    sse, cnt = r * 1.0, 1.0
    for t in range(start, n):
        if adaptive_r:
            r = sse / cnt
            qa = qb = q_rel * r
        p00 += qa
        p11 += qb
        xt = x[t]
        S = p00 + 2.0 * xt * p01 + xt * xt * p11 + r
        e = y[t] - a - b * xt
        i = t - start
        A[i], B[i], E[i], Sv[i] = a, b, e, S
        ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
        k0 = (p00 + p01 * xt) / S
        k1 = (p01 + p11 * xt) / S
        a += k0 * e
        b += k1 * e
        p00, p01, p11 = p00 - S * k0 * k0, p01 - S * k0 * k1, p11 - S * k1 * k1
        if adaptive_r:
            sse += e * e
            cnt += 1.0
    return {"a": A, "b": B, "e": E, "S": Sv, "loglik": ll}


def kalman_init(y: np.ndarray, x: np.ndarray, warmup: int) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS on the first ``warmup`` points: (theta0, P0 = s^2 (X'X)^-1, s^2).  Uses only those points."""
    X = np.column_stack([np.ones(warmup), x[:warmup]])
    b, _, cov = _ols(y[:warmup], X)
    s2 = float(np.sum((y[:warmup] - X @ b) ** 2) / (warmup - 2))
    return b, cov, s2


def a_kalman_hedge(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    Y, idx, notes, nd, nraw = levels_panel(res, p["log"])
    i, j = _pick_two(res.names, p["y"], p["x"], ("y", "x"))
    y, x = Y[:, i], Y[:, j]
    n = len(y)
    w = p["warmup"]
    need_rows(n, w + 50, "Kalman hedge ratio")
    if n > 5000:
        raise InvalidInputError("the Kalman hedge analysis supports at most 5000 rows (maximum-likelihood fit is O(n) per evaluation)")
    my, sy = float(y[:w].mean()), float(y[:w].std(ddof=1))
    mx, sx = float(x[:w].mean()), float(x[:w].std(ddof=1))
    if sx == 0 or sy == 0:
        raise InvalidInputError("a series is constant over the warm-up window")
    yt, xt = (y - my) / sy, (x - mx) / sx
    th0, P0, s2 = kalman_init(yt, xt, w)

    def nll(v: np.ndarray) -> float:
        q = np.exp(v)
        return -float(kalman_hedge_filter(yt, xt, q[0], q[1], q[2], th0, P0, w)["loglik"])

    v0 = np.log([1e-6 * s2 + 1e-12, 1e-6 * s2 + 1e-12, s2 + 1e-12])
    opt = optimize.minimize(nll, v0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4})
    q = np.exp(opt.x)
    f = kalman_hedge_filter(yt, xt, q[0], q[1], q[2], th0, P0, w)
    beta = f["b"] * sy / sx
    alpha = my + sy * f["a"] - beta * mx
    z = f["e"] / np.sqrt(f["S"])
    ob, _, _ = _ols(y, np.column_stack([np.ones(n), x]))
    sub = None if idx is None else idx[w:]
    ols_beta = float(ob[1])
    tab = kv_block("Kalman filter hedge ratio", {
        "static OLS hedge ratio (full sample)": ols_beta, "latest dynamic hedge ratio (predicted)": float(beta[-1]),
        "dynamic hedge ratio min": float(beta.min()), "dynamic hedge ratio max": float(beta.max()),
        "state noise variance, intercept (standardised units)": float(q[0]), "state noise variance, hedge ratio (standardised units)": float(q[1]),
        "observation noise variance (standardised units)": float(q[2]), "log-likelihood": float(f["loglik"]),
        "optimiser converged": bool(opt.success), "warm-up bars (OLS initialisation)": w,
        "standardised innovations: std (should be ~1)": float(z.std(ddof=1)),
        "standardised innovations: lag-1 autocorrelation": float(np.corrcoef(z[1:], z[:-1])[0, 1]),
        "fraction |z| > 2": float(np.mean(np.abs(z) > 2))},
        "The filtered coefficients are causal (use data up to the bar before); the three noise variances were fitted on the WHOLE "
        "sample, so the path is not a clean out-of-sample hedge ratio.")
    text = notes + [
        "Model: y_t = a_t + b_t x_t + v_t with random-walk a_t, b_t.  Variances by Nelder-Mead maximum likelihood after "
        "standardising both series with their warm-up mean/sd; the optimiser can stop at a flat likelihood (variance of b near 0 means "
        "'static hedge ratio is enough').  The hedge ratio drifts for any noise, so a moving beta is not by itself evidence of a "
        "changing relationship.  The z-score is the standardised one-step prediction error, usable as a causal spread signal.",
    ]
    return {"tables": [tab],
            "series": [indexed_block("Dynamic hedge ratio", {"Kalman (predicted)": beta, "static OLS": np.full(len(beta), ols_beta)}, sub, len(beta)),
                       indexed_block("Standardised innovation (spread z-score)", {"z": z}, sub, len(z)),
                       indexed_block("Dynamic intercept", {"alpha": alpha}, sub, len(alpha))],
            "text": text, "missing": {"n_missing": nd, "n_observations": nraw}}


# --------------------------------------------------------------------------------------------------------------------
# Ornstein-Uhlenbeck fit
# --------------------------------------------------------------------------------------------------------------------
def ou_fit(x: np.ndarray, dt: float = 1.0) -> dict[str, float]:
    """Exact discretisation x_{t+1} = a + b x_t + e of dX = theta (mu - X) dt + sigma dW with b = exp(-theta dt),
    a = mu (1 - b), Var(e) = sigma^2 (1 - b^2) / (2 theta).  OLS on (x_t, x_{t+1}); theta = -ln(b)/dt (needs 0 < b < 1),
    half-life = ln 2 / theta.  b >= 1 means no mean reversion in the sample (half-life reported as infinite)."""
    X = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    (a, b), e, cov = _ols(x[1:], X)
    s = float(np.std(e, ddof=2))
    out = {"a": float(a), "b": float(b), "resid_sd": s, "se_b": float(math.sqrt(cov[1, 1])), "n": len(x) - 1}
    if 0 < b < 1:
        th = -math.log(b) / dt
        out.update({"theta": th, "mu": float(a / (1 - b)), "half_life": math.log(2) / th, "sd_eq": s / math.sqrt(1 - b * b),
                    "sigma": s * math.sqrt(2 * th / (1 - b * b))})
    else:
        out.update({"theta": float("nan"), "mu": float(x.mean()), "half_life": math.inf, "sd_eq": float("nan"), "sigma": float("nan")})
    return out


def ou_bootstrap(x: np.ndarray, n_boot: int, rng: np.random.Generator, dt: float = 1.0) -> dict[str, Any]:
    """Residual bootstrap of the AR(1): resample the OLS residuals, rebuild paths from x_0, re-estimate b.  Returns the basic
    (pivotal) 95% interval of b mapped to the half-life (upper limit infinite when the interval for b reaches 1), the plain
    percentile interval for comparison, the bootstrap draws and the bias-corrected b."""
    fit = ou_fit(x, dt)
    a, b = fit["a"], fit["b"]
    X = np.column_stack([np.ones(len(x) - 1), x[:-1]])
    e = x[1:] - X @ np.array([a, b])
    e = e - e.mean()
    n = len(x)
    bs = np.empty(n_boot)
    chunk = max(16, 2_000_000 // n)  # replicates held in memory at once; the random stream is the same for any chunk
    for lo in range(0, n_boot, chunk):
        m = min(chunk, n_boot - lo)
        draws = rng.choice(e, size=(m, n - 1))
        path = np.empty((m, n))
        path[:, 0] = x[0]
        for t in range(n - 1):
            path[:, t + 1] = a + b * path[:, t] + draws[:, t]
        xl, xn = path[:, :-1], path[:, 1:]
        xlc, xnc = xl - xl.mean(1, keepdims=True), xn - xn.mean(1, keepdims=True)
        bs[lo : lo + m] = (xlc * xnc).sum(1) / (xlc * xlc).sum(1)

    def half_life(v: np.ndarray | float) -> np.ndarray:
        v = np.asarray(v, float)
        good = (v > 0) & (v < 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(good, math.log(2) * dt / -np.log(np.where(good, v, 0.5)), np.inf)

    # basic (pivotal) bootstrap interval for b: [2 b - q97.5(b*), 2 b - q2.5(b*)], mapped to the half-life.  It corrects the
    # downward bias of OLS b; the plain percentile interval was measured at ~75-80% coverage near a unit root, this one ~90-95%.
    b_lo, b_hi = 2 * b - float(np.quantile(bs, 0.975)), 2 * b - float(np.quantile(bs, 0.025))
    hl_lo = 0.0 if b_lo <= 0 else float(half_life(b_lo))
    hl_hi = math.inf if b_hi >= 1 else float(half_life(b_hi))
    hl = half_life(bs)
    return {"b_boot": bs, "hl_boot": hl, "hl_lo": hl_lo, "hl_hi": hl_hi, "b_lo": b_lo, "b_hi": b_hi,
            "hl_lo_pct": float(np.quantile(hl, 0.025)), "hl_hi_pct": float(np.quantile(hl, 0.975)),
            "share_unit_root": float(np.mean(bs >= 1)), "b_bias_corrected": float(2 * b - bs.mean())}


def causal_zscore(x: np.ndarray, window: int) -> np.ndarray:
    """z_t = (x_t - mean of the last ``window`` values incl. t) / their sd (ddof 1); NaN for the first window-1 points."""
    z = np.full(len(x), np.nan)
    w = sliding_window_view(x, window)
    step = max(1, 2_000_000 // window)  # windows expanded in memory at once
    for lo in range(0, len(w), step):
        part = w[lo : lo + step]
        sd = part.std(1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z[window - 1 + lo : window - 1 + lo + len(part)] = (x[window - 1 + lo : window - 1 + lo + len(part)] - part.mean(1)) / sd
    return z


def signal_counts(z: np.ndarray, enter: float, leave: float) -> tuple[int, int, float]:
    """Entries into |z| > enter (long below -enter / short above), exits at |z| < leave; returns (long entries, short entries, time in market)."""
    pos = nl = ns = inm = 0
    for v in z:
        if np.isnan(v):
            continue
        if pos == 0:
            if v < -enter:
                pos, nl = 1, nl + 1
            elif v > enter:
                pos, ns = -1, ns + 1
        elif (pos == 1 and v > -leave) or (pos == -1 and v < leave):
            pos = 0
        inm += pos != 0
    return nl, ns, inm / max(1, int(np.sum(~np.isnan(z))))


def _ou_tables(x: np.ndarray, p: dict[str, Any], rng: np.random.Generator, dt: float, unit: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    f = ou_fit(x, dt)
    bs = ou_bootstrap(x, p["n_boot"], rng, dt)
    hl = f["half_life"]
    win = int(min(max(20, math.ceil(3 * hl)) if math.isfinite(hl) else 60, len(x) // 3))
    zc = causal_zscore(x, win)
    zi = (x - f["mu"]) / f["sd_eq"] if math.isfinite(f["sd_eq"]) else np.full(len(x), np.nan)
    nl, ns, tim = signal_counts(zc, p["entry_z"], p["exit_z"])
    tab = kv_block("Ornstein-Uhlenbeck fit (AR(1) on the series)", {
        "observations (pairs)": f["n"], "b = exp(-theta dt)": f["b"], "s.e. of b (OLS)": f["se_b"], "b bootstrap 95% CI (basic/pivotal)": f"[{bs['b_lo']:.5g}, {bs['b_hi']:.5g}]",
        "bootstrap share of b* >= 1 (no mean reversion)": bs["share_unit_root"], "b bias-corrected (2 b - mean b*)": bs["b_bias_corrected"],
        f"theta (per {unit})": f["theta"], "long-run mean mu": f["mu"], "equilibrium sd": f["sd_eq"], f"diffusion sigma (per sqrt {unit})": f["sigma"],
        f"half-life ({unit}s)": hl, f"half-life 95% bootstrap CI ({unit}s, basic/pivotal)": f"[{bs['hl_lo']:.5g}, {'inf' if math.isinf(bs['hl_hi']) else format(bs['hl_hi'], '.5g')}]",
        "bootstrap draws": p["n_boot"]},
        "Half-life = ln 2 / theta.  OLS b is biased downward in finite samples (about -(1 + 3b)/n), so the point half-life is biased "
        "short; the interval is a basic bootstrap that corrects this (coverage measured at ~90-95% for half-lives of 15-30 bars in "
        "500-1000 bars of an exact OU; it is approximate).  If the CI reaches infinity the data cannot distinguish this series from "
        "a random walk.")
    sig = kv_block("z-score signal", {
        f"causal rolling window ({unit}s)": win, f"entries long (z < -{p['entry_z']})": nl, f"entries short (z > {p['entry_z']})": ns,
        f"fraction of time in market (exit at |z| < {p['exit_z']})": tim,
        "fraction of bars with |causal z| > entry": float(np.nanmean(np.abs(zc) > p["entry_z"])) if np.any(~np.isnan(zc)) else None},
        "Causal z uses a trailing window (no look-ahead).  The in-sample z (series below) uses the FULL-SAMPLE mu and sd: it "
        "looks ahead and must not be used to judge a trading rule.")
    return [tab, sig], {"zc": zc, "zi": zi, "fit": f, "boot": bs}


def a_ou_fit(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
    x = s.to_numpy()[ok]
    notes = list(res.notes)
    if (~ok).any():
        notes.append(f"{int((~ok).sum())} missing observations dropped (stored data unchanged)")
    need_rows(len(x), 50, "Ornstein-Uhlenbeck fit")
    if p["log"]:
        if np.any(x <= 0):
            raise InvalidInputError("log=true needs strictly positive values")
        x = np.log(x)
        notes.append("natural log of the series taken before fitting")
    idx = iso_dates(res.frame.index[ok])
    dt = 1.0
    unit = "bar"
    if res.has_dates and len(x) > 1:
        days = float((res.frame.index[ok][-1] - res.frame.index[ok][0]).days) / (len(x) - 1)
        notes.append(f"mean spacing {days:.3f} calendar days per bar; half-life is reported in bars")
    rng = np.random.default_rng(p["seed"])
    tabs, o = _ou_tables(x, p, rng, dt, unit)
    text = notes + [
        "Apply this to a series you believe is mean-reverting (e.g. a spread you built or uploaded).  An OU fit always returns "
        "numbers: for a random walk it returns a very long, very uncertain half-life, which the bootstrap CI exposes.  Results "
        "assume a constant mean and speed over the sample; drift in the mean (a level shift) is read as slow reversion.",
    ]
    return {"tables": tabs,
            "series": [indexed_block("Series and OU long-run mean", {col: x, "mu": np.full(len(x), o["fit"]["mu"])}, idx, len(x)),
                       indexed_block("z-score: causal rolling and (look-ahead) in-sample", {"causal z": o["zc"], "in-sample z (look-ahead)": o["zi"]}, idx, len(x))],
            "text": text, "missing": {"n_missing": int((~ok).sum()), "n_observations": len(s)}}


# --------------------------------------------------------------------------------------------------------------------
# hedge-ratio spread and signals (shared with the simulator)
# --------------------------------------------------------------------------------------------------------------------
HEDGES = ["rolling_ols", "kalman", "static_full_sample"]


def hedge_signals(sy: np.ndarray, sx: np.ndarray, method: str, window: int = 60, q_rel: float = 1e-4, warmup: int = 30
                  ) -> dict[str, np.ndarray]:
    """Per-bar hedge ratio, intercept and spread z-score of y on x.  ``beta[t]``/``alpha[t]``/``z[t]`` use data up to bar t only
    (rolling_ols: the window ending at t; kalman: the prediction before y_t is seen, z = standardised innovation) EXCEPT
    ``static_full_sample``, which uses the whole sample (look-ahead).  NaN until the method has enough data."""
    n = len(sy)
    beta, alpha, z = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if method == "static_full_sample":
        b, e, _ = _ols(sy, np.column_stack([np.ones(n), sx]))
        sd = float(np.std(e, ddof=2))
        beta[:], alpha[:], z[:] = b[1], b[0], e / sd
    elif method == "rolling_ols":
        wy, wx = sliding_window_view(sy, window), sliding_window_view(sx, window)
        yc, xc = wy - wy.mean(1, keepdims=True), wx - wx.mean(1, keepdims=True)
        sxx = (xc * xc).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (xc * yc).sum(1) / sxx
            a = wy.mean(1) - b * wx.mean(1)
            res = sy[window - 1:] - a - b * sx[window - 1:]
            wres = (yc - b[:, None] * xc)
            sd = np.sqrt((wres * wres).sum(1) / (window - 2))
            beta[window - 1:], alpha[window - 1:], z[window - 1:] = b, a, res / sd
    elif method == "kalman":
        my, sdy = float(sy[:warmup].mean()), float(sy[:warmup].std(ddof=1))
        mx, sdx = float(sx[:warmup].mean()), float(sx[:warmup].std(ddof=1))
        if sdy > 0 and sdx > 0:
            yt, xt = (sy - my) / sdy, (sx - mx) / sdx
            th0, P0, s2 = kalman_init(yt, xt, warmup)
            f = kalman_hedge_filter(yt, xt, 0.0, 0.0, s2, th0, P0, warmup, adaptive_r=True, q_rel=q_rel)
            bb = f["b"] * sdy / sdx
            beta[warmup:] = bb
            alpha[warmup:] = my + sdy * f["a"] - bb * mx
            z[warmup:] = f["e"] / np.sqrt(f["S"])
    else:
        raise InvalidInputError(f"unknown hedge method {method!r}; choose from {HEDGES}")
    return {"beta": beta, "alpha": alpha, "z": z}


def a_pairs_spread(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    Y, idx, notes, nd, nraw = levels_panel(res, p["log"])
    i, j = _pick_two(res.names, p["y"], p["x"], ("y", "x"))
    sy, sx = Y[:, i], Y[:, j]
    n = len(sy)
    need_rows(n, max(100, p["window"] + 50), "pairs spread")
    h = hedge_signals(sy, sx, p["hedge"], p["window"], p["kalman_q"], p["warmup"])
    spread = sy - h["beta"] * sx - h["alpha"]
    ok = ~np.isnan(spread)
    rng = np.random.default_rng(p["seed"])
    ou_tabs, o = _ou_tables(spread[ok], {**p, "n_boot": p["n_boot"]}, rng, 1.0, "bar")
    e = eg_test(sy, sx[:, None], n_sim=1000)
    tab = kv_block("Hedge ratio and Engle-Granger check", {
        "method": p["hedge"], "latest hedge ratio": float(h["beta"][-1]), "hedge ratio min": float(np.nanmin(h["beta"])),
        "hedge ratio max": float(np.nanmax(h["beta"])), "Engle-Granger ADF t (full-sample OLS)": e["stat"], "Engle-Granger p-value (MC)": e["p"],
        "latest z-score": float(h["z"][-1]), "fraction of bars with |z| > entry": float(np.nanmean(np.abs(h["z"]) > p["entry_z"]))},
        "The Engle-Granger check is full-sample (it looks at the whole series); the spread/z-score columns are causal except for "
        "hedge = static_full_sample.")
    warn = ["LOOK-AHEAD: hedge = static_full_sample estimates the hedge ratio, intercept and spread volatility from the WHOLE sample; "
            "any signal built on it is not tradeable as is."] if p["hedge"] == "static_full_sample" else []
    text = notes + warn + [
        "Spread = y - beta x - alpha on the chosen levels.  The OU statistics describe the spread values that exist for the chosen "
        "hedge method (rolling/Kalman spreads are re-centred by their own intercept, so their apparent mean reversion is partly "
        "built in).  Pairs chosen because they look cointegrated in-sample are selected on the outcome: expect worse "
        "out-of-sample behaviour.",
    ]
    sub = idx
    return {"tables": [tab] + ou_tabs,
            "series": [indexed_block("Hedge ratio", {"beta": h["beta"]}, sub, n), indexed_block("Spread and z-score", {"spread": spread, "z": h["z"]}, sub, n)],
            "text": text, "missing": {"n_missing": nd, "n_observations": nraw}}


# --------------------------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------------------------
_LOG = P("log", "bool", True, description="use natural-log levels")
_PAIR_Y = P("y", "str", "", description="dependent column (blank: first of exactly two selected columns)")
_PAIR_X = P("x", "str", "", description="explanatory column (blank: second of exactly two)")
_SA = P("series_a", "str", "", description="first column (blank: first of exactly two selected)")
_SB = P("series_b", "str", "", description="second column (blank: second of exactly two selected)")

ANALYSES_EXT: list[Analysis] = [
    Analysis("rolling_beta", "Rolling beta and correlation vs a benchmark",
             "Rolling OLS beta and correlation of every selected column against a benchmark column you name, plus full-sample beta "
             "with Newey-West s.e. Limits: rolling betas are noisy (s.e. ~ 1/sqrt(window)) and lag true changes; asynchronous "
             "closes bias beta towards 0; descriptive, not a hedge guarantee.", "panel", 40,
             [PANEL_KIND, P("benchmark", "str", "", description="name of the benchmark column (required)"),
              P("window", "int", 60, 10, 2000)], a_rolling_beta),
    Analysis("lead_lag", "Lead-lag cross-correlation",
             "Cross-correlation of two series at lags -K..K with 95% bands, raw and pre-whitened (Box-Jenkins). Limits: the raw band is "
             "far too narrow for persistent series, 2K+1 lags are tested at 5% each, and non-synchronous timestamps create "
             "apparent lags; correlation is not tradable predictability.", "panel", 60,
             [PANEL_KIND, _SA, _SB, P("max_lag", "int", 10, 1, 60), P("max_ar", "int", 10, 0, 40,
                                                                       description="maximum AR order for pre-whitening")], a_lead_lag),
    Analysis("granger", "Granger causality (F test, BIC lag)",
             "Granger-causality F tests in both directions with the lag order chosen by the VAR BIC (or fixed), a robust Wald test and a "
             "lag-sensitivity table. Limits: predictive, not causal; assumes stationary series (use returns); sensitive to the lag "
             "order; omitted common drivers and timestamp asynchrony create false positives.", "panel", 60,
             [PANEL_KIND, _SA, _SB, P("max_lag", "int", 8, 1, 30), P("lag", "int", 0, 0, 30, description="0 = choose by BIC")], a_granger),
    Analysis("cointegration", "Cointegration: Engle-Granger and Johansen",
             "Engle-Granger (both orderings for a pair) and Johansen trace / max-eigenvalue tests on levels of 2-4 columns, with "
             "Monte-Carlo critical values simulated here (not read from a table). Limits: low power for slow mean reversion in samples "
             "of a few hundred bars; EG depends on the ordering; Johansen critical values ignore lagged differences; screening many "
             "pairs yields ~5% spurious passes among independent random walks; a break in the relation kills it.", "panel", 60,
             [_LOG, P("adf_lags", "int", -1, -1, 30, description="-1 = BIC"), P("k_ar_diff", "int", 1, 0, 10),
              P("n_sim", "int", 1000, 300, 6000, description="Monte-Carlo size for critical values")], a_cointegration),
    Analysis("kalman_hedge", "Kalman-filter dynamic hedge ratio",
             "Time-varying hedge ratio and intercept of y on x by a random-walk-coefficient Kalman filter with variances fitted by "
             "maximum likelihood, plus the standardised innovation as a causal spread z-score. Limits: variances are fitted on the whole "
             "sample, the optimiser may stop at a flat likelihood, a moving beta is not proof of a changing relationship; max 5000 rows.",
             "panel", 100, [_LOG, _PAIR_Y, _PAIR_X, P("warmup", "int", 30, 10, 500, description="bars used to initialise the filter")],
             a_kalman_hedge),
    Analysis("ou_fit", "Ornstein-Uhlenbeck fit and z-score",
             "AR(1)/OU fit of one (spread) series: speed, mean, equilibrium sd, half-life with a residual-bootstrap CI, causal rolling "
             "z-score and signal counts. Limits: OLS b is biased down (half-life biased short); a random walk still yields numbers "
             "(see the CI reaching infinity); assumes a constant mean and speed; the in-sample z-score looks ahead.", "series", 50,
             [SEED, P("log", "bool", False, description="fit the log of the series (needs positive values)"),
              P("n_boot", "int", 500, 100, 5000), P("entry_z", "float", 2.0, 0.5, 5.0), P("exit_z", "float", 0.5, 0.0, 3.0)], a_ou_fit),
    Analysis("pairs_spread", "Pairs spread: hedge ratio, OU and z-score",
             "Spread of two columns under a rolling-OLS, Kalman or static hedge ratio, its OU fit with bootstrap half-life CI, z-score "
             "and the full-sample Engle-Granger p-value. Limits: static_full_sample is look-ahead; rolling/Kalman spreads are re-centred "
             "so their reversion is partly built in; pairs picked for looking cointegrated are selected on the outcome.", "panel", 100,
             [SEED, _LOG, _PAIR_Y, _PAIR_X, P("hedge", "str", "rolling_ols", choices=HEDGES), P("window", "int", 60, 20, 1000),
              P("kalman_q", "float", 1e-4, 1e-8, 1e-1, description="Kalman state noise relative to observation noise"),
              P("warmup", "int", 30, 10, 500), P("n_boot", "int", 300, 100, 3000), P("entry_z", "float", 2.0, 0.5, 5.0),
              P("exit_z", "float", 0.5, 0.0, 3.0)], a_pairs_spread),
]
