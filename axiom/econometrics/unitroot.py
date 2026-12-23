"""Unit-root and stationarity tests: ADF (with lag selection), KPSS and Phillips-Perron (tau).

* ``adf``: augmented Dickey-Fuller regression  dy_t = a + b t + rho y_{t-1} + sum_{i=1}^{p} g_i dy_{t-i} + e_t,
  statistic = t-ratio of rho; deterministic terms ``regression`` in {"n", "c", "ct"}; lag ``p`` by AIC, BIC or
  general-to-specific t-stat on a *common* sample (max lag ``12 (T/100)^{1/4}``), then re-estimated on the largest
  available sample - the same design as ``statsmodels.tsa.stattools.adfuller`` so statistics can be compared exactly.
* ``kpss``: KPSS level/trend-stationarity statistic with Bartlett long-run variance, default lag
  ``ceil(12 (T/100)^{1/4})`` ("legacy" rule).
* ``pp``: Phillips-Perron tau with Newey-West long-run variance.

*Critical values and p-values are not taken from published tables.* They come from a Monte-Carlo null distribution
computed here for the given regression type and (bucketed) sample size, under iid Gaussian errors: ADF/PP from a
random walk (lag-0 Dickey-Fuller regression, the null law is asymptotically lag-free), KPSS from iid noise processed with
the same lag rule. Hence p-values have resolution ~1/n_sim and a Monte-Carlo error; the benchmark compares the resulting
5% critical values with statsmodels' MacKinnon values. For T above the largest bucket (2000) the T = 2000 law is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

_GRID = (30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000)
N_SIM = 20000


def _bucket(n: int) -> int:
    return min(_GRID, key=lambda g: abs(math.log(g) - math.log(max(n, 10))))


def _det_basis(n: int, regression: str) -> np.ndarray:
    cols = []
    if regression in ("c", "ct"):
        cols.append(np.ones(n))
    if regression == "ct":
        cols.append(np.arange(1, n + 1, dtype=float))
    return np.column_stack(cols) if cols else np.zeros((n, 0))


def _ols(X: np.ndarray, y: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    ssr = float(res @ res)
    n, k = X.shape
    s2 = ssr / (n - k)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, res, ssr, cov


@dataclass
class UnitRootResult:
    test: str
    stat: float
    pvalue: float
    crit: dict
    usedlag: int
    nobs: int
    regression: str
    reject_5pct: bool
    null: str


def _adf_design(y: np.ndarray, lag: int, regression: str, maxlag: int):
    dy = np.diff(y)
    nobs = dy.size - maxlag
    # columns: y_{t-1}, dy_{t-1..t-lag}, deterministics; rows aligned on the common sample of size nobs
    ylag = y[maxlag : maxlag + nobs]
    cols = [ylag] + [dy[maxlag - i : maxlag - i + nobs] for i in range(1, lag + 1)]
    D = _det_basis(nobs, regression)
    X = np.column_stack([*cols, D]) if D.shape[1] else np.column_stack(cols)
    return X, dy[maxlag:]


@lru_cache(maxsize=64)
def _adf_null(regression: str, nobs: int, n_sim: int = N_SIM, seed: int = 12345) -> np.ndarray:
    """Sorted null draws of the lag-0 DF t-statistic for a random walk with N(0,1) steps (``nobs`` regression rows)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, nobs, ord(regression[-1])]))
    D = _det_basis(nobs, regression)
    Q = np.linalg.qr(D)[0] if D.shape[1] else None
    out = []
    chunk = max(1, min(n_sim, 4_000_000 // nobs))
    done = 0
    while done < n_sim:
        s = min(chunk, n_sim - done)
        e = rng.standard_normal((s, nobs))
        y = np.concatenate([np.zeros((s, 1)), np.cumsum(e, axis=1)], axis=1)
        ylag, dy = y[:, :-1], e
        if Q is not None:
            ylag = ylag - (ylag @ Q) @ Q.T
            dy = dy - (dy @ Q) @ Q.T
        sxx = np.einsum("ij,ij->i", ylag, ylag)
        rho = np.einsum("ij,ij->i", ylag, dy) / sxx
        res = dy - rho[:, None] * ylag
        s2 = np.einsum("ij,ij->i", res, res) / (nobs - 1 - D.shape[1])
        out.append(rho / np.sqrt(s2 / sxx))
        done += s
    return np.sort(np.concatenate(out))


def _pval_left(null_sorted: np.ndarray, stat: float) -> float:
    return float((np.searchsorted(null_sorted, stat, side="right") + 1) / (null_sorted.size + 1))


def _crit_left(null_sorted: np.ndarray) -> dict:
    return {f"{int(q * 100)}%": float(np.quantile(null_sorted, q)) for q in (0.01, 0.05, 0.10)}


def _require_variation(y: np.ndarray) -> None:
    """Unit-root/stationarity statistics of a (numerically) constant series are rounding noise: refuse them."""
    if y.size and np.ptp(y) <= 1e-12 * np.max(np.abs(y)):
        raise ValueError("y is constant (zero variance relative to its scale); the test is undefined")


def adf(y, regression: str = "c", maxlag: int | None = None, autolag: str | None = "aic") -> UnitRootResult:
    """Augmented Dickey-Fuller test. H0: unit root. ``autolag`` in {"aic", "bic", "tstat", None (use maxlag)}."""
    y = np.asarray(y, float).ravel()
    if np.any(~np.isfinite(y)):
        raise ValueError("y must be finite")
    _require_variation(y)
    if regression not in ("n", "c", "ct"):
        raise ValueError("regression must be 'n', 'c' or 'ct'")
    n = y.size
    ntrend = {"n": 0, "c": 1, "ct": 2}[regression]
    if maxlag is None:
        maxlag = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
        maxlag = min(n // 2 - ntrend - 1, maxlag)
        if maxlag < 0:
            raise ValueError("sample too short")
    else:
        maxlag = int(maxlag)
        if maxlag < 0 or n - 1 - maxlag <= ntrend + 1 + maxlag:
            raise ValueError("maxlag is negative or too large for sample size")
    if autolag is None:
        lag = maxlag
    else:
        ics = []
        tlast = []
        if autolag in ("aic", "bic"):
            # one QR of the full design [det, y_{t-1}, dy_{t-1..t-maxlag}]: nested models are leading column blocks, so
            # the residual sum of squares of every lag choice is ||z||^2 - cumulative sum of (Q'z)^2
            Xf, z = _adf_design(y, maxlag, regression, maxlag)
            Xr = np.column_stack([Xf[:, 1 + maxlag :], Xf[:, : 1 + maxlag]])
            Q, _ = np.linalg.qr(Xr)
            cum = np.cumsum((Q.T @ z) ** 2)
            zz, m = float(z @ z), z.size
            for L in range(maxlag + 1):
                k = ntrend + 1 + L
                ssr = zz - float(cum[k - 1])
                ll = -0.5 * m * (math.log(2 * math.pi) + math.log(ssr / m) + 1.0)
                ics.append(-2 * ll + (2 * k if autolag == "aic" else k * math.log(m)))
        else:
            for L in range(maxlag + 1):
                X, z = _adf_design(y, L, regression, maxlag)
                beta, res, ssr, cov = _ols(X, z)
                tlast.append(beta[L] / math.sqrt(cov[L, L]) if L > 0 else np.nan)
        if autolag in ("aic", "bic"):
            lag = int(np.argmin(ics))
        elif autolag == "tstat":
            lag = 0
            for L in range(maxlag, 0, -1):  # general-to-specific
                if abs(tlast[L]) > 1.6448536269514722:
                    lag = L
                    break
        else:
            raise ValueError("autolag must be aic, bic, tstat or None")
    # re-estimate on the longest sample available for the chosen lag
    X, z = _adf_design(y, lag, regression, lag)
    beta, res, ssr, cov = _ols(X, z)
    stat = float(beta[0] / math.sqrt(cov[0, 0]))
    nobs = X.shape[0]
    null = _adf_null(regression, _bucket(nobs))
    crit = _crit_left(null)
    return UnitRootResult("ADF", stat, _pval_left(null, stat), crit, lag, nobs, regression, stat < crit["5%"], "unit root")


def _bartlett_lrv(u: np.ndarray, lags: int) -> tuple[float, float]:
    n = u.size
    g0 = float(u @ u) / n
    lrv = g0
    for j in range(1, lags + 1):
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * float(u[j:] @ u[:-j]) / n
    if lrv <= 0.0:
        raise ValueError("long-run variance estimate is non-positive")
    return g0, lrv


def _kpss_stat(x: np.ndarray, regression: str, lags: int) -> float:
    n = x.size
    D = _det_basis(n, regression)
    resid = x - D @ np.linalg.lstsq(D, x, rcond=None)[0]
    _, lrv = _bartlett_lrv(resid, lags)
    return float(np.sum(np.cumsum(resid) ** 2) / (n**2 * lrv))


@lru_cache(maxsize=64)
def _kpss_null(regression: str, nobs: int, lags: int, n_sim: int = N_SIM, seed: int = 54321) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([seed, nobs, lags, ord(regression[-1])]))
    D = _det_basis(nobs, regression)
    Q = np.linalg.qr(D)[0]
    out = []
    chunk = max(1, min(n_sim, 4_000_000 // nobs))
    done = 0
    while done < n_sim:
        s = min(chunk, n_sim - done)
        e = rng.standard_normal((s, nobs))
        u = e - (e @ Q) @ Q.T
        lrv = np.einsum("ij,ij->i", u, u) / nobs
        for j in range(1, lags + 1):
            lrv = lrv + 2.0 * (1.0 - j / (lags + 1.0)) * np.einsum("ij,ij->i", u[:, j:], u[:, :-j]) / nobs
        out.append(np.sum(np.cumsum(u, axis=1) ** 2, axis=1) / (nobs**2 * lrv))
        done += s
    return np.sort(np.concatenate(out))


def kpss(y, regression: str = "c", lags: int | None = None) -> UnitRootResult:
    """KPSS test. H0: (trend-)stationary. ``regression`` in {"c" (level), "ct" (trend)}; right-tailed."""
    y = np.asarray(y, float).ravel()
    if np.any(~np.isfinite(y)):
        raise ValueError("y must be finite")
    _require_variation(y)
    if regression not in ("c", "ct"):
        raise ValueError("regression must be 'c' or 'ct'")
    n = y.size
    L = int(math.ceil(12.0 * (n / 100.0) ** 0.25)) if lags is None else int(lags)
    stat = _kpss_stat(y, regression, L)
    # null law at the bucketed length with the lag rule scaled to the same ratio L/n^{1/4}
    nb = _bucket(n)
    Lb = min(L, nb - 2) if lags is not None else int(math.ceil(12.0 * (nb / 100.0) ** 0.25))
    null = _kpss_null(regression, nb, Lb)
    crit = {f"{int(q * 100)}%": float(np.quantile(null, 1 - q)) for q in (0.01, 0.05, 0.10)}
    p = float((np.sum(null >= stat) + 1) / (null.size + 1))
    return UnitRootResult("KPSS", stat, p, crit, L, n, regression, stat > crit["5%"], "stationary")


def pp(y, regression: str = "c", lags: int | None = None) -> UnitRootResult:
    """Phillips-Perron tau: Dickey-Fuller regression y_t on [det, y_{t-1}] corrected by a Bartlett long-run
    variance (default lag ``ceil(12 (T/100)^{1/4})`` unless given)."""
    y = np.asarray(y, float).ravel()
    if np.any(~np.isfinite(y)):
        raise ValueError("y must be finite")
    _require_variation(y)
    if regression not in ("n", "c", "ct"):
        raise ValueError("regression must be 'n', 'c' or 'ct'")
    n_all = y.size
    L = int(math.ceil(12.0 * (n_all / 100.0) ** 0.25)) if lags is None else int(lags)
    # regress y_t on y_{t-1} (+ det); statistic uses the centred level for numerical stability when a constant is present
    ycen = y - y.mean() if regression != "n" else y
    n = n_all - 1
    D = _det_basis(n, regression)
    X = np.column_stack([ycen[:-1], D]) if D.shape[1] else ycen[:-1, None]
    beta, res, ssr, cov = _ols(X, ycen[1:])
    k = X.shape[1]
    alpha, se = beta[0], math.sqrt(cov[0, 0])
    sigma2 = ssr / (n - k)
    g0, lam2 = _bartlett_lrv(res, L)
    stat = math.sqrt(g0 / lam2) * (alpha - 1.0) / se - 0.5 * (lam2 - g0) / math.sqrt(lam2) * (n * se / math.sqrt(sigma2))
    null = _adf_null(regression, _bucket(n))
    crit = _crit_left(null)
    return UnitRootResult("PP", float(stat), _pval_left(null, float(stat)), crit, L, n, regression, stat < crit["5%"], "unit root")
