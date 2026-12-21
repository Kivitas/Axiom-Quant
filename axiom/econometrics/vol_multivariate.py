"""Multivariate & realized volatility models: Corsi (2009) HAR-RV and Engle (2002) DCC-GARCH(1,1).

Implements:
- Corsi (2009) Heterogeneous Autoregressive model of Realized Volatility (HAR-RV) with
  daily/weekly/monthly components, Newey-West HAC SEs, one-step forecast, and QLIKE loss.
- Engle (2002) Dynamic Conditional Correlation GARCH(1,1) (two-step QML reusing
  `axiom.econometrics.garch.fit_garch`), returning dynamic correlations R_t and covariances H_t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize

from .garch import fit_garch


def _nw_cov(X: np.ndarray, u: np.ndarray, lags: int) -> np.ndarray:
    T = X.shape[0]
    XtX_inv = np.linalg.pinv(X.T @ X)
    S = X * u[:, None]
    meat = S.T @ S
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = S[l:].T @ S[:-l]
        meat = meat + w * (G + G.T)
    cov = XtX_inv @ meat @ XtX_inv
    return 0.5 * (cov + cov.T)


# ---------------------------------------------------------------------------------------------- Corsi (2009) HAR-RV
@dataclass(frozen=True)
class HARRVResult:
    params: np.ndarray  # [c, beta_d, beta_w, beta_m]
    se: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r2: float
    qlike: float
    next_forecast: float
    nobs: int


def har_rv_fit(rv: np.ndarray, h: int = 1, hac_lags: int = 5, log_space: bool = False) -> HARRVResult:
    """Fit Corsi (2009) HAR-RV: RV_{t+h}^{(h)} = c + b_d RV_t + b_w RV_t^{(5)} + b_m RV_t^{(22)} + eps."""
    raw = np.asarray(rv, dtype=float)
    if raw.ndim != 1 or len(raw) < 30:
        raise ValueError("rv must be a 1-D series with at least 30 observations")
    if h < 1:
        raise ValueError("h must be >= 1")
    if np.any(raw < 0) or not np.all(np.isfinite(raw)):
        raise ValueError("rv must be finite and non-negative")
    y_src = np.log(np.maximum(raw, 1e-12)) if log_space else raw

    T = len(y_src)
    rows_X, rows_y = [], []
    for t in range(21, T - h):
        rv_d = y_src[t]
        rv_w = float(np.mean(y_src[t - 4 : t + 1]))
        rv_m = float(np.mean(y_src[t - 21 : t + 1]))
        rows_X.append([1.0, rv_d, rv_w, rv_m])
        rows_y.append(float(np.mean(y_src[t + 1 : t + 1 + h])))
    X = np.asarray(rows_X, dtype=float)
    y = np.asarray(rows_y, dtype=float)
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ b
    resid = y - fitted
    cov = _nw_cov(X, resid, max(hac_lags, h))
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_st = np.where(se > 0, b / np.where(se > 0, se, 1.0), np.nan)
    p_val = 2.0 * stats.t.sf(np.abs(t_st), df=max(len(y) - 4, 1))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / sst if sst > 0 else np.nan

    # QLIKE loss on variance scale (in log_space, exp(fitted) is the conditional median forecast)
    if log_space:
        yh = np.exp(np.clip(fitted, -30.0, 30.0))
        yt = np.exp(np.clip(y, -30.0, 30.0))
    else:
        yh = np.maximum(fitted, 1e-12)
        yt = np.maximum(y, 1e-12)
    qlike = float(np.mean(yt / yh - np.log(yt / yh) - 1.0))

    last = np.array([1.0, y_src[-1], np.mean(y_src[-5:]), np.mean(y_src[-22:])])
    fc = float(last @ b)
    if log_space:
        fc = float(np.exp(np.clip(fc, -30.0, 30.0)))
    return HARRVResult(
        params=b,
        se=se,
        t_stats=t_st,
        p_values=p_val,
        fitted=fitted,
        residuals=resid,
        r2=r2,
        qlike=qlike,
        next_forecast=fc,
        nobs=len(y),
    )


# ------------------------------------------------------------------------------------------- Engle (2002) DCC-GARCH
@dataclass(frozen=True)
class DCCGARCHResult:
    a: float
    b: float
    Qbar: np.ndarray  # (N, N) unconditional correlation of standardized residuals
    cond_vol: np.ndarray  # (T, N) univariate GARCH conditional std devs
    corr_t: np.ndarray  # (T, N, N) dynamic conditional correlation matrices R_t
    cov_t: np.ndarray  # (T, N, N) dynamic conditional covariance matrices H_t
    loglik: float  # DCC correlation stage quasi-log-likelihood
    success: bool


def _dcc_filter(z: np.ndarray, Qbar: np.ndarray, a: float, b: float) -> tuple[np.ndarray, float]:
    T, N = z.shape
    Q = Qbar.copy()
    R_t = np.empty((T, N, N), dtype=float)
    ll = 0.0
    c = 1.0 - a - b
    for t in range(T):
        d = np.sqrt(np.maximum(np.diag(Q), 1e-12))
        R = Q / np.outer(d, d)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
        R_t[t] = R
        sign, logdet = np.linalg.slogdet(R)
        if sign <= 0 or not np.isfinite(logdet):
            return R_t, -1e18
        zt = z[t]
        quad = float(zt @ np.linalg.solve(R, zt))
        ll -= 0.5 * (logdet + quad)
        Q = c * Qbar + a * np.outer(zt, zt) + b * Q
    return R_t, float(ll)


def dcc_garch_fit(returns: np.ndarray, demean: bool = True) -> DCCGARCHResult:
    """Two-step QML estimation of Engle (2002) DCC(1,1)-GARCH(1,1)."""
    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2 or R.shape[0] < 50:
        raise ValueError("returns must be a 2-D array (T >= 50, N >= 2)")
    if not np.all(np.isfinite(R)):
        raise ValueError("returns must contain only finite values")

    T, N = R.shape
    Rc = R - R.mean(axis=0, keepdims=True) if demean else R.copy()

    # Step 1: univariate GARCH(1,1) fits
    vol = np.empty((T, N), dtype=float)
    z = np.empty((T, N), dtype=float)
    for j in range(N):
        fit = fit_garch(Rc[:, j], kind="garch", dist="normal", compute_se=False)
        h = np.maximum(fit.sigma2, 1e-12)
        vol[:, j] = np.sqrt(h)
        mu_j = float(fit.params.get("mu", 0.0))
        z[:, j] = (fit.y - mu_j) / vol[:, j]

    if np.any(np.std(z, axis=0) <= 1e-12):
        raise ValueError("Standardized residual column has zero variance; cannot estimate DCC correlation")
    Qbar = np.corrcoef(z, rowvar=False)
    Qbar = 0.5 * (Qbar + Qbar.T)
    np.fill_diagonal(Qbar, 1.0)
    if not np.all(np.isfinite(Qbar)):
        raise ValueError("Unconditional correlation matrix Qbar contains non-finite values")

    # Step 2: maximize DCC quasi-log-likelihood over a >= 0, b >= 0, a + b < 1
    def nll(theta):
        a, b = float(theta[0]), float(theta[1])
        if a < 0.0 or b < 0.0 or a + b >= 0.999:
            return 1e18
        _, ll = _dcc_filter(z, Qbar, a, b)
        return -ll

    best = None
    for init in [(0.02, 0.95), (0.05, 0.90), (0.01, 0.85)]:
        res = minimize(nll, np.array(init), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-5, "fatol": 1e-5})
        if best is None or res.fun < best.fun:
            best = res
    a_hat = float(max(best.x[0], 0.0))
    b_hat = float(max(best.x[1], 0.0))
    if a_hat + b_hat >= 0.999:
        sc = 0.998 / (a_hat + b_hat)
        a_hat *= sc
        b_hat *= sc

    R_t, ll = _dcc_filter(z, Qbar, a_hat, b_hat)
    H_t = np.empty((T, N, N), dtype=float)
    for t in range(T):
        D = vol[t]
        H_t[t] = R_t[t] * np.outer(D, D)

    return DCCGARCHResult(
        a=a_hat,
        b=b_hat,
        Qbar=Qbar,
        cond_vol=vol,
        corr_t=R_t,
        cov_t=H_t,
        loglik=ll,
        success=bool(best.success and np.isfinite(ll)),
    )
