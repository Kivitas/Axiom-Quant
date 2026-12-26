"""Multivariate & realized volatility models: Corsi (2009) HAR-RV and Engle (2002) DCC-GARCH(1,1).

Implements:
- Corsi (2009) Heterogeneous Autoregressive model of Realized Volatility (HAR-RV) with
  daily/weekly/monthly components, Newey-West HAC SEs, one-step forecast, and QLIKE loss.
- Engle (2002) Dynamic Conditional Correlation GARCH(1,1) (two-step QML reusing
  `axiom.econometrics.garch.fit_garch`), returning dynamic correlations R_t and covariances H_t.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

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
    """Fit Corsi (2009) HAR-RV: RV_{t+h}^{(h)} = c + b_d RV_t + b_w RV_t^{(5)} + b_m RV_t^{(22)} + eps.

    With ``log_space=True`` regressors are averages of ln RV, the target is ln of the h-period average RV, and
    ``next_forecast`` (and the QLIKE forecast) use Duan (1983) smearing, exp(x'b) * mean(exp(resid)), so they estimate the
    conditional mean of RV rather than its median.  ``fitted``/``residuals`` stay in log space.  RV must then be strictly positive.
    """
    raw = np.asarray(rv, dtype=float)
    if raw.ndim != 1 or len(raw) < 30:
        raise ValueError("rv must be a 1-D series with at least 30 observations")
    if h < 1:
        raise ValueError("h must be >= 1")
    if np.any(raw < 0) or not np.all(np.isfinite(raw)):
        raise ValueError("rv must be finite and non-negative")
    if log_space and np.any(raw <= 0):
        raise ValueError(f"log_space=True needs strictly positive RV ({int(np.sum(raw <= 0))} zero values); use log_space=False")
    y_src = np.log(raw) if log_space else raw

    T = len(y_src)
    rows_X, rows_y = [], []
    for t in range(21, T - h):
        rv_d = y_src[t]
        rv_w = float(np.mean(y_src[t - 4 : t + 1]))
        rv_m = float(np.mean(y_src[t - 21 : t + 1]))
        rows_X.append([1.0, rv_d, rv_w, rv_m])
        ahead = float(np.mean(raw[t + 1 : t + 1 + h]))
        rows_y.append(float(np.log(ahead)) if log_space else ahead)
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

    # QLIKE loss on variance scale
    smear = float(np.mean(np.exp(resid))) if log_space else 1.0
    if log_space:
        yh = smear * np.exp(np.clip(fitted, -30.0, 30.0))
        yt = np.exp(np.clip(y, -30.0, 30.0))
    else:
        yh = np.maximum(fitted, 1e-12)
        yt = np.maximum(y, 1e-12)
    qlike = float(np.mean(yt / yh - np.log(yt / yh) - 1.0))

    last = np.array([1.0, y_src[-1], np.mean(y_src[-5:]), np.mean(y_src[-22:])])
    fc = float(last @ b)
    if log_space:
        fc = smear * float(np.exp(np.clip(fc, -30.0, 30.0)))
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


def _fit_garch_zero_mean(e: np.ndarray) -> np.ndarray:
    """QML GARCH(1,1) conditional variances with mean fixed at zero (used when demean=False)."""
    from .garch import _loglik_t, backcast, conditional_variance

    var = float(np.var(e))
    if var <= 0.0:
        raise ValueError("return column must have positive variance")
    e = e / math.sqrt(var)  # optimise in unit-free form; the variances are scaled back on return
    scale, var = var, 1.0
    n = e.size
    bc = backcast(e)
    _ = bc  # conditional_variance uses backcast(e) internally

    def nll(th):
        omega, alpha, beta = float(th[0]), float(th[1]), float(th[2])
        if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or alpha + beta >= 0.9999:
            return 1e12
        s2 = conditional_variance("garch", {"mu": 0.0, "omega": omega, "alpha": alpha, "beta": beta}, e)
        if not np.all(np.isfinite(s2)) or np.any(s2 <= 0.0):
            return 1e12
        return -float(np.sum(_loglik_t(e, s2, "normal", None))) / n

    bnd = [(1e-10 * var, 100.0 * var), (0.0, 1.0), (0.0, 0.9999)]
    cons = [{"type": "ineq", "fun": lambda x: 0.9999 - x[1] - x[2]}]
    best = None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]:
        s0 = np.array([var * (1.0 - a0 - b0), a0, b0])
        r = minimize(nll, s0, method="SLSQP", bounds=bnd, constraints=cons, options={"maxiter": 250, "ftol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    om, al, be = (float(v) for v in best.x)
    return np.maximum(conditional_variance("garch", {"mu": 0.0, "omega": om, "alpha": al, "beta": be}, e), 1e-12) * scale


def _cdcc_qbar(z: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Aielli (2013) cDCC diagonal variance recursion and consistent correlation target Qbar*."""
    T, N = z.shape
    c = 1.0 - a - b
    q_diag = np.ones((T, N), dtype=float)
    for t in range(1, T):
        q_diag[t] = c + a * q_diag[t - 1] * (z[t - 1] ** 2) + b * q_diag[t - 1]
    q_diag = np.maximum(q_diag, 1e-12)
    z_star = np.sqrt(q_diag) * z
    # Consistent estimator of Qbar* = E[z*_t z*_t'], normalized to unit diagonal
    S_star = (z_star.T @ z_star) / T
    d = np.sqrt(np.maximum(np.diag(S_star), 1e-12))
    Qbar_star = S_star / np.outer(d, d)
    Qbar_star = 0.5 * (Qbar_star + Qbar_star.T)
    np.fill_diagonal(Qbar_star, 1.0)
    return Qbar_star, q_diag


def _dcc_filter(
    z: np.ndarray, Qbar: np.ndarray, a: float, b: float, consistent: bool = False
) -> tuple[np.ndarray, float, np.ndarray]:
    """Q recursion, correlations and the correlation log-likelihood, computed for all t at once (same arithmetic per
    element and the same LAPACK routines per matrix as a loop over t).  If some R_t is not positive definite the
    likelihood is -1e18."""
    T, N = z.shape
    c = 1.0 - a - b
    if consistent:
        Q_target, _ = _cdcc_qbar(z, a, b)
        # cDCC rescales z_t by sqrt(diag Q_t), so the diagonal recursion is run first (scalar, one series at a time)
        z_eff = np.empty((T, N))
        base = (c * Q_target).diagonal().tolist()
        for i in range(N):
            q, out = float(Q_target[i, i]), []
            for zi in z[:, i].tolist():
                e = math.sqrt(max(q, 1e-12)) * zi
                out.append(e)
                q = base[i] + a * (e * e) + b * q
            z_eff[:, i] = out
    else:
        Q_target = Qbar
        z_eff = z
    # Q_t = (c Qbar + a z_{t-1} z_{t-1}') + b Q_{t-1}, a linear filter in t
    u = np.empty((T, N, N))
    u[0] = Q_target
    u[1:] = c * Q_target + a * (z_eff[:-1, :, None] * z_eff[:-1, None, :])
    Q = lfilter([1.0], [1.0, -b], u, axis=0)
    d = np.sqrt(np.maximum(np.diagonal(Q, axis1=1, axis2=2), 1e-12))
    R_t = Q / (d[:, :, None] * d[:, None, :])
    R_t = 0.5 * (R_t + R_t.transpose(0, 2, 1))
    R_t[:, np.arange(N), np.arange(N)] = 1.0
    sign, logdet = np.linalg.slogdet(R_t)
    if np.any(sign <= 0) or not np.all(np.isfinite(logdet)):
        return R_t, -1e18, Q_target
    x = np.linalg.solve(R_t, z[:, :, None])
    quad = (z[:, None, :] @ x)[:, 0, 0]
    ll = np.cumsum(-0.5 * (logdet + quad))[-1]  # sequential sum, in time order
    return R_t, float(ll), Q_target


def dcc_garch_fit(returns: np.ndarray, demean: bool = True, consistent: bool = False) -> DCCGARCHResult:
    """Two-step QML estimation of Engle (2002) DCC(1,1)-GARCH(1,1) or Aielli (2013) cDCC."""
    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[1] < 2 or R.shape[0] < 100:
        raise ValueError("returns must be a 2-D array (T >= 100, N >= 2)")
    if not np.all(np.isfinite(R)):
        raise ValueError("returns must contain only finite values")

    T, N = R.shape
    Rc = R - R.mean(axis=0, keepdims=True) if demean else R.copy()

    # Step 1: univariate GARCH(1,1) fits
    vol = np.empty((T, N), dtype=float)
    z = np.empty((T, N), dtype=float)
    for j in range(N):
        if demean:
            fit = fit_garch(Rc[:, j], kind="garch", dist="normal", compute_se=False)
            h = np.maximum(fit.sigma2, 1e-12)
            vol[:, j] = np.sqrt(h)
            mu_j = float(fit.params.get("mu", 0.0))
            z[:, j] = (fit.y - mu_j) / vol[:, j]
        else:
            h = _fit_garch_zero_mean(Rc[:, j])
            vol[:, j] = np.sqrt(h)
            z[:, j] = Rc[:, j] / vol[:, j]

    if np.any(np.std(z, axis=0) <= 1e-12):
        raise ValueError("Standardized residual column has zero variance; cannot estimate DCC correlation")
    Qbar = np.corrcoef(z, rowvar=False)
    Qbar = 0.5 * (Qbar + Qbar.T)
    np.fill_diagonal(Qbar, 1.0)
    if not np.all(np.isfinite(Qbar)):
        raise ValueError("Unconditional correlation matrix Qbar contains non-finite values")

    # Step 2: maximize DCC / cDCC quasi-log-likelihood over a >= 0, b >= 0, a + b < 1
    def nll(theta):
        a, b = float(theta[0]), float(theta[1])
        if a < 0.0 or b < 0.0 or a + b >= 0.999:
            return 1e18
        _, ll, _ = _dcc_filter(z, Qbar, a, b, consistent=consistent)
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

    R_t, ll, Q_target = _dcc_filter(z, Qbar, a_hat, b_hat, consistent=consistent)
    H_t = R_t * (vol[:, :, None] * vol[:, None, :])

    return DCCGARCHResult(
        a=a_hat,
        b=b_hat,
        Qbar=Q_target,
        cond_vol=vol,
        corr_t=R_t,
        cov_t=H_t,
        loglik=ll,
        success=bool(best.success and np.isfinite(ll)),
    )
