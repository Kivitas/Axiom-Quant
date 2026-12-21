"""Local projections (Jorda 2005) with Newey-West/HAC standard errors, plus a penalised-spline smooth LP.

For each horizon h and response variable i the regression
    y_{i,t+h} = a + beta_{h,i} * s_t + gamma' w_t + e_{t+h}
is run by OLS, where s_t is the impulse variable and w_t the controls (p lags of all variables; for the recursive
(Cholesky) scheme also the *contemporaneous* values of the variables ordered before the impulse variable).
The structural response to a one-standard-deviation shock is beta_{h,i} * sd, where sd is the residual standard deviation of
the impulse variable on its controls (identical, in population, to the Cholesky VAR response). Alternatively ``shock`` supplies
an observed (or externally identified) shock series, whose coefficient is read directly (unit = the shock series' unit).

Standard errors: Newey-West (Bartlett kernel) with bandwidth h+1 by default, because the h-step-ahead error is MA(h-1) by construction.
Known limits: LP estimates are consistent under weaker assumptions (no need for the VAR to be correctly specified) but at long
horizons are much noisier than VAR responses (bias-variance trade-off: VAR is efficient if correct, LP is robust but high variance);
HAC bands undercover in small samples (Kilian-Kim 2011; Herbst-Johannsen 2021 document downward bias of LP estimates in persistent data);
the effective sample shrinks by h observations. The smooth LP imposes smoothness across horizons through a ridge penalty on
second differences of B-spline coefficients (Barnichon-Brownlees 2019 style): it trades variance for a smoothness bias.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.interpolate import BSpline


def newey_west_se(X: np.ndarray, u: np.ndarray, lags: int, dof_correction: bool = False) -> np.ndarray:
    """HAC (Newey-West, Bartlett) standard errors of OLS coefficients.

    ``dof_correction=True`` applies the small-sample n/(n-k) factor (statsmodels ``use_correction=True``).
    """
    n, k = X.shape
    if lags < 0:
        raise ValueError("lags must be >= 0")
    max_lag = min(int(lags), n - 1)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, max_lag + 1):
        w = 1.0 - l / (max_lag + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(X.T @ X)
    scale = n / (n - k) if (dof_correction and n > k) else 1.0
    V = scale * XtX_inv @ S @ XtX_inv
    return np.sqrt(np.maximum(np.diag(V), 0.0))


def _controls(Y: np.ndarray, p: int, shock_var: int | None, contemporaneous: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (W, idx) with W (T-p, c) controls aligned with t = p..T-1 and the time indices idx."""
    if p < 1:
        raise ValueError("p must be >= 1")
    T, n = Y.shape
    cols = [np.ones((T - p, 1))]
    if contemporaneous and shock_var is not None and shock_var > 0:
        cols.append(Y[p:, :shock_var])
    for l in range(1, p + 1):
        cols.append(Y[p - l : T - l])
    return np.hstack(cols), np.arange(p, T)


def local_projection(
    Y: np.ndarray,
    shock_var: int | None,
    p: int,
    horizon: int,
    shock: np.ndarray | None = None,
    hac_lags: int | None = None,
    level: float = 0.68,
    cumulative: list[int] | None = None,
) -> dict:
    """Local projection IRF. Returns dict(irf (H+1, n), se (H+1, n), lo, hi, scale, nobs (H+1,)).

    ``shock_var``: column of Y that carries the impulse (recursive scheme; ordering = column order). ``shock``: alternative,
    an external shock series aligned with the rows of Y (then ``shock_var`` is ignored and no contemporaneous controls are used).
    ``cumulative``: variable indices whose *cumulated* response is wanted (dependent variable = y_{t+h} - y_{t-1}).
    """
    Y = np.asarray(Y, float)
    T, n = Y.shape
    ext = shock is not None
    W, idx = _controls(Y, p, None if ext else shock_var, True)
    if ext:
        sh = np.asarray(shock, float)
        if sh.ndim != 1 or len(sh) != T:
            raise ValueError(f"shock must be a 1-D array of length T={T}")
        if not np.all(np.isfinite(sh)):
            raise ValueError("shock must contain only finite values")
        s = sh[idx]
        sd = 1.0
        # control for lags of the shock too (standard for observed shocks): improves efficiency, harmless to consistency
        W = np.hstack([W, np.column_stack([sh[idx - l] for l in range(1, p + 1)])])
    else:
        s = Y[idx, shock_var]
        # scale: residual sd of the impulse variable given its controls (impact of a unit structural shock)
        c = np.linalg.lstsq(W, s, rcond=None)[0]
        r = s - W @ c
        dof = len(s) - W.shape[1]
        if dof <= 0:
            raise ValueError("sample too short for the number of controls")
        sd = float(np.sqrt(r @ r / dof))
    z = stats.norm.ppf(0.5 + level / 2)
    irf = np.zeros((horizon + 1, n))
    se = np.zeros((horizon + 1, n))
    nobs = np.zeros(horizon + 1, int)
    cum = set(cumulative or [])
    for h in range(horizon + 1):
        m = T - h - idx[0]  # usable t = p..T-1-h
        X = np.column_stack([s[:m], W[:m]])
        L = hac_lags if hac_lags is not None else h + 1
        nobs[h] = m
        for i in range(n):
            y = Y[idx[:m] + h, i] - (Y[idx[:m] - 1, i] if i in cum else 0.0)
            if (not ext) and h == 0 and shock_var is not None and i < shock_var:
                continue  # recursive scheme: zero impact on variables ordered before the impulse variable (assumed)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            u = y - X @ b
            irf[h, i] = b[0] * sd
            se[h, i] = newey_west_se(X, u, L)[0] * sd
    return {"irf": irf, "se": se, "lo": irf - z * se, "hi": irf + z * se, "scale": sd, "nobs": nobs}


# ---------------------------------------------------------------------------------------------- smooth LP
def _bspline_basis(horizon: int, n_basis: int, degree: int = 3) -> np.ndarray:
    """(H+1, n_basis) clamped B-spline design matrix on h = 0..H."""
    n_int = n_basis - degree - 1
    if n_int < 0:
        raise ValueError("n_basis must be >= degree+1")
    inner = np.linspace(0, horizon, n_int + 2)[1:-1]
    knots = np.concatenate([[0.0] * (degree + 1), inner, [float(horizon)] * (degree + 1)])
    h = np.arange(horizon + 1, dtype=float)
    return BSpline.design_matrix(h, knots, degree, extrapolate=False).toarray()


def _partial_out(Y, s, W, horizon):
    """Common-sample FWL residuals: ytilde (T', H+1, n), stilde (T',)."""
    T, n = Y.shape
    p0 = T - W.shape[0]
    m = W.shape[0] - horizon
    Wc = W[:m]
    M = np.eye(m) - Wc @ np.linalg.pinv(Wc)
    stl = M @ s[:m]
    yt = np.zeros((m, horizon + 1, n))
    for h in range(horizon + 1):
        yt[:, h, :] = M @ Y[p0 + h : p0 + h + m]
    return yt, stl


def _smooth_fit(yt, stl, B, lam, D, shock_var: int | None = None):
    m, H1, n = yt.shape
    sw = float(stl @ stl)
    A = sw * B.T @ B + lam * D.T @ D
    rhs = np.einsum("t,thn,hk->kn", stl, yt, B)
    theta = np.linalg.solve(A, rhs)
    # Recursive zero-impact constraint: clamped B-spline has B[0, 0] = 1, B[0, 1:] = 0,
    # so constraining theta[0, i] = 0 enforces irf[0, i] == 0 smoothly for i < shock_var.
    if shock_var is not None and shock_var > 0:
        k = B.shape[1]
        if k > 1:
            theta_c = np.linalg.solve(A[1:, 1:], rhs[1:, :shock_var])
            theta[0, :shock_var] = 0.0
            theta[1:, :shock_var] = theta_c
        else:
            theta[:, :shock_var] = 0.0
    out = B @ theta  # (H+1, n)
    if shock_var is not None and shock_var > 0:
        out[0, :shock_var] = 0.0
    return out


def smooth_local_projection(
    Y: np.ndarray,
    shock_var: int,
    p: int,
    horizon: int,
    lam: float = 1.0,
    n_basis: int = 6,
    n_boot: int = 0,
    block: int | None = None,
    level: float = 0.68,
    rng: np.random.Generator | None = None,
) -> dict:
    """Penalised B-spline LP on a common sample (the last ``horizon`` observations are dropped for every h).

    beta_h = sum_k theta_k B_k(h); minimise sum_{h,t} (ytilde_{t+h} - beta_h stilde_t)^2 + lam * ||D theta||^2 (second differences)
    after partialling out the controls (Frisch-Waugh) at every horizon. ``lam=0`` with n_basis = H+1 reproduces the common-sample LP.
    Enforces recursive zero impact ``irf[0, i] = 0`` for ``i < shock_var``.
    Bands (if n_boot > 0): moving-block bootstrap of the residualised rows (block default ~ horizon). Same recursive scaling as
    :func:`local_projection`.
    """
    Y = np.asarray(Y, float)
    W, idx = _controls(Y, p, shock_var, True)
    s = Y[idx, shock_var]
    c = np.linalg.lstsq(W, s, rcond=None)[0]
    r = s - W @ c
    dof = len(s) - W.shape[1]
    if dof <= 0:
        raise ValueError("sample too short for the number of controls")
    sd = float(np.sqrt(r @ r / dof))
    if W.shape[0] - horizon <= 0:
        raise ValueError("sample too short for the requested horizon and lag length")
    yt, stl = _partial_out(Y, s, W, horizon)
    B = _bspline_basis(horizon, n_basis)
    D = np.diff(np.eye(n_basis), n=2, axis=0)
    irf = _smooth_fit(yt, stl, B, lam, D, shock_var=shock_var) * sd
    out = {"irf": irf, "scale": sd, "lam": lam, "n_basis": n_basis}
    if n_boot:
        rng = rng or np.random.default_rng(0)
        m = len(stl)
        bl = block or max(2, horizon // 2)
        if m < bl:
            raise ValueError(f"common sample length ({m}) must be >= bootstrap block length ({bl})")
        nb = int(np.ceil(m / bl))
        draws = np.zeros((n_boot,) + irf.shape)
        for b in range(n_boot):
            st = rng.integers(0, m - bl + 1, size=nb)
            ii = np.concatenate([np.arange(a, a + bl) for a in st])[:m]
            draws[b] = _smooth_fit(yt[ii], stl[ii], B, lam, D, shock_var=shock_var) * sd
        a = (1 - level) / 2
        out["lo"], out["hi"] = np.quantile(draws, [a, 1 - a], axis=0)
    return out
