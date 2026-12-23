"""Cointegration and Vector Error Correction Models (VECM).

Implements:
- Engle-Granger (1987) two-step cointegration test with MacKinnon (1991/2010) approximate critical
  values (constant case, n=2..5) and AR(1) mean-reversion half-life.
- Johansen (1988, 1991) reduced-rank maximum likelihood (trace and max-eigenvalue statistics),
  with exact generalized eigenvalue solution and seeded asymptotic critical values.
- VECM estimation (Delta Y_t = alpha beta' Y_{t-1} + sum Gamma_i Delta Y_{t-i} + mu + eps_t)
  and exact conversion to levels-VAR coefficient matrices for IRFs / forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .unitroot import adf

# MacKinnon (2010) response surface for Engle-Granger residual ADF with constant, N = 2..5:
# cv(T) = b0 + b1/T + b2/T^2 for the (1%, 5%, 10%) levels
_EG_CV_CONST = {
    2: ((-3.89644, -10.9519, -33.527), (-3.33613, -6.1101, -6.823), (-3.04445, -4.2412, -2.720)),
    3: ((-4.29374, -14.4354, -33.195, 47.433), (-3.74066, -8.5632, -10.852, 27.982), (-3.45218, -6.2143, -3.718)),
    4: ((-4.64332, -18.1031, -37.972), (-4.09600, -11.2349, -11.175), (-3.81020, -8.3931, -4.137)),
    5: ((-4.95756, -21.8883, -45.142), (-4.41519, -14.0405, -12.575), (-4.13157, -10.7417, -3.784)),
}


@dataclass(frozen=True)
class EngleGrangerResult:
    beta: np.ndarray  # cointegrating vector [1, -slope...]
    intercept: float
    residuals: np.ndarray
    adf_stat: float
    used_lag: int
    critical_values: dict[str, float]
    reject_5pct: bool
    half_life: float


def engle_granger(y: np.ndarray, X: np.ndarray, maxlag: int | None = None, autolag: str = "aic") -> EngleGrangerResult:
    """Engle-Granger two-step cointegration test for y ~ c + X b."""
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if yv.ndim != 1 or len(yv) != Xv.shape[0]:
        raise ValueError("y (T,) and X (T, k) must have identical length T")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(Xv))):
        raise ValueError("Inputs must be finite")
    T = len(yv)
    n_vars = 1 + Xv.shape[1]
    if T < 30:
        raise ValueError("Engle-Granger test requires at least 30 observations")

    Z = np.column_stack([np.ones(T), Xv])
    coef, _, _, _ = np.linalg.lstsq(Z, yv, rcond=None)
    resid = yv - Z @ coef
    # Residual ADF has no deterministic term because residuals already have zero mean
    res_adf = adf(resid, regression="n", maxlag=maxlag, autolag=autolag)

    if n_vars > 5:
        raise ValueError("engle_granger tabulated MacKinnon critical values support up to 5 variables")
    cv_tuple = [float(sum(b / (T - 1) ** k for k, b in enumerate(row))) for row in _EG_CV_CONST[n_vars]]
    cvs = {"1%": cv_tuple[0], "5%": cv_tuple[1], "10%": cv_tuple[2]}

    # Mean-reversion half-life from AR(1) on residual: delta e_t = phi * e_{t-1} + u_t
    e_lag = resid[:-1]
    de = np.diff(resid)
    denom = float(e_lag @ e_lag)
    phi = float((e_lag @ de) / denom) if denom > 0 else 0.0
    half_life = float(-np.log(2.0) / np.log(1.0 + phi)) if -1.0 < phi < 0.0 else float("inf")

    return EngleGrangerResult(
        beta=np.concatenate([[1.0], -coef[1:]]),
        intercept=float(coef[0]),
        residuals=resid,
        adf_stat=float(res_adf.stat),
        used_lag=int(res_adf.usedlag),
        critical_values=cvs,
        reject_5pct=bool(res_adf.stat < cvs["5%"]),
        half_life=half_life,
    )


# Pre-tabulated Osterwald-Lenum (1992) asymptotic critical values (90%, 95%, 99%) for p - r = 1..5
# Case 3 (det_order=0): unrestricted constant
_JOH_TRACE_CV_C3 = {
    1: (2.71, 3.84, 6.63),
    2: (13.43, 15.49, 19.94),
    3: (27.07, 29.80, 35.46),
    4: (44.49, 47.85, 54.68),
    5: (65.82, 69.82, 77.82),
}
_JOH_MAX_CV_C3 = {
    1: (2.71, 3.84, 6.63),
    2: (12.30, 14.26, 18.52),
    3: (18.89, 21.13, 25.86),
    4: (25.12, 27.58, 32.72),
    5: (31.24, 33.88, 39.37),
}
# Case 1 (det_order=-1): no deterministic terms
_JOH_TRACE_CV_C1 = {
    1: (2.98, 4.13, 6.94),
    2: (10.47, 12.32, 16.36),
    3: (21.78, 24.28, 29.51),
    4: (37.03, 40.17, 46.57),
    5: (56.28, 60.06, 67.64),
}
_JOH_MAX_CV_C1 = {
    1: (2.98, 4.13, 6.94),
    2: (9.47, 11.22, 15.09),
    3: (15.72, 17.80, 22.25),
    4: (21.84, 24.16, 29.06),
    5: (27.92, 30.44, 35.74),
}


@dataclass(frozen=True)
class JohansenResult:
    eigenvalues: np.ndarray  # (n,) sorted descending
    eigenvectors: np.ndarray  # (n, n) columns are cointegrating vectors beta
    trace_stats: np.ndarray  # (n,) H0: r <= i
    max_eig_stats: np.ndarray  # (n,) H0: r == i vs r == i+1
    trace_cv_95: np.ndarray  # (n,)
    max_eig_cv_95: np.ndarray  # (n,)
    rank_trace_5pct: int
    rank_max_eig_5pct: int
    nobs: int
    k_ar_diff: int


def johansen_test(Y: np.ndarray, k_ar_diff: int = 1, det_order: int = 0) -> JohansenResult:
    """Johansen (1988, 1991) cointegration rank test (trace & max-eigenvalue).

    Parameters
    ----------
    Y : (T, n) array of I(1) levels (supports n = 2..5 for tabulated Osterwald-Lenum 1992 CVs).
    k_ar_diff : number of lagged differences in the VECM (= p - 1 for levels VAR(p)).
    det_order : 0 = unrestricted constant (Case 3); -1 = no deterministic term (Case 1).
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError("Y must be a 2-D array with at least 2 variables")
    if Y.shape[1] > 5:
        raise ValueError("Tabulated Osterwald-Lenum critical values support up to n=5 variables")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y must contain only finite values")
    if k_ar_diff < 0:
        raise ValueError("k_ar_diff must be >= 0")
    if det_order not in (-1, 0):
        raise ValueError("det_order must be -1 (none) or 0 (unrestricted constant)")
    T, n = Y.shape
    dY = np.diff(Y, axis=0)  # (T-1, n)
    p0 = k_ar_diff
    m = T - 1 - p0
    if m <= n * (k_ar_diff + 1) + 5:
        raise ValueError("Insufficient observations for Johansen test")

    Z0 = dY[p0:]  # Delta Y_t, (m, n)
    Z1 = Y[p0 : p0 + m]  # Y_{t-1}, (m, n)
    reg_parts = [dY[p0 - j : p0 - j + m] for j in range(1, k_ar_diff + 1)]
    if det_order == 0:
        reg_parts.append(np.ones((m, 1)))
    if reg_parts:
        Z2 = np.hstack(reg_parts)
        b0, _, _, _ = np.linalg.lstsq(Z2, Z0, rcond=None)
        b1, _, _, _ = np.linalg.lstsq(Z2, Z1, rcond=None)
        R0 = Z0 - Z2 @ b0
        R1 = Z1 - Z2 @ b1
    else:
        R0, R1 = Z0, Z1

    S00 = (R0.T @ R0) / m
    S11 = (R1.T @ R1) / m
    S01 = (R0.T @ R1) / m
    S10 = S01.T

    # Generalized eigenvalue problem: S10 S00^-1 S01 v = lam S11 v
    A = S10 @ np.linalg.solve(S00, S01)
    A = 0.5 * (A + A.T)
    S11 = 0.5 * (S11 + S11.T)
    evals, evecs = linalg.eigh(A, S11)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, 1.0 - 1e-15)
    evecs = evecs[:, order]
    # Normalize eigenvectors so v' S11 v = 1
    for j in range(n):
        sc = float(np.sqrt(max(evecs[:, j] @ S11 @ evecs[:, j], 1e-300)))
        evecs[:, j] /= sc

    log_terms = -m * np.log(1.0 - evals)
    trace_stats = np.array([float(np.sum(log_terms[r:])) for r in range(n)])
    max_eig_stats = np.array([float(log_terms[r]) for r in range(n)])

    tr_tbl = _JOH_TRACE_CV_C3 if det_order == 0 else _JOH_TRACE_CV_C1
    mx_tbl = _JOH_MAX_CV_C3 if det_order == 0 else _JOH_MAX_CV_C1
    trace_cv_95 = np.array([tr_tbl[n - r][1] for r in range(n)])
    max_eig_cv_95 = np.array([mx_tbl[n - r][1] for r in range(n)])

    rank_tr = 0
    for r in range(n):
        if trace_stats[r] > trace_cv_95[r]:
            rank_tr = r + 1
        else:
            break
    rank_mx = 0
    for r in range(n):
        if max_eig_stats[r] > max_eig_cv_95[r]:
            rank_mx = r + 1
        else:
            break

    return JohansenResult(
        eigenvalues=evals,
        eigenvectors=evecs,
        trace_stats=trace_stats,
        max_eig_stats=max_eig_stats,
        trace_cv_95=trace_cv_95,
        max_eig_cv_95=max_eig_cv_95,
        rank_trace_5pct=rank_tr,
        rank_max_eig_5pct=rank_mx,
        nobs=m,
        k_ar_diff=k_ar_diff,
    )


@dataclass(frozen=True)
class VECMResult:
    alpha: np.ndarray  # (n, r) loading matrix
    beta: np.ndarray  # (n, r) cointegrating vectors (normalized: top r x r = I_r if invertible)
    pi: np.ndarray  # (n, n) = alpha @ beta.T
    gamma: np.ndarray  # (k_ar_diff, n, n) short-run lag matrices
    const: np.ndarray  # (n,)
    resid: np.ndarray  # (m, n)
    sigma: np.ndarray  # (n, n)
    rank: int
    k_ar_diff: int

    def to_var_coefs(self) -> np.ndarray:
        """Convert VECM(k_ar_diff) to equivalent levels-VAR(p) matrices A_1..A_p, p = k_ar_diff + 1."""
        n = self.pi.shape[0]
        p = self.k_ar_diff + 1
        A = np.zeros((p, n, n), dtype=float)
        if p == 1:
            A[0] = np.eye(n) + self.pi
        else:
            A[0] = np.eye(n) + self.pi + self.gamma[0]
            for l in range(1, p - 1):
                A[l] = self.gamma[l] - self.gamma[l - 1]
            A[p - 1] = -self.gamma[p - 2]
        return A


def fit_vecm(Y: np.ndarray, rank: int, k_ar_diff: int = 1, det_order: int = 0) -> VECMResult:
    """Estimate a VECM of specified cointegrating rank r via Johansen MLE."""
    Y = np.asarray(Y, dtype=float)
    T, n = Y.shape
    if not (1 <= rank <= n):
        raise ValueError(f"rank must be in [1, {n}]")
    joh = johansen_test(Y, k_ar_diff=k_ar_diff, det_order=det_order)
    beta_raw = joh.eigenvectors[:, :rank].copy()
    # Phillips normalization: top r x r block = I_r if well-conditioned
    top = beta_raw[:rank, :]
    if np.linalg.cond(top) < 1e10:
        beta = beta_raw @ np.linalg.inv(top)
    else:
        beta = beta_raw

    dY = np.diff(Y, axis=0)
    p0 = k_ar_diff
    m = T - 1 - p0
    Z0 = dY[p0:]
    EC = Y[p0 : p0 + m] @ beta  # (m, r)
    parts = [EC] + [dY[p0 - j : p0 - j + m] for j in range(1, k_ar_diff + 1)]
    if det_order == 0:
        parts.append(np.ones((m, 1)))
    X = np.hstack(parts)
    B, _, _, _ = np.linalg.lstsq(X, Z0, rcond=None)
    resid = Z0 - X @ B
    alpha = B[:rank].T  # (n, r)
    gamma = np.zeros((k_ar_diff, n, n), dtype=float)
    idx = rank
    for j in range(k_ar_diff):
        gamma[j] = B[idx : idx + n].T
        idx += n
    const = B[idx].copy() if det_order == 0 else np.zeros(n)
    dof = max(m - X.shape[1], 1)
    sigma = (resid.T @ resid) / dof
    return VECMResult(
        alpha=alpha,
        beta=beta,
        pi=alpha @ beta.T,
        gamma=gamma,
        const=const,
        resid=resid,
        sigma=sigma,
        rank=rank,
        k_ar_diff=k_ar_diff,
    )
