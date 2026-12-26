"""Instrumental Variables (2SLS), efficient linear GMM, and specification diagnostics.

Implements:
- Two-Stage Least Squares (2SLS) with classical, White HC1, and Newey-West HAC covariance.
- Two-step and iterated efficient linear GMM with optimal weighting matrix (White / Newey-West).
- First-stage partial F statistic (single endogenous regressor) & Cragg-Donald minimum eigenvalue.
- Hansen (1982) J-test of overidentifying restrictions.
- Durbin-Wu-Hausman (control-function) test of endogeneity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _meat_matrix(Z: np.ndarray, u: np.ndarray, cov_type: str, hac_lags: int) -> np.ndarray:
    """Compute S = (1/n) Var(sum Z_i u_i) for 'homoskedastic', 'hc1', or 'hac'."""
    n, l = Z.shape
    if cov_type == "homoskedastic":
        return float(np.mean(u**2)) * (Z.T @ Z) / n
    Zu = Z * u[:, None]
    S = (Zu.T @ Zu) / n
    if cov_type == "hc1":
        return S
    if cov_type == "hac":
        for lag in range(1, min(hac_lags, n - 1) + 1):
            w = 1.0 - lag / (hac_lags + 1.0)
            G = (Zu[lag:].T @ Zu[:-lag]) / n
            S = S + w * (G + G.T)
        return 0.5 * (S + S.T)
    raise ValueError(f"Unknown cov_type {cov_type!r}")


@dataclass(frozen=True)
class IVResult:
    params: np.ndarray  # (k,)
    se: np.ndarray  # (k,)
    t_stats: np.ndarray  # (k,)
    p_values: np.ndarray  # (k,)
    cov: np.ndarray  # (k, k)
    residuals: np.ndarray  # (n,)
    nobs: int
    method: str
    hansen_j: float | None
    hansen_df: int
    hansen_p: float | None
    first_stage_f: float | None
    dwh_stat: float | None
    dwh_p: float | None


def _diagnostics(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    endog_idx: list[int] | None,
    cov_type: str = "homoskedastic",
    hac_lags: int = 0,
    robust_dwh: bool = False,
) -> tuple[float | None, float | None, float | None]:
    """Return (first_stage_f, dwh_stat, dwh_p) via control-function regression or Wooldridge robust test."""
    if not endog_idx:
        return None, None, None
    n, k = X.shape
    l = Z.shape[1]
    e_cols = list(endog_idx)
    if len(set(e_cols)) != len(e_cols) or any(c < 0 or c >= k for c in e_cols):
        raise ValueError(f"endog_idx must contain unique indices in [0, {k - 1}]")
    x_exog_cols = [j for j in range(k) if j not in e_cols]
    X_exog = X[:, x_exog_cols]
    X_endog = X[:, e_cols]

    # Excluded instruments = columns of Z orthogonal to X_exog
    if X_exog.shape[1] > 0:
        b_zx, _, _, _ = np.linalg.lstsq(X_exog, Z, rcond=None)
        Z_excl = Z - X_exog @ b_zx
    else:
        Z_excl = Z
    q = max(l - X_exog.shape[1], 0)

    # First-stage partial F (single endogenous regressor) or Cragg-Donald min eigenvalue (multiple)
    fs_f: float | None = None
    if q > 0 and n > l:
        b_full, _, _, _ = np.linalg.lstsq(Z, X_endog, rcond=None)
        V = X_endog - Z @ b_full
        if len(e_cols) == 1:
            if X_exog.shape[1] > 0:
                b_rest, _, _, _ = np.linalg.lstsq(X_exog, X_endog, rcond=None)
                Vr = X_endog - X_exog @ b_rest
            else:
                Vr = X_endog
            rss_u = float(np.sum(V**2))
            rss_r = float(np.sum(Vr**2))
            fs_f = ((rss_r - rss_u) / q) / (rss_u / (n - l)) if rss_u > 0 else float("inf")
        else:
            # Cragg-Donald minimum eigenvalue statistic without forming (n, n) projection matrix
            Sigma_vv = (V.T @ V) / (n - l)
            ZX_e = Z_excl.T @ X_endog
            G = (ZX_e.T @ (np.linalg.pinv(Z_excl.T @ Z_excl) @ ZX_e)) / q
            evals = np.linalg.eigvals(np.linalg.pinv(Sigma_vv) @ G)
            fs_f = float(np.min(np.real(evals)))
    else:
        b_full, _, _, _ = np.linalg.lstsq(Z, X_endog, rcond=None)
        V = X_endog - Z @ b_full

    # Endogeneity test: classical Durbin-Wu-Hausman control-function Wald test,
    # or Wooldridge (1995) HC1/HAC-robust regression-based Wald test when robust_dwh=True.
    m_e = len(e_cols)
    if n > k + m_e + 1:
        X_cf = np.column_stack([X, V])
        b_cf, _, _, _ = np.linalg.lstsq(X_cf, y, rcond=None)
        u_cf = y - X_cf @ b_cf
        if robust_dwh and cov_type in ("hc1", "hac"):
            A_cf = np.linalg.pinv(X_cf.T @ X_cf)
            S_cf = _meat_matrix(X_cf, u_cf, cov_type, hac_lags)
            scale_cf = n / (n - k - m_e)
            cov_cf = scale_cf * A_cf @ (n * S_cf) @ A_cf
        else:
            s2 = float(np.sum(u_cf**2)) / (n - k - m_e)
            cov_cf = s2 * np.linalg.pinv(X_cf.T @ X_cf)
        bv = b_cf[k:]
        cv = 0.5 * (cov_cf[k:, k:] + cov_cf[k:, k:].T)
        dwh = float(bv @ np.linalg.pinv(cv) @ bv)
        dwh_p = float(stats.chi2.sf(dwh, df=m_e))
    else:
        dwh, dwh_p = None, None
    return fs_f, dwh, dwh_p


def _dS_dbeta_col(Z: np.ndarray, Xj: np.ndarray, u: np.ndarray, cov_type: str, hac_lags: int) -> np.ndarray:
    """Compute partial derivative dS(beta)/dbeta_j evaluated at residual u = y - X beta."""
    n = Z.shape[0]
    if cov_type == "homoskedastic":
        c = -2.0 * float(np.dot(u, Xj)) / n
        return c * (Z.T @ Z) / n
    # Diagonal (lag 0) term: -(2/n) sum_i u_i X_{ij} Z_i Z_i'
    dS = -2.0 * ((Z * (u * Xj)[:, None]).T @ Z) / n
    if cov_type == "hc1":
        return 0.5 * (dS + dS.T)
    if cov_type == "hac":
        Zu = Z * u[:, None]
        ZXj = Z * Xj[:, None]
        for lag in range(1, min(hac_lags, n - 1) + 1):
            w = 1.0 - lag / (hac_lags + 1.0)
            # d/dbeta_j (Zu_t Zu_{t-l}' + Zu_{t-l} Zu_t') = -(ZXj_t Zu_{t-l}' + Zu_t ZXj_{t-l}' + ZXj_{t-l} Zu_t' + Zu_{t-l} ZXj_t')
            dG = -(ZXj[lag:].T @ Zu[:-lag] + Zu[lag:].T @ ZXj[:-lag]) / n
            dS = dS + w * (dG + dG.T)
        return 0.5 * (dS + dS.T)
    raise ValueError(f"Unknown cov_type {cov_type!r}")


def iv_2sls(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    cov_type: str = "hc1",
    hac_lags: int = 0,
    endog_idx: list[int] | None = None,
    robust_dwh: bool = False,
) -> IVResult:
    """Two-Stage Least Squares with classical, White HC1, or Newey-West HAC SEs.

    Includes the finite-sample ``n / (n - k)`` DoF adjustment for ``'homoskedastic'`` and
    ``'hc1'`` covariance estimators and verifies full column rank of the first-stage fitted
    design ``Xhat``. When ``robust_dwh=True`` and ``cov_type`` is ``'hc1'`` or ``'hac'``,
    the reported endogeneity test uses Wooldridge's (1995) robust score/control-function Wald
    test instead of the homoskedastic Durbin-Wu-Hausman test.
    """
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    Zv = np.asarray(Z, dtype=float)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if Zv.ndim == 1:
        Zv = Zv[:, None]
    n, k = Xv.shape
    l = Zv.shape[1]
    if len(yv) != n or Zv.shape[0] != n:
        raise ValueError("y, X, and Z must have the same number of rows")
    if l < k:
        raise ValueError(f"Underidentified: l={l} instruments < k={k} regressors")
    if n <= k:
        raise ValueError(f"Insufficient observations: n={n} <= k={k}")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(Xv)) and np.all(np.isfinite(Zv))):
        raise ValueError("Inputs must be finite")

    # Stage 1 projection P_Z X
    B1, _, _, _ = np.linalg.lstsq(Zv, Xv, rcond=None)
    Xhat = Zv @ B1
    if np.linalg.matrix_rank(Xhat) < k:
        raise ValueError("First-stage fitted matrix Xhat is rank-deficient (collinear or irrelevant instruments)")
    beta, _, _, _ = np.linalg.lstsq(Xhat, yv, rcond=None)
    u = yv - Xv @ beta

    # Covariance: V = (Xhat' Xhat)^-1 (Xhat' Omega Xhat) (Xhat' Xhat)^-1
    A_inv = np.linalg.pinv(Xhat.T @ Xhat)
    S = _meat_matrix(Zv, u, cov_type, hac_lags)
    scale = n / (n - k) if cov_type in ("homoskedastic", "hc1") else 1.0
    # Xhat = Z B1 => Xhat' Omega Xhat = n * B1' S B1
    cov = scale * A_inv @ (n * B1.T @ S @ B1) @ A_inv
    cov = 0.5 * (cov + cov.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stats = np.where(se > 0, beta / np.where(se > 0, se, 1.0), np.nan)
    p_vals = 2.0 * stats.norm.sf(np.abs(t_stats))

    # Sargan J at the 2SLS estimate.  Under HC1/HAC, n g'S^-1 g is chi2 only at the efficient estimate, so J is
    # evaluated at the two-step GMM estimate with weight S^-1 (Hansen 1982); the coefficients stay 2SLS.
    df_j = l - k
    if df_j > 0:
        u_j = u
        if cov_type != "homoskedastic":
            ZX, S_inv = Zv.T @ Xv, np.linalg.pinv(S)
            u_j = yv - Xv @ (np.linalg.pinv(ZX.T @ S_inv @ ZX) @ (ZX.T @ S_inv @ (Zv.T @ yv)))
        g = (Zv.T @ u_j) / n
        j_stat = float(n * g @ np.linalg.pinv(S) @ g)
        j_p = float(stats.chi2.sf(j_stat, df=df_j))
    else:
        j_stat, j_p = None, None

    fs_f, dwh, dwh_p = _diagnostics(yv, Xv, Zv, endog_idx, cov_type=cov_type, hac_lags=hac_lags, robust_dwh=robust_dwh)
    return IVResult(
        params=beta,
        se=se,
        t_stats=t_stats,
        p_values=p_vals,
        cov=cov,
        residuals=u,
        nobs=n,
        method="2SLS",
        hansen_j=j_stat,
        hansen_df=df_j,
        hansen_p=j_p,
        first_stage_f=fs_f,
        dwh_stat=dwh,
        dwh_p=dwh_p,
    )


def linear_gmm(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    cov_type: str = "hc1",
    hac_lags: int = 0,
    max_iter: int = 2,
    tol: float = 1e-10,
    endog_idx: list[int] | None = None,
    windmeijer: bool = True,
    robust_dwh: bool = False,
) -> IVResult:
    """Two-step (max_iter=2) or iterated linear GMM with optimal weighting matrix W = S^-1.

    For two-step GMM (``max_iter == 2``) with ``windmeijer=True``, applies the Windmeijer (2005)
    finite-sample covariance correction accounting for estimation noise in the first-step
    optimal weighting matrix.
    """
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    Zv = np.asarray(Z, dtype=float)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if Zv.ndim == 1:
        Zv = Zv[:, None]
    n, k = Xv.shape
    l = Zv.shape[1]
    if len(yv) != n or Zv.shape[0] != n:
        raise ValueError("y, X, and Z must have the same number of rows")
    if l < k:
        raise ValueError(f"Underidentified: l={l} instruments < k={k} regressors")
    if n <= k:
        raise ValueError(f"Insufficient observations: n={n} <= k={k}")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(Xv)) and np.all(np.isfinite(Zv))):
        raise ValueError("Inputs must be finite")
    if max_iter < 2:
        raise ValueError("max_iter must be >= 2 (use iv_2sls for single-step)")

    # Initial consistent estimate: 2SLS (W = (Z'Z / n)^-1)
    W0 = np.linalg.pinv((Zv.T @ Zv) / n)
    ZX = (Zv.T @ Xv) / n
    Zy = (Zv.T @ yv) / n
    H0_inv = np.linalg.pinv(ZX.T @ W0 @ ZX)
    A0 = H0_inv @ ZX.T @ W0
    beta_1 = A0 @ Zy
    beta = beta_1.copy()
    S_prev = _meat_matrix(Zv, yv - Xv @ beta, cov_type, hac_lags)
    W_prev = np.linalg.pinv(S_prev)

    for _ in range(max_iter - 1):
        u = yv - Xv @ beta
        S_prev = _meat_matrix(Zv, u, cov_type, hac_lags)
        W_prev = np.linalg.pinv(S_prev)
        beta_new = np.linalg.pinv(ZX.T @ W_prev @ ZX) @ (ZX.T @ W_prev @ Zy)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    u = yv - Xv @ beta
    g_fin = (Zv.T @ u) / n
    S_fin = _meat_matrix(Zv, u, cov_type, hac_lags)
    W_fin = np.linalg.pinv(S_fin)

    if windmeijer and max_iter == 2 and l > k:
        # Windmeijer (2005) finite-sample covariance correction for two-step linear GMM:
        #   V_wc = V_2 + C V_2 + V_2 C' + C V_1 C'
        # where C_{.,j} = d beta_2 / d beta_{1,j} = -(ZX' W1 ZX)^-1 ZX' W1 (dS/dbeta_j) W1 g_2.
        u1 = yv - Xv @ beta_1
        H1_inv = np.linalg.pinv(ZX.T @ W_prev @ ZX)
        V2 = H1_inv / n
        V1 = (A0 @ S_prev @ A0.T) / n
        wg = W_prev @ g_fin
        M1 = H1_inv @ ZX.T @ W_prev
        C = np.zeros((k, k), dtype=float)
        for j in range(k):
            dSj = _dS_dbeta_col(Zv, Xv[:, j], u1, cov_type, hac_lags)
            C[:, j] = -M1 @ (dSj @ wg)
        cov = V2 + C @ V2 + V2 @ C.T + C @ V1 @ C.T
    else:
        cov = np.linalg.pinv(ZX.T @ W_fin @ ZX) / n
    cov = 0.5 * (cov + cov.T)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stats = np.where(se > 0, beta / np.where(se > 0, se, 1.0), np.nan)
    p_vals = 2.0 * stats.norm.sf(np.abs(t_stats))

    df_j = l - k
    if df_j > 0:
        j_stat = float(n * g_fin @ W_fin @ g_fin)
        j_p = float(stats.chi2.sf(j_stat, df=df_j))
    else:
        j_stat, j_p = None, None

    fs_f, dwh, dwh_p = _diagnostics(yv, Xv, Zv, endog_idx, cov_type=cov_type, hac_lags=hac_lags, robust_dwh=robust_dwh)
    return IVResult(
        params=beta,
        se=se,
        t_stats=t_stats,
        p_values=p_vals,
        cov=cov,
        residuals=u,
        nobs=n,
        method=f"GMM(iter={max_iter})",
        hansen_j=j_stat,
        hansen_df=df_j,
        hansen_p=j_p,
        first_stage_f=fs_f,
        dwh_stat=dwh,
        dwh_p=dwh_p,
    )
