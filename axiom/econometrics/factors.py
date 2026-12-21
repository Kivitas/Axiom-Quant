"""Empirical asset pricing: factor time-series regressions, GRS F-test, and Fama-MacBeth (with Shanken).

Implements:
- Time-series excess-return factor regressions (CAPM, FF3, FF5, custom factors) with OLS and
  Newey-West HAC standard errors.
- Gibbons, Ross & Shanken (1989) exact finite-sample F-test (and asymptotic chi-square Wald test)
  for the joint restriction H0: alpha_1 = ... = alpha_N = 0.
- Fama & MacBeth (1973) two-pass cross-sectional regression with Newey-West SEs and
  Shanken (1992) errors-in-variables correction factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def _newey_west_cov_mean(x: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (1987) Bartlett-kernel covariance of sample mean of (T, K) series."""
    T = x.shape[0]
    xc = x - x.mean(axis=0, keepdims=True)
    S = (xc.T @ xc) / T
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = (xc[l:].T @ xc[:-l]) / T
        S = S + w * (G + G.T)
    return S / T


def _ols_hac_cov(X: np.ndarray, u: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West HAC covariance matrix for OLS slope vector."""
    T, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    S = X * u[:, None]
    meat = S.T @ S
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        G = S[l:].T @ S[:-l]
        meat = meat + w * (G + G.T)
    cov = XtX_inv @ meat @ XtX_inv
    return 0.5 * (cov + cov.T)


@dataclass(frozen=True)
class FactorRegressionResult:
    alphas: np.ndarray  # (N,)
    betas: np.ndarray  # (N, K)
    alpha_se: np.ndarray  # (N,)
    alpha_t: np.ndarray  # (N,)
    alpha_p: np.ndarray  # (N,)
    beta_se: np.ndarray  # (N, K)
    r2: np.ndarray  # (N,)
    adj_r2: np.ndarray  # (N,)
    residuals: np.ndarray  # (T, N)
    resid_cov: np.ndarray  # (N, N) unbiased (/(T - K - 1))
    nobs: int
    n_factors: int
    hac_lags: int


def factor_regression(
    excess_returns: np.ndarray,
    factors: np.ndarray,
    hac_lags: int = 0,
) -> FactorRegressionResult:
    """Run time-series OLS regressions R_i,t = alpha_i + beta_i' F_t + eps_i,t across N assets."""
    R = np.asarray(excess_returns, dtype=float)
    F = np.asarray(factors, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    if F.ndim == 1:
        F = F[:, None]
    if R.shape[0] != F.shape[0]:
        raise ValueError("excess_returns and factors must have the same number of rows T")
    T, N = R.shape
    K = F.shape[1]
    if T <= K + 2:
        raise ValueError("Insufficient observations for factor regression")
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(F))):
        raise ValueError("Inputs must contain only finite values")

    X = np.column_stack([np.ones(T), F])
    B, _, _, _ = np.linalg.lstsq(X, R, rcond=None)
    resid = R - X @ B
    alphas = B[0]
    betas = B[1:].T  # (N, K)
    dof = T - K - 1
    resid_cov = (resid.T @ resid) / dof

    r2 = np.empty(N, dtype=float)
    adj_r2 = np.empty(N, dtype=float)
    alpha_se = np.empty(N, dtype=float)
    beta_se = np.empty((N, K), dtype=float)

    XtX_inv = np.linalg.pinv(X.T @ X)
    for i in range(N):
        y = R[:, i]
        u = resid[:, i]
        sst = float(np.sum((y - y.mean()) ** 2))
        sse = float(np.sum(u**2))
        r2[i] = 1.0 - sse / sst if sst > 0 else np.nan
        adj_r2[i] = 1.0 - (1.0 - r2[i]) * (T - 1) / dof if sst > 0 else np.nan
        if hac_lags > 0:
            cov = _ols_hac_cov(X, u, hac_lags)
        else:
            s2 = sse / dof
            cov = s2 * XtX_inv
        d = np.sqrt(np.maximum(np.diag(cov), 0.0))
        alpha_se[i] = d[0]
        beta_se[i] = d[1:]

    alpha_t = np.where(alpha_se > 0, alphas / np.where(alpha_se > 0, alpha_se, 1.0), np.nan)
    alpha_p = 2.0 * stats.t.sf(np.abs(alpha_t), df=dof)
    return FactorRegressionResult(
        alphas=alphas,
        betas=betas,
        alpha_se=alpha_se,
        alpha_t=alpha_t,
        alpha_p=alpha_p,
        beta_se=beta_se,
        r2=r2,
        adj_r2=adj_r2,
        residuals=resid,
        resid_cov=resid_cov,
        nobs=T,
        n_factors=K,
        hac_lags=hac_lags,
    )


@dataclass(frozen=True)
class GRSResult:
    f_stat: float
    p_value: float
    df1: int
    df2: int
    chi2_stat: float
    chi2_p_value: float
    sharpe_factors_sq: float
    sharpe_all_sq: float


def grs_test(excess_returns: np.ndarray, factors: np.ndarray) -> GRSResult:
    """Gibbons, Ross & Shanken (1989) exact finite-sample test for H0: all alphas = 0.

    Under i.i.d. multivariate normal residuals:
        F = ((T - N - K) / N) * (alpha' Sigma^-1 alpha) / (1 + fbar' Omega^-1 fbar) ~ F(N, T - N - K)
    """
    R = np.asarray(excess_returns, dtype=float)
    F = np.asarray(factors, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    if F.ndim == 1:
        F = F[:, None]
    T, N = R.shape
    K = F.shape[1]
    if T - N - K <= 0:
        raise ValueError(f"GRS test requires T > N + K (got T={T}, N={N}, K={K})")

    reg = factor_regression(R, F, hac_lags=0)
    alpha = reg.alphas
    # MLE residual covariance (1/T) and factor covariance (1/T) per GRS (1989) Eq. (1)
    Sigma_mle = (reg.residuals.T @ reg.residuals) / T
    fbar = F.mean(axis=0)
    Fc = F - fbar
    Omega_mle = (Fc.T @ Fc) / T

    a_term = float(alpha @ np.linalg.solve(Sigma_mle, alpha))
    f_term = float(fbar @ np.linalg.solve(Omega_mle, fbar))
    df1, df2 = N, T - N - K
    f_stat = (df2 / df1) * a_term / (1.0 + f_term)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    # Asymptotic chi-square (Wald) statistic
    chi2_stat = T * a_term / (1.0 + f_term)
    chi2_p = float(stats.chi2.sf(chi2_stat, df1))
    return GRSResult(
        f_stat=float(f_stat),
        p_value=p_val,
        df1=df1,
        df2=df2,
        chi2_stat=float(chi2_stat),
        chi2_p_value=chi2_p,
        sharpe_factors_sq=f_term,
        sharpe_all_sq=f_term + a_term,
    )


@dataclass(frozen=True)
class FamaMacBethResult:
    lambdas: np.ndarray  # (K+1,) if include_intercept else (K,)
    se_fm: np.ndarray  # classic Fama-MacBeth SE
    se_shanken: np.ndarray  # Shanken (1992) EIV-adjusted SE
    se_nw: np.ndarray  # Newey-West HAC SE on time series of lambdas
    t_fm: np.ndarray
    t_shanken: np.ndarray
    p_shanken: np.ndarray
    shanken_c: float  # Shanken factor c = lambda_f' Omega^-1 lambda_f
    avg_r2: float
    lambdas_ts: np.ndarray  # (T, p) cross-sectional estimates per period
    n_assets: int
    n_periods: int


def fama_macbeth(
    excess_returns: np.ndarray,
    factors: np.ndarray,
    include_intercept: bool = True,
    hac_lags: int = 0,
) -> FamaMacBethResult:
    """Fama-MacBeth (1973) two-pass cross-sectional regression with Shanken (1992) correction."""
    R = np.asarray(excess_returns, dtype=float)
    F = np.asarray(factors, dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    if R.ndim != 2 or R.shape[0] != F.shape[0]:
        raise ValueError("excess_returns (T, N) and factors (T, K) must share row count T")
    T, N = R.shape
    K = F.shape[1]
    p = K + (1 if include_intercept else 0)
    if N <= p:
        raise ValueError(f"Need more assets N={N} than cross-sectional regressors p={p}")

    # Pass 1: estimate betas via time-series regressions
    reg = factor_regression(R, F, hac_lags=0)
    X_cs = np.column_stack([np.ones(N), reg.betas]) if include_intercept else reg.betas

    # Pass 2: cross-sectional OLS at each date t
    lambdas_ts = np.empty((T, p), dtype=float)
    r2s = np.empty(T, dtype=float)
    for t in range(T):
        yt = R[t]
        lt, _, _, _ = np.linalg.lstsq(X_cs, yt, rcond=None)
        lambdas_ts[t] = lt
        ut = yt - X_cs @ lt
        sst = float(np.sum((yt - yt.mean()) ** 2))
        r2s[t] = 1.0 - float(np.sum(ut**2)) / sst if sst > 0 else np.nan

    lam_bar = lambdas_ts.mean(axis=0)
    cov_fm = np.cov(lambdas_ts, rowvar=False, ddof=1) / T
    if cov_fm.ndim == 0:
        cov_fm = np.array([[float(cov_fm)]])
    cov_nw = _newey_west_cov_mean(lambdas_ts, max(hac_lags, 1)) if hac_lags > 0 else cov_fm

    # Shanken (1992) correction: Var_S = (1 + c) * (Var_FM - Sigma_f_pad / T) + Sigma_f_pad / T
    lam_f = lam_bar[1:] if include_intercept else lam_bar
    Omega = np.cov(F, rowvar=False, ddof=1)
    if Omega.ndim == 0:
        Omega = np.array([[float(Omega)]])
    c = float(lam_f @ np.linalg.solve(Omega, lam_f))
    Omega_pad = np.zeros((p, p), dtype=float)
    if include_intercept:
        Omega_pad[1:, 1:] = Omega
    else:
        Omega_pad[:, :] = Omega

    # Exact Shanken (1992) covariance on average lambda (using full residuals Sigma):
    # A = (X'X)^-1 X' Sigma X (X'X)^-1;  Var_S = ((1 + c) * A + Omega_pad) / T
    XtX_inv = np.linalg.pinv(X_cs.T @ X_cs)
    A = XtX_inv @ X_cs.T @ reg.resid_cov @ X_cs @ XtX_inv
    cov_shanken = ((1.0 + c) * A + Omega_pad) / T

    se_fm = np.sqrt(np.maximum(np.diag(cov_fm), 0.0))
    se_sh = np.sqrt(np.maximum(np.diag(cov_shanken), 0.0))
    se_nw = np.sqrt(np.maximum(np.diag(cov_nw), 0.0))
    t_fm = np.where(se_fm > 0, lam_bar / np.where(se_fm > 0, se_fm, 1.0), np.nan)
    t_sh = np.where(se_sh > 0, lam_bar / np.where(se_sh > 0, se_sh, 1.0), np.nan)
    p_sh = 2.0 * stats.t.sf(np.abs(t_sh), df=T - 1)
    return FamaMacBethResult(
        lambdas=lam_bar,
        se_fm=se_fm,
        se_shanken=se_sh,
        se_nw=se_nw,
        t_fm=t_fm,
        t_shanken=t_sh,
        p_shanken=p_sh,
        shanken_c=c,
        avg_r2=float(np.nanmean(r2s)),
        lambdas_ts=lambdas_ts,
        n_assets=N,
        n_periods=T,
    )
