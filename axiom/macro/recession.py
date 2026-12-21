"""Macroeconomic empirics: Estrella-Mishkin recession probit, Taylor rule, and Okun's law.

Implements:
- Binary probit MLE via Newton-Raphson with exact score and Hessian (Fisher information) SEs,
  average marginal effects, McFadden pseudo-R^2, Brier score, and ROC-AUC (no external deps).
- Taylor (1993) / Clarida-Gali-Gertler (2000) inertial monetary-policy rule estimation with
  long-run inflation/output-gap response coefficients and point-estimate Taylor-principle check.
- Okun's law difference regression (Delta u_t = alpha + beta g_t + eps_t) with classical OLS SEs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import log_ndtr, ndtr


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _hac_cov(X: np.ndarray, u: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett kernel) OLS covariance matrix with finite-sample n/(n-k) scaling."""
    n, k = X.shape
    max_lag = max(0, min(int(lags), n - 1))
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, max_lag + 1):
        w = 1.0 - l / (max_lag + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S = S + w * (G + G.T)
    XtX_inv = np.linalg.pinv(X.T @ X)
    scale = n / (n - k) if n > k else 1.0
    cov = scale * XtX_inv @ S @ XtX_inv
    return 0.5 * (cov + cov.T)


def _roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos = float(np.sum(ranks[: pos.size]))
    n1, n0 = float(pos.size), float(neg.size)
    return float((r_pos - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))


@dataclass(frozen=True)
class ProbitResult:
    params: np.ndarray
    se: np.ndarray
    z_stats: np.ndarray
    p_values: np.ndarray
    cov: np.ndarray
    avg_marginal_effects: np.ndarray
    pred_probs: np.ndarray
    loglik: float
    null_loglik: float
    mcfadden_r2: float
    brier_score: float
    roc_auc: float
    converged: bool
    n_iter: int
    separated: bool = False


def fit_probit(y: np.ndarray, X: np.ndarray, add_const: bool = True, max_iter: int = 100, tol: float = 1e-10) -> ProbitResult:
    """Fit binary probit model P(y=1|X) = Phi(X beta) via Newton-Raphson MLE.

    Uses ``scipy.special.log_ndtr`` for tail-stable log-likelihood and score evaluation,
    and detects complete/quasi-complete separation (emitting a ``RuntimeWarning``).
    """
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if yv.ndim != 1 or len(yv) != Xv.shape[0]:
        raise ValueError("y (T,) and X (T, k) must share length T")
    if not set(np.unique(yv)).issubset({0.0, 1.0}):
        raise ValueError("y must contain only binary values 0 and 1")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(Xv))):
        raise ValueError("Inputs must contain only finite values")

    n = len(yv)
    Xd = np.column_stack([np.ones(n), Xv]) if add_const else Xv
    k = Xd.shape[1]
    if n <= k:
        raise ValueError("Insufficient observations for probit")

    p_bar = float(np.clip(yv.mean(), 1e-12, 1.0 - 1e-12))
    null_ll = float(np.sum(yv * np.log(p_bar) + (1.0 - yv) * np.log(1.0 - p_bar)))
    log_sqrt_2pi = 0.5 * np.log(2.0 * np.pi)

    beta = np.zeros(k, dtype=float)
    if add_const:
        beta[0] = float(stats.norm.ppf(p_bar))

    def eval_ll(b: np.ndarray) -> float:
        xb = Xd @ b
        return float(np.sum(yv * log_ndtr(xb) + (1.0 - yv) * log_ndtr(-xb)))

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        xb = Xd @ beta
        log_p = log_ndtr(xb)
        log_q = log_ndtr(-xb)
        log_phi = -0.5 * xb * xb - log_sqrt_2pi
        mills_pos = np.exp(np.clip(log_phi - log_p, -700.0, 700.0))
        mills_neg = np.exp(np.clip(log_phi - log_q, -700.0, 700.0))
        # Exact score: (y - p) * phi / (p(1-p)) = y * (phi/p) - (1-y) * (phi/(1-p))
        g = Xd.T @ (yv * mills_pos - (1.0 - yv) * mills_neg)
        # Expected Fisher information weight: phi^2 / (p(1-p)) = (phi/p) * (phi/(1-p))
        w = np.exp(np.clip(2.0 * log_phi - log_p - log_q, -700.0, 700.0))
        I = (Xd * w[:, None]).T @ Xd
        step = np.linalg.solve(I + 1e-12 * np.eye(k), g)
        if not np.all(np.isfinite(step)):
            break
        # Backtracking line search
        ll0 = eval_ll(beta)
        alpha = 1.0
        while alpha > 1e-8 and eval_ll(beta + alpha * step) < ll0 - 1e-12:
            alpha *= 0.5
        beta_new = beta + alpha * step
        if not np.all(np.isfinite(beta_new)):
            break
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        if np.max(np.abs(beta_new)) > 1e3:
            beta = beta_new
            break
        beta = beta_new

    xb = Xd @ beta
    probs = ndtr(xb)
    log_p = log_ndtr(xb)
    log_q = log_ndtr(-xb)
    log_phi = -0.5 * xb * xb - log_sqrt_2pi
    w = np.exp(np.clip(2.0 * log_phi - log_p - log_q, -700.0, 700.0))
    I = (Xd * w[:, None]).T @ Xd
    cov = np.linalg.pinv(I)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z_st = np.where(se > 0, beta / np.where(se > 0, se, 1.0), np.nan)
    p_val = 2.0 * stats.norm.sf(np.abs(z_st))
    ll = eval_ll(beta)
    phi = np.exp(np.clip(log_phi, -700.0, 0.0))
    ame = float(np.mean(phi)) * beta
    brier = float(np.mean((probs - yv) ** 2))
    r2_mcf = float(1.0 - ll / null_ll) if null_ll < 0 else float("nan")
    auc = _roc_auc(yv, probs)

    # Detect complete or quasi-complete separation
    separated = bool(
        (not converged and (np.max(np.abs(xb)) > 15.0 or np.max(np.abs(beta)) > 25.0 or (np.isfinite(auc) and auc > 1.0 - 1e-12)))
        or (np.isfinite(auc) and auc > 1.0 - 1e-12 and ll > -1e-3 and np.max(np.abs(beta)) > 10.0)
    )
    if separated:
        converged = False
        warnings.warn(
            "Complete or quasi-complete separation detected in probit MLE; coefficients may diverge.",
            RuntimeWarning,
            stacklevel=2,
        )

    return ProbitResult(
        params=beta,
        se=se,
        z_stats=z_st,
        p_values=p_val,
        cov=cov,
        avg_marginal_effects=ame,
        pred_probs=probs,
        loglik=ll,
        null_loglik=null_ll,
        mcfadden_r2=r2_mcf,
        brier_score=brier,
        roc_auc=auc,
        converged=converged,
        n_iter=n_iter,
        separated=separated,
    )


def estimate_taylor_rule(
    policy_rate: np.ndarray,
    inflation: np.ndarray,
    output_gap: np.ndarray,
    inertial: bool = True,
    hac_lags: int | None = None,
    instruments: np.ndarray | None = None,
    beta_nk: float = 0.99,
    kappa_nk: float = 0.15,
) -> dict[str, float]:
    """Estimate static Taylor (1993) or inertial Clarida-Gali-Gertler policy rule via OLS or 2SLS.

    Reports Newey-West HAC standard errors (default bandwidth ``4``), delta-method SEs for the
    long-run parameters ``phi_pi_lr`` and ``phi_x_lr``, and both the simple Taylor principle
    (``phi_pi_lr > 1``) and Woodford (2003) determinacy condition
    (``kappa_nk * (phi_pi_lr - 1) + (1 - beta_nk) * phi_x_lr > 0``).
    When ``instruments`` are provided, estimates the rule by 2SLS via ``axiom.econometrics.iv_gmm.iv_2sls``.
    """
    i = np.asarray(policy_rate, dtype=float)
    pi = np.asarray(inflation, dtype=float)
    x = np.asarray(output_gap, dtype=float)
    if not (i.shape == pi.shape == x.shape and i.ndim == 1 and len(i) >= 10):
        raise ValueError("Inputs must be matching 1-D arrays with length >= 10")
    if not (np.all(np.isfinite(i)) and np.all(np.isfinite(pi)) and np.all(np.isfinite(x))):
        raise ValueError("Inputs must contain only finite values")

    lags = 4 if hac_lags is None else int(hac_lags)
    if lags < 0:
        raise ValueError("hac_lags must be >= 0")

    if inertial:
        y = i[1:]
        X = np.column_stack([np.ones(len(y)), i[:-1], pi[1:], x[1:]])
    else:
        y = i
        X = np.column_stack([np.ones(len(i)), pi, x])

    first_stage_f = float("nan")
    if instruments is not None:
        from axiom.econometrics.iv_gmm import iv_2sls

        Z = np.asarray(instruments, dtype=float)
        if Z.ndim == 1:
            Z = Z[:, None]
        if inertial and Z.shape[0] == len(i):
            Z = Z[1:]
        if Z.shape[0] != len(y):
            raise ValueError(f"instruments rows ({Z.shape[0]}) must match estimation sample ({len(y)})")
        cov_type = "hac" if lags > 0 else "hc1"
        res_iv = iv_2sls(y, X, Z, cov_type=cov_type, hac_lags=lags)
        b = res_iv.params
        cov = res_iv.cov
        u = res_iv.residuals
        first_stage_f = float(res_iv.first_stage_f) if res_iv.first_stage_f is not None else float("nan")
        method = "2SLS"
    else:
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        u = y - X @ b
        cov = _hac_cov(X, u, lags)
        method = "OLS"

    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(u**2)) / sst if sst > 1e-24 * max(1.0, float(np.sum(y**2))) else float("nan")

    if inertial:
        rho = float(b[1])
        denom = 1.0 - rho
        if abs(denom) > 1e-8:
            lr_pi = float(b[2] / denom)
            lr_x = float(b[3] / denom)
            g_pi = np.array([0.0, b[2] / (denom**2), 1.0 / denom, 0.0])
            g_x = np.array([0.0, b[3] / (denom**2), 0.0, 1.0 / denom])
            se_lr_pi = float(np.sqrt(max(float(g_pi @ cov @ g_pi), 0.0)))
            se_lr_x = float(np.sqrt(max(float(g_x @ cov @ g_x), 0.0)))
        else:
            lr_pi = lr_x = se_lr_pi = se_lr_x = float("nan")
        woodford = bool(np.isfinite(lr_pi) and np.isfinite(lr_x) and (kappa_nk * (lr_pi - 1.0) + (1.0 - beta_nk) * lr_x > 0.0))
        return {
            "intercept": float(b[0]),
            "rho": rho,
            "phi_pi_sr": float(b[2]),
            "phi_x_sr": float(b[3]),
            "phi_pi_lr": lr_pi,
            "phi_x_lr": lr_x,
            "se_intercept": float(se[0]),
            "se_rho": float(se[1]),
            "se_phi_pi_sr": float(se[2]),
            "se_phi_x_sr": float(se[3]),
            "se_phi_pi_lr": se_lr_pi,
            "se_phi_x_lr": se_lr_x,
            "taylor_principle": bool(np.isfinite(lr_pi) and lr_pi > 1.0),
            "woodford_determinacy": woodford,
            "r2": float(r2),
            "hac_lags": float(lags),
            "first_stage_f": first_stage_f,
            "method": method,
        }

    lr_pi = float(b[1])
    lr_x = float(b[2])
    woodford = bool(np.isfinite(lr_pi) and np.isfinite(lr_x) and (kappa_nk * (lr_pi - 1.0) + (1.0 - beta_nk) * lr_x > 0.0))
    return {
        "intercept": float(b[0]),
        "rho": 0.0,
        "phi_pi_sr": lr_pi,
        "phi_x_sr": lr_x,
        "phi_pi_lr": lr_pi,
        "phi_x_lr": lr_x,
        "se_intercept": float(se[0]),
        "se_rho": 0.0,
        "se_phi_pi_sr": float(se[1]),
        "se_phi_x_sr": float(se[2]),
        "se_phi_pi_lr": float(se[1]),
        "se_phi_x_lr": float(se[2]),
        "taylor_principle": bool(lr_pi > 1.0),
        "woodford_determinacy": woodford,
        "r2": float(r2),
        "hac_lags": float(lags),
        "first_stage_f": first_stage_f,
        "method": method,
    }


def estimate_okuns_law(du: np.ndarray, gdp_growth: np.ndarray, hac_lags: int | None = None) -> dict[str, float]:
    """Difference-version Okun's law: Delta u_t = alpha + beta * g_t + eps_t.

    When ``hac_lags`` is provided (>= 0), reports Newey-West HAC standard errors with
    finite-sample ``n / (n - 2)`` scaling; otherwise reports classical OLS standard errors.
    """
    y = np.asarray(du, dtype=float)
    g = np.asarray(gdp_growth, dtype=float)
    if y.shape != g.shape or y.ndim != 1 or len(y) < 10:
        raise ValueError("du and gdp_growth must be matching 1-D arrays with length >= 10")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(g))):
        raise ValueError("Inputs must contain only finite values")
    X = np.column_stack([np.ones(len(y)), g])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    if hac_lags is not None:
        if hac_lags < 0:
            raise ValueError("hac_lags must be >= 0")
        cov = _hac_cov(X, u, int(hac_lags))
    else:
        dof = len(y) - 2
        s2 = float(np.sum(u**2)) / dof
        cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    # Potential growth implied at Delta u = 0: g* = -alpha / beta
    g_star = float(-b[0] / b[1]) if abs(b[1]) > 1e-12 else float("nan")
    sst = float(np.sum((y - y.mean()) ** 2))
    return {
        "alpha": float(b[0]),
        "beta": float(b[1]),
        "se_alpha": float(se[0]),
        "se_beta": float(se[1]),
        "implied_potential_growth": g_star,
        "okun_coefficient": float(-1.0 / b[1]) if b[1] < 0 else float("nan"),
        "r2": float(1.0 - np.sum(u**2) / sst) if sst > 1e-24 * max(1.0, float(np.sum(y**2))) else float("nan"),
    }
