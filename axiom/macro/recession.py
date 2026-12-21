"""Macroeconomic empirics: Estrella-Mishkin recession probit, Taylor rule, and Okun's law.

Implements:
- Binary probit MLE via Newton-Raphson with exact score and Hessian (Fisher information) SEs,
  average marginal effects, McFadden pseudo-R^2, Brier score, and ROC-AUC (no external deps).
- Taylor (1993) / Clarida-Gali-Gertler (2000) inertial monetary-policy rule estimation with
  long-run inflation/output-gap response coefficients and point-estimate Taylor-principle check.
- Okun's law difference regression (Delta u_t = alpha + beta g_t + eps_t) with classical OLS SEs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import ndtr


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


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


def fit_probit(y: np.ndarray, X: np.ndarray, add_const: bool = True, max_iter: int = 100, tol: float = 1e-10) -> ProbitResult:
    """Fit binary probit model P(y=1|X) = Phi(X beta) via Newton-Raphson MLE."""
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

    beta = np.zeros(k, dtype=float)
    if add_const:
        beta[0] = float(stats.norm.ppf(p_bar))

    def eval_ll(b: np.ndarray) -> float:
        xb = np.clip(Xd @ b, -30.0, 30.0)
        p = np.clip(ndtr(xb), 1e-15, 1.0 - 1e-15)
        return float(np.sum(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        xb = np.clip(Xd @ beta, -30.0, 30.0)
        p = np.clip(ndtr(xb), 1e-15, 1.0 - 1e-15)
        phi = _norm_pdf(xb)
        # Inverse Mills ratio weight: lam_i = (y_i - p_i) * phi_i / (p_i (1 - p_i))
        pq = p * (1.0 - p)
        g = Xd.T @ ((yv - p) * phi / pq)
        # Expected Fisher information: X' diag(phi^2 / (p(1-p))) X (always PSD)
        w = (phi * phi) / pq
        I = (Xd * w[:, None]).T @ Xd
        step = np.linalg.solve(I + 1e-12 * np.eye(k), g)
        # Backtracking line search
        ll0 = eval_ll(beta)
        alpha = 1.0
        while alpha > 1e-8 and eval_ll(beta + alpha * step) < ll0 - 1e-12:
            alpha *= 0.5
        beta_new = beta + alpha * step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    xb = np.clip(Xd @ beta, -30.0, 30.0)
    probs = np.clip(ndtr(xb), 1e-15, 1.0 - 1e-15)
    phi = _norm_pdf(xb)
    w = (phi * phi) / (probs * (1.0 - probs))
    I = (Xd * w[:, None]).T @ Xd
    cov = np.linalg.pinv(I)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z_st = np.where(se > 0, beta / np.where(se > 0, se, 1.0), np.nan)
    p_val = 2.0 * stats.norm.sf(np.abs(z_st))
    ll = eval_ll(beta)
    ame = float(np.mean(phi)) * beta
    brier = float(np.mean((probs - yv) ** 2))
    r2_mcf = float(1.0 - ll / null_ll) if null_ll < 0 else float("nan")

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
        roc_auc=_roc_auc(yv, probs),
        converged=converged,
        n_iter=n_iter,
    )


def estimate_taylor_rule(
    policy_rate: np.ndarray,
    inflation: np.ndarray,
    output_gap: np.ndarray,
    inertial: bool = True,
) -> dict[str, float]:
    """Estimate static Taylor (1993) or inertial Clarida-Gali-Gertler policy rule via OLS."""
    i = np.asarray(policy_rate, dtype=float)
    pi = np.asarray(inflation, dtype=float)
    x = np.asarray(output_gap, dtype=float)
    if not (i.shape == pi.shape == x.shape and i.ndim == 1 and len(i) >= 10):
        raise ValueError("Inputs must be matching 1-D arrays with length >= 10")
    if not (np.all(np.isfinite(i)) and np.all(np.isfinite(pi)) and np.all(np.isfinite(x))):
        raise ValueError("Inputs must contain only finite values")
    if inertial:
        y = i[1:]
        X = np.column_stack([np.ones(len(y)), i[:-1], pi[1:], x[1:]])
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        rho = float(b[1])
        denom = 1.0 - rho
        lr_pi = float(b[2] / denom) if abs(denom) > 1e-8 else float("nan")
        lr_x = float(b[3] / denom) if abs(denom) > 1e-8 else float("nan")
        u = y - X @ b
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum(u**2)) / sst if sst > 1e-24 * max(1.0, float(np.sum(y**2))) else float("nan")
        return {
            "intercept": float(b[0]),
            "rho": rho,
            "phi_pi_sr": float(b[2]),
            "phi_x_sr": float(b[3]),
            "phi_pi_lr": lr_pi,
            "phi_x_lr": lr_x,
            "taylor_principle": bool(np.isfinite(lr_pi) and lr_pi > 1.0),
            "r2": float(r2),
        }
    X = np.column_stack([np.ones(len(i)), pi, x])
    b, _, _, _ = np.linalg.lstsq(X, i, rcond=None)
    u = i - X @ b
    sst = float(np.sum((i - i.mean()) ** 2))
    r2 = 1.0 - float(np.sum(u**2)) / sst if sst > 1e-24 * max(1.0, float(np.sum(i**2))) else float("nan")
    return {
        "intercept": float(b[0]),
        "rho": 0.0,
        "phi_pi_sr": float(b[1]),
        "phi_x_sr": float(b[2]),
        "phi_pi_lr": float(b[1]),
        "phi_x_lr": float(b[2]),
        "taylor_principle": bool(b[1] > 1.0),
        "r2": float(r2),
    }


def estimate_okuns_law(du: np.ndarray, gdp_growth: np.ndarray) -> dict[str, float]:
    """Difference-version Okun's law: Delta u_t = alpha + beta * g_t + eps_t."""
    y = np.asarray(du, dtype=float)
    g = np.asarray(gdp_growth, dtype=float)
    if y.shape != g.shape or y.ndim != 1 or len(y) < 10:
        raise ValueError("du and gdp_growth must be matching 1-D arrays with length >= 10")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(g))):
        raise ValueError("Inputs must contain only finite values")
    X = np.column_stack([np.ones(len(y)), g])
    b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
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
