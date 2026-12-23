"""Coherent/spectral risk measures, Cornish-Fisher VaR, CDaR optimization, and fractional Kelly bounds.

Implements:
- Cornish-Fisher (1937) skewness/kurtosis-adjusted VaR (with domain note when non-monotone).
- Acerbi (2002) spectral risk measures (exponential and power risk-aversion spectra) and an explicit
  numerical checker of the Artzner et al. (1999) coherence axioms (monotonicity, subadditivity,
  positive homogeneity, translation invariance).
- Chekhlov, Uryasev & Zabarankin (2005) Conditional Drawdown-at-Risk (CDaR) portfolio optimization LP.
- Fractional Kelly growth rate, optimal leverage, and exact continuous-time drawdown/ruin probability.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import linprog


# --------------------------------------------------------------------------------------------- Cornish-Fisher VaR
def cornish_fisher_var(returns: np.ndarray, alpha: float = 0.99) -> float:
    """Loss VaR (> 0 for left-tail loss) using the 4-moment Cornish-Fisher expansion.

    Emits a UserWarning when the expansion derivative changes sign at z (non-monotone tail regime).
    """
    if not (0.5 < alpha < 1.0):
        raise ValueError("alpha must be in (0.5, 1)")
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 4:
        raise ValueError("Need at least 4 finite returns")
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd == 0.0:
        return -mu
    s = float(stats.skew(r, bias=False))
    k = float(stats.kurtosis(r, fisher=True, bias=False))  # excess kurtosis
    z = float(stats.norm.ppf(1.0 - alpha))  # negative for alpha > 0.5
    z_cf = (
        z
        + (z**2 - 1.0) * s / 6.0
        + (z**3 - 3.0 * z) * k / 24.0
        - (2.0 * z**3 - 5.0 * z) * (s**2) / 36.0
    )
    dz = 1.0 + z * s / 3.0 + (3.0 * z**2 - 3.0) * k / 24.0 - (6.0 * z**2 - 5.0) * (s**2) / 36.0
    if dz <= 0.0:
        import warnings

        warnings.warn("Cornish-Fisher quantile expansion is non-monotone at this (skew, kurtosis, alpha)", UserWarning, stacklevel=2)
    return float(-(mu + z_cf * sd))


# --------------------------------------------------------------------------------- Acerbi (2002) Spectral Risk
def exponential_spectrum(p: np.ndarray, gamma: float = 5.0) -> np.ndarray:
    """Exponential risk spectrum phi(p) = gamma exp(-gamma (1 - p)) / (1 - exp(-gamma)), increasing in p."""
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    p = np.asarray(p, dtype=float)
    return gamma * np.exp(-gamma * (1.0 - p)) / (-np.expm1(-gamma))


def power_spectrum(p: np.ndarray, gamma: float = 2.0) -> np.ndarray:
    """Power risk spectrum phi(p) = gamma * p^(gamma - 1), non-decreasing for gamma >= 1."""
    if gamma < 1.0:
        raise ValueError("Power spectrum must be non-decreasing on [0, 1]; require gamma >= 1")
    p = np.asarray(p, dtype=float)
    return gamma * (np.maximum(p, 0.0) ** (gamma - 1.0))


def spectral_risk(losses: np.ndarray, spectrum_fn) -> float:
    """Compute empirical spectral risk measure M_phi(L) = int_0^1 phi(p) F_L^-1(p) dp."""
    L = np.sort(np.asarray(losses, dtype=float))
    if L.size == 0 or not np.all(np.isfinite(L)):
        raise ValueError("losses must be non-empty and finite")
    n = L.size
    p = (np.arange(n, dtype=float) + 0.5) / n
    phi = np.asarray(spectrum_fn(p), dtype=float)
    if np.any(phi < -1e-12) or np.any(np.diff(phi) < -1e-12):
        raise ValueError("Spectrum phi must be non-negative and non-decreasing for coherence")
    total = float(np.sum(phi))
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("Spectrum phi must have strictly positive finite sum")
    w = phi / total
    return float(np.dot(w, L))


def verify_coherence_axioms(
    L1: np.ndarray, L2: np.ndarray, spectrum_fn, lam: float = 2.5, c: float = 0.03, tol: float = 1e-10
) -> dict[str, bool]:
    """Numerically verify Artzner et al. (1999) coherence axioms for a loss risk measure."""
    L1 = np.asarray(L1, dtype=float)
    L2 = np.asarray(L2, dtype=float)
    rho = lambda x: spectral_risk(x, spectrum_fn)
    L_hi = np.maximum(L1, L2)
    return {
        "monotonicity": bool(rho(L_hi) >= max(rho(L1), rho(L2)) - tol),
        "subadditivity": bool(rho(L1 + L2) <= rho(L1) + rho(L2) + tol),
        "positive_homogeneity": bool(abs(rho(lam * L1) - lam * rho(L1)) <= tol * (1.0 + abs(rho(lam * L1)))),
        "translation_invariance": bool(abs(rho(L1 + c) - (rho(L1) + c)) <= tol * (1.0 + abs(rho(L1)))),
    }


# ------------------------------------------------------------------------------------ CDaR Portfolio LP (CUZ 2005)
def cdar_portfolio_min(
    returns: np.ndarray,
    alpha: float = 0.95,
    long_only: bool = True,
    max_weight: float | None = None,
    min_mean_return: float | None = None,
) -> dict:
    """Minimize Conditional Drawdown-at-Risk (CDaR) over a return matrix R (T, N) via sparse LP.

    Formulation (Chekhlov, Uryasev & Zabarankin 2005) on cumulative uncompounded portfolio returns
    u_t = sum_{s<=t} r_s' w, peak z_t >= u_t, z_t >= z_{t-1}, drawdown d_t = z_t - u_t >= 0:
        min  zeta + (1 / ((1 - alpha) * T)) * sum_t v_t
        s.t. v_t >= d_t - zeta, v_t >= 0, sum_i w_i = 1.
    """
    from scipy import sparse

    R = np.asarray(returns, dtype=float)
    if R.ndim != 2 or R.shape[0] < 5 or R.shape[1] < 1:
        raise ValueError("returns must be a 2-D array (T >= 5, N >= 1)")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    T, N = R.shape
    C = np.cumsum(R, axis=0)  # (T, N) cumulative returns

    # Variables: [w (N), zeta (1), z (T), v (T)] -> total N + 1 + 2T
    n_var = N + 1 + 2 * T
    off_zeta = N
    off_v = N + 1 + T

    c_obj = np.zeros(n_var, dtype=float)
    c_obj[off_zeta] = 1.0
    c_obj[off_v:] = 1.0 / ((1.0 - alpha) * T)

    I_T = sparse.eye(T, format="csc")
    Z_T1 = sparse.csc_matrix((T, 1))
    Z_TT = sparse.csc_matrix((T, T))
    C_sp = sparse.csc_matrix(C)

    # 1) C w - z <= 0
    A1 = sparse.hstack([C_sp, Z_T1, -I_T, Z_TT], format="csc")
    # 2) z_{t-1} - z_t <= 0  (z_0 >= 0 enforced via variable bound)
    D = sparse.diags([np.ones(T - 1), -np.ones(T - 1)], [0, 1], shape=(T - 1, T), format="csc")
    A2 = sparse.hstack([sparse.csc_matrix((T - 1, N + 1)), D, sparse.csc_matrix((T - 1, T))], format="csc")
    # 3) -C w - zeta + z - v <= 0
    ones_T = sparse.csc_matrix(np.full((T, 1), -1.0))
    A3 = sparse.hstack([-C_sp, ones_T, I_T, -I_T], format="csc")

    blocks = [A1, A2, A3]
    b_parts = [np.zeros(T), np.zeros(T - 1), np.zeros(T)]
    if min_mean_return is not None:
        rm = sparse.csc_matrix(-R.mean(axis=0)[None, :])
        blocks.append(sparse.hstack([rm, sparse.csc_matrix((1, 1 + 2 * T))], format="csc"))
        b_parts.append(np.array([-float(min_mean_return)]))

    A_ub = sparse.vstack(blocks, format="csc")
    b_ub = np.concatenate(b_parts)
    A_eq = sparse.hstack([sparse.csc_matrix(np.ones((1, N))), sparse.csc_matrix((1, 1 + 2 * T))], format="csc")
    b_eq = np.array([1.0], dtype=float)

    # with shorts, max_weight caps the magnitude on both sides
    w_lo = 0.0 if long_only else (None if max_weight is None else -max_weight)
    w_hi = max_weight if max_weight is not None else (1.0 if long_only else None)
    bounds = [(w_lo, w_hi)] * N + [(0.0, None)] + [(0.0, None)] * T + [(0.0, None)] * T

    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"CDaR LP failed: {res.message}")
    w = res.x[:N]
    cum = C @ w
    peak = np.maximum.accumulate(np.maximum(cum, 0.0))
    dd = peak - cum
    return {
        "weights": w,
        "cdar": float(res.fun),
        "dar": float(res.x[off_zeta]),
        "max_drawdown": float(np.max(dd)),
        "drawdowns": dd,
        "success": True,
    }


# ---------------------------------------------------------------------------- Fractional Kelly & Drawdown Probability
def fractional_kelly(mu: float, sigma: float, fraction: float = 1.0, rf: float = 0.0) -> dict[str, float]:
    """Continuous-time geometric Brownian motion Kelly sizing and drawdown/growth metrics.

    Full Kelly leverage: f* = (mu - rf) / sigma^2; log-growth at f = c f* is rf + c (1 - c/2) SR^2.
    ``prob_ever_below_start_*`` is the infinite-horizon probability that wealth ever falls D below its STARTING value:
    (1 - D)^(2 nu / s^2) with nu = log-growth and s = |f| sigma (1 if nu <= 0). It is NOT the probability of a
    drawdown D from the running peak, which over an infinite horizon is 1 for any s > 0.
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if fraction < 0:
        raise ValueError("fraction must be >= 0")
    excess = mu - rf
    f_star = excess / (sigma * sigma)
    f = fraction * f_star
    sr = excess / sigma
    growth = rf + f * excess - 0.5 * (f * sigma) ** 2
    vol = abs(f) * sigma

    def p_below(d: float) -> float:
        if vol == 0.0:
            return float(growth < 0.0 and rf < 0.0)
        return float((1.0 - d) ** (2.0 * growth / (vol * vol))) if growth > 0.0 else 1.0

    return {
        "kelly_leverage": float(f_star),
        "leverage": float(f),
        "sharpe": float(sr),
        "log_growth": float(growth),
        "full_kelly_log_growth": float(rf + 0.5 * sr * sr),
        "prob_ever_below_start_20pct": p_below(0.20),
        "prob_ever_below_start_50pct": p_below(0.50),
    }
