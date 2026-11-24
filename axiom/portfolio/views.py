r"""Black-Litterman views and a regime-aware allocation signal.

Black-Litterman (He & Litterman / Black & Litterman; formulas from memory, validated exactly by identities in the tests)
------------------------------------------------------------------------------------------------------------------
* Equilibrium (reverse optimisation): ``pi = delta Sigma w_mkt`` (the returns for which ``w_mkt`` is the mean-variance optimum with
  risk aversion ``delta``).
* Prior on the mean: ``mu ~ N(pi, tau Sigma)``. Views: ``P mu = q + e``, ``e ~ N(0, Omega)`` (``P`` is K x N).
* Posterior mean, standard (precision) form: ``mu_BL = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 [(tau Sigma)^-1 pi + P' Omega^-1 q]``.
* Master (Sherman-Morrison-Woodbury) form: ``mu_BL = pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (q - P pi)``; valid also for
  ``Omega = 0`` (exact views) when ``P tau Sigma P'`` is invertible.
* Posterior covariance of the mean ``M = [(tau Sigma)^-1 + P' Omega^-1 P]^-1 = tau Sigma - tau Sigma P'(P tau Sigma P' + Omega)^-1 P tau Sigma``;
  predictive covariance of returns ``Sigma + M``.
* :func:`gls_posterior` is an independent check: the generalised-least-squares estimate for the stacked regression
  ``[pi; q] = [I; P] mu + noise`` with noise covariance ``blockdiag(tau Sigma, Omega)``.

Regime signal (past-only)
-------------------------
Trailing realised volatility over ``window`` days (rolling std, uses days ``t-window+1..t``) compared with its EXPANDING-window
percentile (rank of today's value among all values observed up to and including ``t``, after a ``min_periods`` warm-up). Risk-off when
the percentile exceeds a threshold fixed in advance. Every quantity at ``t`` uses data up to ``t`` only (tested by prefix-invariance).
"""

from __future__ import annotations

import bisect

import numpy as np


# --------------------------------------------------------------------------------------------- Black-Litterman
def implied_equilibrium_returns(Sigma: np.ndarray, w_mkt: np.ndarray, delta: float) -> np.ndarray:
    """Reverse optimisation ``pi = delta Sigma w_mkt``."""
    return delta * Sigma @ np.asarray(w_mkt, dtype=float)


def black_litterman(
    Sigma: np.ndarray, pi: np.ndarray, P: np.ndarray, Q: np.ndarray, Omega: np.ndarray, tau: float, form: str = "master"
) -> dict:
    """Posterior mean ``mu`` and covariance ``M`` of the mean, and the predictive covariance ``Sigma + M``.

    ``form='master'`` or ``'standard'``; the two must agree to machine precision whenever both exist (``Omega`` positive definite).
    """
    Sigma, pi = np.asarray(Sigma, float), np.asarray(pi, float)
    P, Q, Omega = np.atleast_2d(P), np.atleast_1d(Q), np.atleast_2d(Omega)
    tS = tau * Sigma
    if form == "master":
        G = P @ tS @ P.T + Omega
        K = tS @ P.T @ np.linalg.inv(G)
        mu = pi + K @ (Q - P @ pi)
        M = tS - K @ P @ tS
    elif form == "standard":
        tSi = np.linalg.inv(tS)
        Oi = np.linalg.inv(Omega)
        M = np.linalg.inv(tSi + P.T @ Oi @ P)
        mu = M @ (tSi @ pi + P.T @ Oi @ Q)
    else:
        raise ValueError("form must be 'master' or 'standard'")
    M = (M + M.T) / 2.0
    return {"mu": mu, "M": M, "Sigma_pred": Sigma + M}


def gls_posterior(Sigma: np.ndarray, pi: np.ndarray, P: np.ndarray, Q: np.ndarray, Omega: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Direct linear-Gaussian update: GLS on the stacked observations ``[pi; q] = [I; P] mu + e`` (independent check)."""
    n = len(pi)
    P = np.atleast_2d(P)
    H = np.vstack([np.eye(n), P])
    y = np.concatenate([pi, np.atleast_1d(Q)])
    k = P.shape[0]
    N = np.zeros((n + k, n + k))
    N[:n, :n] = tau * Sigma
    N[n:, n:] = np.atleast_2d(Omega)
    Ni = np.linalg.inv(N)
    M = np.linalg.inv(H.T @ Ni @ H)
    return M @ H.T @ Ni @ y, M


def view_uncertainty(Sigma: np.ndarray, P: np.ndarray, tau: float, scale: float = 1.0) -> np.ndarray:
    """He-Litterman style ``Omega = scale * diag(P tau Sigma P')`` (view variance proportional to the prior variance of the view)."""
    P = np.atleast_2d(P)
    return scale * np.diag(np.diag(P @ (tau * Sigma) @ P.T))


def momentum_view(past_returns: np.ndarray, n_leg: int) -> np.ndarray:
    """One relative view: long the ``n_leg`` assets with the highest past return, short the lowest (dollar-neutral, equal weights).

    Returns the 1 x N pick matrix ``P``. Uses only the provided (past) window.
    """
    order = np.argsort(past_returns)
    P = np.zeros((1, len(past_returns)))
    P[0, order[-n_leg:]] = 1.0 / n_leg
    P[0, order[:n_leg]] = -1.0 / n_leg
    return P


# --------------------------------------------------------------------------------------------- regime signal
def trailing_vol(returns: np.ndarray, window: int) -> np.ndarray:
    """Rolling sample std of ``returns`` over the last ``window`` observations (NaN until ``window`` are available)."""
    r = np.asarray(returns, dtype=float)
    out = np.full(len(r), np.nan)
    if len(r) < window:
        return out
    c1 = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    s1 = c1[window:] - c1[:-window]
    s2 = c2[window:] - c2[:-window]
    var = (s2 - s1 * s1 / window) / (window - 1)
    out[window - 1 :] = np.sqrt(np.maximum(var, 0.0))
    return out


def expanding_percentile(x: np.ndarray, min_periods: int) -> np.ndarray:
    """Fraction of values observed up to and including ``t`` that are ``<= x_t`` (NaN inputs skipped; NaN output before warm-up)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    seen: list[float] = []
    for t, v in enumerate(x):
        if not np.isfinite(v):
            continue
        bisect.insort(seen, v)
        if len(seen) >= min_periods:
            out[t] = bisect.bisect_right(seen, v) / len(seen)
    return out


def regime_flags(returns: np.ndarray, window: int = 21, threshold: float = 0.8, min_periods: int = 504) -> np.ndarray:
    """Boolean risk-off flag per day (False while the signal is undefined). Past-only; rule and thresholds fixed in advance."""
    pct = expanding_percentile(trailing_vol(returns, window), min_periods)
    return np.where(np.isfinite(pct), pct > threshold, False)
