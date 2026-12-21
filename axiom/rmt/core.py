"""Random matrix theory tools for covariance/correlation estimation.

Marchenko-Pastur law for the sample correlation of N variables over T observations (q = N/T <= 1):
    lambda_pm = s2 (1 +- sqrt(q))^2 ,    density on [lambda_-, lambda_+].
"""

from __future__ import annotations

import numpy as np


def mp_edges(q: float, s2: float = 1.0) -> tuple[float, float]:
    if not 0 < q <= 1:
        raise ValueError("q = N/T must be in (0, 1]")
    return s2 * (1 - np.sqrt(q)) ** 2, s2 * (1 + np.sqrt(q)) ** 2


def mp_pdf(x: np.ndarray, q: float, s2: float = 1.0) -> np.ndarray:
    lo, hi = mp_edges(q, s2)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = (x > lo) & (x < hi)
    out[m] = np.sqrt((hi - x[m]) * (x[m] - lo)) / (2 * np.pi * s2 * q * x[m])
    return out


def mp_cdf(x: np.ndarray, q: float, s2: float = 1.0, n_grid: int = 20001) -> np.ndarray:
    lo, hi = mp_edges(q, s2)
    g = np.linspace(lo, hi, n_grid)
    pdf = mp_pdf(g, q, s2)
    c = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(g))])
    c /= c[-1]
    return np.interp(x, g, c, left=0.0, right=1.0)


def sample_corr(X: np.ndarray) -> np.ndarray:
    """Sample correlation matrix of X (T x N)."""
    sd = X.std(0, ddof=1)
    if np.any(sd == 0):
        raise ValueError("sample_corr requires non-constant columns (zero variance detected)")
    Xc = (X - X.mean(0)) / sd
    return Xc.T @ Xc / (X.shape[0] - 1)


def bbp_threshold(q: float) -> float:
    """A population spike l > 1 + sqrt(q) separates from the bulk edge at l (1 + q / (l - 1)) (BBP, spiked identity)."""
    return 1.0 + np.sqrt(q)


def clip_denoise(C: np.ndarray, T: int) -> np.ndarray:
    """Eigenvalue clipping: eigenvalues below the MP upper edge are replaced by their mean (trace preserved)."""
    N = C.shape[0]
    if N > T:
        raise ValueError(f"clip_denoise requires T >= N for Marchenko-Pastur clipping (got N={N}, T={T})")
    q = N / T
    _, hi = mp_edges(q, 1.0)
    w, V = np.linalg.eigh(C)
    noise = w <= hi
    if noise.any():
        w = w.copy()
        w[noise] = w[noise].mean()
    out = (V * w) @ V.T
    d = np.sqrt(np.diag(out))
    return out / np.outer(d, d)  # renormalise to a correlation matrix


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) linear shrinkage of the sample covariance toward mu*I. Returns (Sigma_hat, delta).

    Formulas: S sample covariance (divide by T, data demeaned), mu = tr(S)/N, d2 = ||S - mu I||_F^2 / N,
    b2 = min(d2, (1/T^2) sum_t ||x_t x_t' - S||_F^2 / N), delta = b2 / d2, Sigma = delta mu I + (1-delta) S.
    """
    T, N = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    mu = np.trace(S) / N
    d2 = np.sum((S - mu * np.eye(N)) ** 2) / N
    b2 = 0.0
    for t in range(T):
        xt = Xc[t][:, None]
        b2 += np.sum((xt @ xt.T - S) ** 2) / N
    b2 = min(b2 / T**2, d2)
    delta = b2 / d2 if d2 > 0 else 0.0
    return delta * mu * np.eye(N) + (1 - delta) * S, float(delta)


def inverse_participation_ratio(V: np.ndarray) -> np.ndarray:
    """IPR of each (column) eigenvector: sum_i v_i^4. ~ 3/N for random (delocalised) vectors, ~ 1 if localised."""
    return np.sum(V**4, axis=0)


def absorption_ratio(eigvals: np.ndarray, k: int) -> float:
    """Fraction of total variance explained by the k largest eigenvalues (Kritzman et al.)."""
    w = np.sort(eigvals)[::-1]
    total = w.sum()
    if total == 0:
        return float("nan")
    return float(w[:k].sum() / total)


def min_variance_weights(Sigma: np.ndarray) -> np.ndarray:
    ones = np.ones(Sigma.shape[0])
    x = np.linalg.solve(Sigma, ones)
    return x / x.sum()
