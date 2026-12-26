"""Random matrix theory tools for covariance/correlation estimation.

Marchenko-Pastur law for the sample correlation of N variables over T observations (q = N/T <= 1):
    lambda_pm = s2 (1 +- sqrt(q))^2 ,    density on [lambda_-, lambda_+].
"""

from __future__ import annotations

import numpy as np


def mp_edges(q: float, s2: float = 1.0) -> tuple[float, float]:
    """Marchenko-Pastur continuous bulk edges (lambda_-, lambda_+) for any aspect ratio q = N/T > 0.

    For 0 < q <= 1 the continuous density carries unit mass on [lambda_-, lambda_+].
    For q > 1 the spectrum has a point mass of weight (1 - 1/q) at 0 and continuous mass 1/q on [lambda_-, lambda_+].
    """
    if q <= 0:
        raise ValueError("q = N/T must be > 0")
    return s2 * (1 - np.sqrt(q)) ** 2, s2 * (1 + np.sqrt(q)) ** 2


def mp_pdf(x: np.ndarray, q: float, s2: float = 1.0) -> np.ndarray:
    lo, hi = mp_edges(q, s2)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = (x > lo) & (x < hi)
    out[m] = np.sqrt((hi - x[m]) * (x[m] - lo)) / (2 * np.pi * s2 * q * x[m])
    return out


def mp_cdf(x: np.ndarray, q: float, s2: float = 1.0) -> np.ndarray:
    """Marchenko-Pastur CDF (including the point mass 1 - 1/q at 0 when q > 1), in closed form."""
    lo, hi = mp_edges(q, s2)
    # With x = lo + half (1 - cos a) and c = lo / half the density is half sin^2 a / (2 pi s2 q (1 + c - cos a)) da, whose
    # integral is (1 + c) a + sin a - 2 s atan(s1 / s0 tan(a/2)), s0 = sqrt(c), s1 = sqrt(c + 2), s = s0 s1.
    # The atan is split into a/2 + delta so that no large terms cancel when q is small (c large) or near 1 (c ~ 0).
    half = 0.5 * (hi - lo)
    c = lo / half
    s0, s1 = np.sqrt(c), np.sqrt(c + 2.0)
    xa = np.asarray(x, dtype=float)
    a = 2.0 * np.arcsin(np.sqrt(np.clip((xa - lo) / (2.0 * half), 0.0, 1.0)))
    sn, cs = np.sin(0.5 * a), np.cos(0.5 * a)
    delta = np.arctan2(2.0 * sn * cs / (s0 + s1), s0 * cs**2 + s1 * sn**2)
    cont = half / (2 * np.pi * s2 * q) * (a / (1.0 + c + s0 * s1) + np.sin(a) - 2.0 * s0 * s1 * delta)
    mass_cont = min(1.0, 1.0 / q)
    mass_zero = max(0.0, 1.0 - 1.0 / q)
    out = np.where(xa >= 0.0, mass_zero, 0.0) + np.clip(cont, 0.0, mass_cont)
    return float(out) if np.ndim(x) == 0 else out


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
        w_noise = float(w[noise].mean())
        if not np.isfinite(w_noise) or w_noise <= 0.0:
            raise ValueError(f"clip_denoise requires positive mean noise eigenvalue (got {w_noise:.3e})")
        w = w.copy()
        w[noise] = w_noise
    out = (V * w) @ V.T
    diag = np.diag(out)
    if np.any(diag <= 0.0):
        raise ValueError("clip_denoise encountered non-positive diagonal variance after reconstruction")
    d = np.sqrt(diag)
    return out / np.outer(d, d)  # renormalise to a correlation matrix


def ledoit_wolf(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) linear shrinkage of the sample covariance toward mu*I. Returns (Sigma_hat, delta).

    Formulas: S sample covariance (divide by T, data demeaned), mu = tr(S)/N, d2 = ||S - mu I||_F^2 / N,
    b2 = min(d2, (1/T^2) sum_t ||x_t x_t' - S||_F^2 / N), delta = b2 / d2, Sigma = delta mu I + (1-delta) S.

    Uses the exact identity sum_t ||x_t x_t' - S||_F^2 = sum_t ||x_t||_2^4 - T ||S||_F^2.
    """
    T, N = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    mu = np.trace(S) / N
    d2 = np.sum((S - mu * np.eye(N)) ** 2) / N
    row_sq = np.einsum("ij,ij->i", Xc, Xc)
    s_frob2 = float(np.sum(S * S))
    sum_dev2 = max(0.0, float(np.sum(row_sq * row_sq)) - T * s_frob2)
    b2 = min(sum_dev2 / (N * T**2), d2)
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
