"""Quadratic-inverse shrinkage (QIS) of a covariance matrix, for fewer or more variables than observations.

Ledoit and Wolf, "Quadratic shrinkage for large covariance matrices", Bernoulli 28(3), 2022. Written from the formulas of the
authors' published algorithm; compared in the tests with simulated truth, not with the authors' output.
"""

from __future__ import annotations

import numpy as np


def qis(X: np.ndarray, demean: bool = True) -> np.ndarray:
    """QIS estimate of the (p x p) covariance of the (N x p) matrix ``X``: sample eigenvectors, shrunk eigenvalues.

    Assumes independent rows with finite fourth moments. With n = N - 1 (N if ``demean`` is False: mean known to be zero),
    S = X'X/n and x_i the inverse nonzero eigenvalues of S, the shrunk eigenvalues use a smoothed Stein term theta_j and its
    conjugate H_j. The trace of S is preserved and the estimate is positive definite.

    p > n gives the p - n null directions one common positive eigenvalue. No ordering of the shrunk eigenvalues is imposed.

    Do not invert the result when p is close to n. At p = n the formula is finite (the p <= n branch reduces to 1/(x_j A_j)) and
    the Frobenius loss stays small, but the smallest eigenvalues are shrunk far too little: for 100 independent unit-variance
    normal variables the median variance of the minimum-variance portfolio was 17 times the optimum at n = 100, 1.10 times at
    n = 95 and 1.06 times at n = 110 (40 draws each).

    Raises ValueError for a column without variation, whose variance shrinkage would invent, and for collinear columns, or
    scales too far apart for double precision, that leave S with rank below min(p, n).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 1:
        raise ValueError("X must be a 2-D array (observations x variables)")
    if not np.isfinite(X).all():
        raise ValueError("X must be finite")
    N, p = X.shape
    n = N - 1 if demean else N
    if n < 2:
        raise ValueError("qis needs at least 2 degrees of freedom")
    flat = np.flatnonzero(np.ptp(X, axis=0) == 0.0 if demean else ~X.any(axis=0))
    if flat.size:
        raise ValueError(f"columns without variation: {flat[:10].tolist()}")
    Y = X - X.mean(axis=0) if demean else X
    S = Y.T @ Y / n
    lam, U = np.linalg.eigh(S)
    m = min(p, n)
    pos = lam[p - m:]
    if pos[0] <= max(N, p) * np.finfo(float).eps * pos[-1]:
        raise ValueError("sample covariance has rank below min(p, n): collinear columns or incompatible scales")

    c = p / n
    h = min(c**2, c**-2) ** 0.35 / p**0.35
    x = 1.0 / pos
    diff = x[:, None] - x[None, :]  # x_i - x_j
    den = diff**2 + (h * x[:, None]) ** 2
    theta = np.mean(x[:, None] * diff / den, axis=0)
    H = np.mean(h * x[:, None] ** 2 / den, axis=0)
    A = theta**2 + H**2
    if p <= n:
        d = 1.0 / ((1 - c) ** 2 * x + 2 * c * (1 - c) * x * theta + c**2 * x * A)
    else:
        d = np.concatenate([np.full(p - n, 1.0 / ((c - 1) * x.mean())), 1.0 / (x * A)])
    d *= pos.sum() / d.sum()
    out = (U * d) @ U.T
    return 0.5 * (out + out.T)
