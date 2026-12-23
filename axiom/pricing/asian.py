"""Discretely monitored Asian options: geometric closed form + path payoffs for MC studies."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def geometric_asian_call(S0, K, r, sigma, T, n):
    """Closed form for the discretely monitored geometric-average call, dates t_i = iT/n, i=1..n."""
    m = np.log(S0) + (r - 0.5 * sigma**2) * T * (n + 1) / (2.0 * n)
    v = sigma**2 * T * (n + 1) * (2 * n + 1) / (6.0 * n * n)
    sv = np.sqrt(v)
    d2 = (m - np.log(K)) / np.where(sv > 0, sv, 1.0)
    d1 = d2 + sv
    val = np.where(sv > 0, np.exp(m + 0.5 * v) * ndtr(d1) - K * ndtr(d2), np.maximum(np.exp(m) - K, 0.0))
    return (np.exp(-r * T) * val)[()]


def asian_payoffs(z: np.ndarray, A: np.ndarray, S0, K, r, sigma, T):
    """Discounted arithmetic and geometric Asian call payoffs for standard-normal rows z (N x n).

    ``A`` is a path-construction matrix: W(t_i) = (A z)_i.
    """
    n = z.shape[1]
    t = np.linspace(T / n, T, n)
    logS = np.log(S0) + (r - 0.5 * sigma**2) * t + sigma * (z @ A.T)
    S = np.exp(logS)
    disc = np.exp(-r * T)
    arith = disc * np.maximum(S.mean(axis=1) - K, 0.0)
    geo = disc * np.maximum(np.exp(logS.mean(axis=1)) - K, 0.0)
    return arith, geo


def control_variate(y: np.ndarray, x: np.ndarray, x_mean: float):
    """CV estimate of E[y] using control x with known mean; beta fitted on the same sample.

    Estimating beta from the sample adds an O(1/N) bias, negligible for N >= 2^8 here.
    Returns (estimate, beta).
    """
    xc = x - x.mean()
    beta = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
    return float(y.mean() - beta * (x.mean() - x_mean)), beta
