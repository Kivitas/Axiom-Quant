"""Heston model: semi-closed-form price (characteristic function) and a Monte Carlo scheme.

Price: Gil-Pelaez inversion with the Albrecher et al. "little trap" branch-stable formulation.
MC: full-truncation Euler for the variance, log-Euler for the spot (biased O(dt); we measure it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class HestonParams:
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def __post_init__(self):
        if not (
            np.isfinite(self.kappa)
            and np.isfinite(self.theta)
            and np.isfinite(self.xi)
            and np.isfinite(self.rho)
            and np.isfinite(self.v0)
        ):
            raise ValueError("HestonParams must be finite")
        if self.kappa < 0.0 or self.theta < 0.0 or self.xi < 0.0 or self.v0 < 0.0 or not (-1.0 <= self.rho <= 1.0):
            raise ValueError("Require kappa >= 0, theta >= 0, xi >= 0, v0 >= 0, -1 <= rho <= 1")

    def feller(self) -> bool:
        return 2 * self.kappa * self.theta >= self.xi**2


def _cf(u, T, r, p: HestonParams, S0, q: float = 0.0):
    """E[exp(i u ln S_T)] under the risk-neutral measure."""
    i = 1j
    drift = r - q
    if abs(p.xi) < 1e-8:
        if abs(p.kappa) < 1e-12:
            v_int = p.v0 * T
        else:
            v_int = p.theta * T + (p.v0 - p.theta) * (-np.expm1(-p.kappa * T)) / p.kappa
        return np.exp(i * u * (np.log(S0) + drift * T) - 0.5 * (u * u + i * u) * v_int)
    b = p.kappa - p.rho * p.xi * i * u
    d = np.sqrt(b * b + p.xi**2 * (i * u + u * u))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = drift * i * u * T + (p.kappa * p.theta / p.xi**2) * ((b - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = ((b - d) / p.xi**2) * ((1 - e) / (1 - g * e))
    return np.exp(C + D * p.v0 + i * u * np.log(S0))


def call_price(S0, K, r, T, p: HestonParams, q: float = 0.0) -> float:
    def integrand(u, j):
        if j == 1:
            f = _cf(u - 1j, T, r, p, S0, q=q) / _cf(-1j, T, r, p, S0, q=q)
        else:
            f = _cf(u, T, r, p, S0, q=q)
        return (np.exp(-1j * u * np.log(K)) * f / (1j * u)).real

    P1 = 0.5 + quad(integrand, 1e-10, np.inf, args=(1,), limit=400)[0] / np.pi
    P2 = 0.5 + quad(integrand, 1e-10, np.inf, args=(2,), limit=400)[0] / np.pi
    return float(S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2)


def mc_call(S0, K, r, T, p: HestonParams, n_paths: int, n_steps: int, rng: np.random.Generator, q: float = 0.0):
    """Full-truncation Euler MC. Returns (price, standard error)."""
    dt = T / n_steps
    x = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, p.v0)
    sq = np.sqrt(dt)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sq * z1
        v += p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp) * sq * z2
    pay = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0)
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths))
