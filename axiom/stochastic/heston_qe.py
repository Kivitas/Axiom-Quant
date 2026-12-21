"""Andersen (2008) Quadratic-Exponential (QE) Monte Carlo scheme for the Heston model.

Eliminates negative-variance bias and dramatically reduces time-discretisation error relative to
full-truncation Euler, particularly when the Feller condition 2*kappa*theta >= xi^2 is violated.
Also includes martingale correction (Andersen 2008, Eq. 32) on the log-spot step.
"""

from __future__ import annotations

import warnings

import numpy as np

from .heston import HestonParams


def qe_simulate(
    S0: float,
    r: float,
    T: float,
    p: HestonParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    psi_c: float = 1.5,
    gamma1: float = 0.5,
    gamma2: float = 0.5,
    q: float = 0.0,
    return_paths: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate terminal (S_T, v_T) or full paths (S_paths, v_paths) under Heston using Andersen (2008) QE-M."""
    if not (S0 > 0 and T > 0 and n_paths >= 1 and n_steps >= 1):
        raise ValueError("Invalid QE simulation parameters")
    if p.xi < 0 or p.theta < 0 or p.v0 < 0 or not (-1.0 <= p.rho <= 1.0):
        raise ValueError("Invalid HestonParams: require xi>=0, theta>=0, v0>=0, -1<=rho<=1")
    if p.xi > 0 and p.kappa <= 0:
        raise ValueError("QE scheme requires kappa > 0 when xi > 0")
    dt = T / n_steps
    ek = np.exp(-p.kappa * dt)
    x = np.full(n_paths, np.log(S0), dtype=float)
    v = np.full(n_paths, p.v0, dtype=float)

    if return_paths:
        S_paths = np.empty((n_paths, n_steps + 1), dtype=float)
        v_paths = np.empty((n_paths, n_steps + 1), dtype=float)
        S_paths[:, 0] = S0
        v_paths[:, 0] = p.v0

    if p.xi == 0.0:
        # Exact deterministic variance path
        for step in range(n_steps):
            v_next = p.theta + (v - p.theta) * ek
            v_avg = gamma1 * v + gamma2 * v_next
            z = rng.standard_normal(n_paths)
            x += (r - q - 0.5 * v_avg) * dt + np.sqrt(np.maximum(v_avg, 0.0) * dt) * z
            v = v_next
            if return_paths:
                S_paths[:, step + 1] = np.exp(x)
                v_paths[:, step + 1] = v
        if return_paths:
            return S_paths, v_paths
        return np.exp(x), v

    c1 = p.xi * p.xi * ek / p.kappa * (1.0 - ek)
    c2 = p.theta * p.xi * p.xi / (2.0 * p.kappa) * ((1.0 - ek) ** 2)
    K0 = -(p.rho * p.kappa * p.theta / p.xi) * dt
    K1 = gamma1 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    K2 = gamma2 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    K3 = gamma1 * dt * (1.0 - p.rho * p.rho)
    K4 = gamma2 * dt * (1.0 - p.rho * p.rho)
    A = K2 + 0.5 * K4
    n_fallback = 0

    for step in range(n_steps):
        m = p.theta + (v - p.theta) * ek
        s2 = v * c1 + c2
        psi = s2 / np.maximum(m * m, 1e-300)

        v_next = np.empty(n_paths, dtype=float)
        k0_step = np.full(n_paths, K0, dtype=float)

        # Branch 1: quadratic (low psi)
        low = psi <= psi_c
        if np.any(low):
            low_idx = np.flatnonzero(low)
            psi_l = psi[low_idx]
            inv_p = 2.0 / np.maximum(psi_l, 1e-300)
            b2 = inv_p - 1.0 + np.sqrt(np.maximum(inv_p * (inv_p - 1.0), 0.0))
            b = np.sqrt(np.maximum(b2, 0.0))
            a = m[low_idx] / (1.0 + b2)
            zv = rng.standard_normal(low_idx.size)
            v_next[low_idx] = a * (b + zv) ** 2

            denom = 1.0 - 2.0 * A * a
            ok = denom > 1e-12
            if np.any(ok):
                ok_idx = low_idx[ok]
                k0_step[ok_idx] = -A * b2[ok] * a[ok] / denom[ok] + 0.5 * np.log(denom[ok]) - (K1 + 0.5 * K3) * v[ok_idx]
            n_fallback += int((~ok).sum())

        # Branch 2: exponential with atom at 0 (high psi)
        high = ~low
        if np.any(high):
            high_idx = np.flatnonzero(high)
            psi_h = psi[high_idx]
            prob = (psi_h - 1.0) / (psi_h + 1.0)
            beta = (1.0 - prob) / np.maximum(m[high_idx], 1e-300)
            u = rng.uniform(0.0, 1.0, high_idx.size)
            v_next[high_idx] = np.where(
                u <= prob, 0.0, np.log((1.0 - prob) / np.maximum(1.0 - u, 1e-300)) / beta
            )

            denom = beta - A
            ok = denom > 1e-12
            if np.any(ok):
                ok_idx = high_idx[ok]
                arg = prob[ok] + beta[ok] * (1.0 - prob[ok]) / denom[ok]
                k0_step[ok_idx] = -np.log(np.maximum(arg, 1e-300)) - (K1 + 0.5 * K3) * v[ok_idx]
            n_fallback += int((~ok).sum())

        # Normal draw for independent Brownian component
        z_x = rng.standard_normal(n_paths)
        x = x + (r - q) * dt + k0_step + K1 * v + K2 * v_next + np.sqrt(np.maximum(K3 * v + K4 * v_next, 0.0)) * z_x
        v = v_next
        if return_paths:
            S_paths[:, step + 1] = np.exp(x)
            v_paths[:, step + 1] = v

    if n_fallback > 0:
        frac = n_fallback / (n_paths * n_steps)
        warnings.warn(
            f"QE-M martingale correction fell back to static K0 on {n_fallback} step-paths ({frac:.3%}); "
            "consider increasing n_steps to avoid martingale bias.",
            RuntimeWarning,
            stacklevel=2,
        )

    if return_paths:
        return S_paths, v_paths
    return np.exp(x), v


def qe_call_price(
    S0: float,
    K: float,
    r: float,
    T: float,
    p: HestonParams,
    n_paths: int = 50000,
    n_steps: int = 100,
    rng: np.random.Generator | None = None,
    q: float = 0.0,
) -> tuple[float, float]:
    """European call price and Monte Carlo standard error via Andersen QE-M."""
    gen = np.random.default_rng(0) if rng is None else rng
    ST, _ = qe_simulate(S0, r, T, p, n_paths, n_steps, gen, q=q)
    pay = np.exp(-r * T) * np.maximum(ST - K, 0.0)
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths))
