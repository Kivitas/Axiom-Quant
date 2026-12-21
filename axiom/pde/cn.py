"""Crank-Nicolson finite differences for the (local-vol) Black-Scholes PDE in log-spot.

With x = ln S and tau = time to maturity, the option value u(x, tau) solves
    u_tau = 1/2 s(x,t)^2 u_xx + (r - 1/2 s(x,t)^2) u_x - r u ,   t = T - tau,
which by Feynman-Kac equals the discounted expectation of the payoff under dx = (r - s^2/2) dt + s dW.

Rannacher start-up (fully implicit half-steps for the first steps) removes the oscillations that the
payoff kink would otherwise excite in pure Crank-Nicolson.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.linalg import solve_banded


def _operator(
    x: np.ndarray,
    t: float,
    r: float,
    sigma_fn: Callable[[np.ndarray, float], np.ndarray],
    h: float,
    q: float = 0.0,
):
    """Tridiagonal (lower, diag, upper) of L on interior nodes with optional continuous dividend yield ``q``."""
    s = np.asarray(sigma_fn(np.exp(x), t), dtype=float)
    a = 0.5 * s**2
    b = r - q - 0.5 * s**2
    lower = a / h**2 - b / (2 * h)
    diag = -2 * a / h**2 - r
    upper = a / h**2 + b / (2 * h)
    return lower, diag, upper


def _cell_peclet(
    x: np.ndarray,
    t: float,
    r: float,
    sigma_fn: Callable[[np.ndarray, float], np.ndarray],
    h: float,
    q: float = 0.0,
) -> float:
    """Maximum cell Peclet number Pe = |b| h / a over interior nodes."""
    s = np.asarray(sigma_fn(np.exp(x), t), dtype=float)
    a = 0.5 * s**2
    b = r - q - 0.5 * s**2
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.where(a > 0.0, np.abs(b) * h / a, np.where(b == 0.0, 0.0, np.inf))
    return float(np.max(pe)) if pe.size else 0.0


def price_grid(
    payoff: Callable[[np.ndarray], np.ndarray],
    x0: float,
    r: float,
    T: float,
    sigma_fn: Callable[[np.ndarray, float], np.ndarray],
    half_width: float,
    nx: int,
    nt: int,
    lower_bc: Callable[[float, float], float],
    upper_bc: Callable[[float, float], float],
    rannacher_steps: int = 2,
    q: float = 0.0,
    warn_peclet: bool = True,
):
    """Solve on x in [x0 - L, x0 + L] with nx (even) intervals, nt time steps. Returns (x, u at tau=T).

    ``lower_bc(x_min, tau)`` and ``upper_bc(x_max, tau)`` give Dirichlet values. x0 is a grid node.
    """
    if nx % 2:
        raise ValueError("nx must be even so that x0 sits on a node")
    if nt < 1:
        raise ValueError("nt must be >= 1")
    if T <= 0:
        raise ValueError("T must be > 0")
    if half_width <= 0:
        raise ValueError("half_width must be > 0")
    x = x0 - half_width + np.arange(nx + 1) * (2 * half_width / nx)
    h = x[1] - x[0]
    dt = T / nt
    u = payoff(np.exp(x)).astype(float)
    xi = x[1:-1]

    if warn_peclet:
        max_pe = _cell_peclet(xi, T, r, sigma_fn, h, q=q)
        if max_pe > 2.0:
            warnings.warn(
                f"Cell Peclet number max Pe={max_pe:.2f} > 2.0; central differences may exhibit spatial oscillations. "
                "Increase nx or reduce drift/grid spacing.",
                RuntimeWarning,
                stacklevel=2,
            )

    def step(u, tau, dt_, theta):
        """Advance from tau to tau+dt_ with the theta-scheme (theta=1: implicit Euler, 1/2: CN)."""
        t_new = T - (tau + dt_)
        lo_n, di_n, up_n = _operator(xi, t_new, r, sigma_fn, h, q=q)
        ui = u[1:-1]
        if theta == 1.0:
            rhs = ui.copy()
        else:
            t_old = T - tau
            lo_o, di_o, up_o = _operator(xi, t_old, r, sigma_fn, h, q=q)
            rhs = ui + (1 - theta) * dt_ * (lo_o * u[:-2] + di_o * ui + up_o * u[2:])
        bl_new, br_new = lower_bc(x[0], tau + dt_), upper_bc(x[-1], tau + dt_)
        # implicit-part boundary contributions (the explicit part already used the old boundary values)
        rhs[0] += theta * dt_ * lo_n[0] * bl_new
        rhs[-1] += theta * dt_ * up_n[-1] * br_new
        ab = np.zeros((3, nx - 1))
        ab[0, 1:] = -theta * dt_ * up_n[:-1]
        ab[1, :] = 1 - theta * dt_ * di_n
        ab[2, :-1] = -theta * dt_ * lo_n[1:]
        new = np.empty_like(u)
        new[1:-1] = solve_banded((1, 1), ab, rhs)
        new[0], new[-1] = bl_new, br_new
        return new

    tau = 0.0
    for k in range(nt):
        if k < rannacher_steps:
            for _ in range(2):
                u = step(u, tau, dt / 2, 1.0)
                tau += dt / 2
        else:
            u = step(u, tau, dt, 0.5)
            tau += dt
    return x, u


def call_price(S0, K, r, sigma, T, nx, nt, sigma_fn=None, width_stds=8.0, q: float = 0.0):
    """European call by CN. ``sigma_fn(S, t)`` optional local vol; default constant sigma. ``q`` is dividend yield."""
    custom_sigma = sigma_fn is not None
    if sigma_fn is None:

        def sigma_fn(S, t):
            return np.full_like(S, sigma)

    x0 = np.log(S0)
    s_eff = float(sigma)
    if custom_sigma:
        s_probe = np.array([S0, K, S0 * np.exp(-1.0), S0 * np.exp(1.0)], dtype=float)
        probe_vals = np.concatenate(
            [np.asarray(sigma_fn(s_probe, t), dtype=float).ravel() for t in (0.0, 0.5 * T, T)]
        )
        probe_vals = probe_vals[np.isfinite(probe_vals) & (probe_vals > 0.0)]
        if probe_vals.size:
            s_eff = max(s_eff, float(np.max(probe_vals)))
    L = width_stds * s_eff * np.sqrt(T) + abs(r - q) * T
    if L == 0.0:
        L = max(abs(np.log(S0 / K)) + 1.0, 1.0)
    x, u = price_grid(
        lambda S: np.maximum(S - K, 0.0),
        x0,
        r,
        T,
        sigma_fn,
        L,
        nx,
        nt,
        lower_bc=lambda xm, tau: 0.0,
        upper_bc=lambda xM, tau: np.exp(xM - q * tau) - K * np.exp(-r * tau),
        q=q,
    )
    return float(u[nx // 2]), x, u
