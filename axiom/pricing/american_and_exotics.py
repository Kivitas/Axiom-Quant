"""American option pricing (CRR binomial, Barone-Adesi-Whaley, PSOR PDE) and closed-form barrier exotics.

Implements:
- Cox-Ross-Rubinstein (1979) binomial tree for European and American calls/puts (with dividend yield q).
- Barone-Adesi-Whaley (1987) analytical quadratic approximation for American calls/puts.
- Projected SOR (PSOR) Crank-Nicolson finite-difference American option solver returning both price and
  early-exercise boundary S*(t).
- Reiner-Rubinstein (1991) continuous single-barrier option closed forms (all 8 call/put, in/out types)
  plus Broadie-Glasserman-Kou (1997) discrete-monitoring continuity adjustment.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def _bs_q(S: float, K: float, r: float, q: float, sigma: float, T: float, kind: str) -> float:
    if T <= 0:
        return float(max(S - K, 0.0) if kind == "call" else max(K - S, 0.0))
    if sigma <= 0:
        fwd = S * math.exp((r - q) * T)
        disc = math.exp(-r * T)
        return float(disc * (max(fwd - K, 0.0) if kind == "call" else max(K - fwd, 0.0)))
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd
    d2 = d1 - sd
    if kind == "call":
        return float(S * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d2))
    return float(K * math.exp(-r * T) * ndtr(-d2) - S * math.exp(-q * T) * ndtr(-d1))


def _american_zero_vol(S: float, K: float, r: float, q: float, T: float, kind: str) -> float:
    """max over t in [0, T] of the discounted payoff on the deterministic path S exp((r-q)t)."""
    phi = 1.0 if kind == "call" else -1.0
    ts = [0.0, T]
    if q != 0.0 and r != q and r * K / (q * S) > 0:  # stationary point of phi (S e^{-qt} - K e^{-rt})
        t_star = math.log(r * K / (q * S)) / (r - q)
        if 0.0 < t_star < T:
            ts.append(t_star)
    return float(max(0.0, *(phi * (S * math.exp(-q * t) - K * math.exp(-r * t)) for t in ts)))


# ------------------------------------------------------------------------------------------------ CRR Binomial Tree
def crr_price(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 400,
    kind: str = "put",
    american: bool = True,
    q: float = 0.0,
    tree: str = "crr",
) -> float:
    """Cox-Ross-Rubinstein (or optional Jarrow-Rudd via tree='jr') binomial tree price."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if tree not in ("crr", "jr"):
        raise ValueError("tree must be 'crr' or 'jr'")
    if n_steps < 1 or S <= 0 or K <= 0 or T < 0 or sigma < 0:
        raise ValueError("Invalid option/tree parameters")
    if T == 0:
        return float(max(S - K, 0.0) if kind == "call" else max(K - S, 0.0))
    if sigma == 0:
        return _american_zero_vol(S, K, r, q, T, kind) if american else _bs_q(S, K, r, q, 0.0, T, kind)

    dt = T / n_steps
    disc = math.exp(-r * dt)
    if tree == "jr":
        drift = (r - q - 0.5 * sigma * sigma) * dt
        step = sigma * math.sqrt(dt)
        u = math.exp(drift + step)
        d = math.exp(drift - step)
        p = 0.5
    else:
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        p = (math.exp((r - q) * dt) - d) / (u - d)
        if not (0.0 <= p <= 1.0):
            raise ValueError(
                f"Risk-neutral probability p={p:.4g} outside [0, 1]; "
                "increase n_steps or pass tree='jr' (Jarrow-Rudd)"
            )

    j = np.arange(n_steps + 1, dtype=float)
    ST = S * (u ** (n_steps - j)) * (d**j)
    V = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
    for i in range(n_steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1.0 - p) * V[1:])
        if american:
            ji = np.arange(i + 1, dtype=float)
            Si = S * (u ** (i - ji)) * (d**ji)
            ex = np.maximum(Si - K, 0.0) if kind == "call" else np.maximum(K - Si, 0.0)
            V = np.maximum(V, ex)
    return float(V[0])


# --------------------------------------------------------------------------------------------- Barone-Adesi-Whaley
def baw_american(
    S: float, K: float, r: float, sigma: float, T: float, kind: str = "put", q: float = 0.0
) -> float:
    """Barone-Adesi & Whaley (1987) analytical quadratic approximation for American options."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if S <= 0 or K <= 0 or T < 0 or sigma < 0:
        raise ValueError("Invalid option parameters")
    eur = _bs_q(S, K, r, q, sigma, T, kind)
    if T == 0:
        return eur
    if sigma == 0:
        return _american_zero_vol(S, K, r, q, T, kind)
    if kind == "call" and q <= 0:
        # Never optimal to exercise an American call on a non-dividend-paying asset when r >= 0
        if r >= 0:
            return eur
    if r <= 0.0:
        # BAW quadratic approximation breaks down when r <= 0 (M=0 or K_bar<0); fall back to CRR tree
        min_steps = int(math.ceil(((r - q) / sigma) ** 2 * T * 1.5)) + 1
        return float(max(eur, crr_price(S, K, r, sigma, T, n_steps=max(400, min_steps), kind=kind, american=True, q=q)))

    b = r - q
    M = 2.0 * r / (sigma * sigma)
    N = 2.0 * b / (sigma * sigma)
    K_bar = 1.0 - math.exp(-r * T)
    if K_bar <= 0:
        min_steps = int(math.ceil(((r - q) / sigma) ** 2 * T * 1.5)) + 1
        return float(max(eur, crr_price(S, K, r, sigma, T, n_steps=max(400, min_steps), kind=kind, american=True, q=q)))

    if kind == "call":
        q2 = 0.5 * (-(N - 1.0) + math.sqrt((N - 1.0) ** 2 + 4.0 * M / K_bar))

        def eq_c(sx: float) -> float:
            sd = sigma * math.sqrt(T)
            d1 = (math.log(sx / K) + (b + 0.5 * sigma * sigma) * T) / sd
            lhs = sx - K
            rhs = _bs_q(sx, K, r, q, sigma, T, "call") + (1.0 - math.exp(-q * T) * ndtr(d1)) * sx / q2
            return lhs - rhs

        hi = max(K * 2.0, S * 2.0)
        while eq_c(hi) < 0 and hi < 1e8 * K:
            hi *= 2.0
        if eq_c(hi) < 0:
            return eur
        s_star = brentq(eq_c, K * 1.0001, hi, xtol=1e-10)
        if S >= s_star:
            return float(S - K)
        sd = sigma * math.sqrt(T)
        d1 = (math.log(s_star / K) + (b + 0.5 * sigma * sigma) * T) / sd
        A2 = (s_star / q2) * (1.0 - math.exp(-q * T) * ndtr(d1))
        return float(max(eur, eur + A2 * (S / s_star) ** q2))

    # Put
    q1 = 0.5 * (-(N - 1.0) - math.sqrt((N - 1.0) ** 2 + 4.0 * M / K_bar))

    def eq_p(sx: float) -> float:
        sd = sigma * math.sqrt(T)
        d1 = (math.log(sx / K) + (b + 0.5 * sigma * sigma) * T) / sd
        lhs = K - sx
        rhs = _bs_q(sx, K, r, q, sigma, T, "put") - (1.0 - math.exp(-q * T) * ndtr(-d1)) * sx / q1
        return lhs - rhs

    lo = K * 1e-6
    while eq_p(lo) < 0 and lo > 1e-12 * K:
        lo *= 0.1
    if eq_p(lo) < 0:
        return eur
    s_star = brentq(eq_p, lo, K * 0.9999, xtol=1e-10)
    if S <= s_star:
        return float(K - S)
    sd = sigma * math.sqrt(T)
    d1 = (math.log(s_star / K) + (b + 0.5 * sigma * sigma) * T) / sd
    A1 = -(s_star / q1) * (1.0 - math.exp(-q * T) * ndtr(-d1))
    return float(max(eur, eur + A1 * (S / s_star) ** q1))


# --------------------------------------------------------------------------------------------- PSOR American PDE
def _terminal_boundary(K: float, r: float, q: float, kind: str) -> float:
    """Exercise boundary as t -> T: just before expiry a call is exercised where S > K and q S > r K, a put where S < K
    and r K > q S.  Never exercised: +inf (call) or NaN (put)."""
    if kind == "call":
        if q > 0:
            return float(max(K, r / q * K))
        return float(K) if r < 0 and r < q else math.inf
    if q > 0:
        return float(min(K, r / q * K)) if r > 0 else math.nan
    return float(K) if r > q else math.nan


@dataclass(frozen=True)
class AmericanPDEResult:
    price: float
    grid_S: np.ndarray
    values: np.ndarray
    exercise_boundary: np.ndarray
    times: np.ndarray
    converged: bool = True  # False if any time step hit max_iter with update > tol
    residual: float = 0.0  # worst final sweep update over all time steps
    iterations: int = 0  # most sweeps used by any time step


def psor_american(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    kind: str = "put",
    q: float = 0.0,
    nx: int = 200,
    nt: int = 200,
    half_width_stds: float = 5.0,
    omega: float = 1.2,
    tol: float = 1e-9,
    max_iter: int = 2000,
) -> AmericanPDEResult:
    """Crank-Nicolson + Projected SOR (free-boundary LCP) solver for American options in log-spot."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not (S0 > 0 and K > 0 and T > 0 and sigma > 0 and nx >= 20 and nt >= 10):
        raise ValueError("Invalid PSOR parameters")

    x0 = math.log(S0)
    xk = math.log(K)
    L = half_width_stds * sigma * math.sqrt(T) + abs(r - q) * T + abs(x0 - xk)
    xmin, xmax = xk - L, xk + L
    x = np.linspace(xmin, xmax, nx + 1)
    h = x[1] - x[0]
    S = np.exp(x)
    dt = T / nt

    drift = r - q - 0.5 * sigma * sigma
    diff = 0.5 * sigma * sigma
    # Operator L u = diff u_xx + drift u_x - r u
    sub = diff / (h * h) - drift / (2.0 * h)
    diag = -2.0 * diff / (h * h) - r
    sup = diff / (h * h) + drift / (2.0 * h)

    payoff = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
    V = payoff.copy()
    boundary = np.full(nt + 1, np.nan)
    times = np.linspace(0.0, T, nt + 1)

    m = nx - 1  # interior nodes
    theta = 0.5
    # LHS matrix (I - theta dt L), tridiagonal (a, b, c)
    a = -theta * dt * sub
    b = 1.0 - theta * dt * diag
    c = -theta * dt * sup

    # RHS matrix (I + (1 - theta) dt L)
    ra = (1.0 - theta) * dt * sub
    rb = 1.0 + (1.0 - theta) * dt * diag
    rc = (1.0 - theta) * dt * sup

    g = payoff[1:-1]
    worst, sweeps = 0.0, 0
    for step in range(1, nt + 1):
        t_cur = step * dt
        # Time-dependent Dirichlet boundary conditions
        if kind == "call":
            vl = 0.0
            vr = float(S[-1] * math.exp(-q * t_cur) - K * math.exp(-r * t_cur))
            vr = max(vr, float(payoff[-1]))
        else:
            vl = max(float(K - S[0]), float(K * math.exp(-r * t_cur) - S[0] * math.exp(-q * t_cur)))  # r < 0: no exercise
            vr = 0.0
        rhs = ra * V[:-2] + rb * V[1:-1] + rc * V[2:]
        rhs[0] -= a * vl
        rhs[-1] -= c * vr

        u = V[1:-1].copy()
        err = math.inf
        for _it in range(max_iter):
            err = 0.0
            for j in range(m):
                left = a * u[j - 1] if j > 0 else 0.0
                right = c * u[j + 1] if j < m - 1 else 0.0
                y = (rhs[j] - left - right) / b
                u_new = max(g[j], u[j] + omega * (y - u[j]))
                d = abs(u_new - u[j])
                if d > err:
                    err = d
                u[j] = u_new
            if err < tol:
                break
        worst = max(worst, err)
        sweeps = max(sweeps, _it + 1 if max_iter > 0 else 0)
        V[0] = vl
        V[1:-1] = u
        V[-1] = vr
        # Extract early-exercise boundary S*(t) from strictly positive-payoff active nodes
        active = np.where((g > 0.0) & (u <= g + 1e-7))[0]
        if active.size > 0:
            idx = active[-1] if kind == "put" else active[0]
            boundary[nt - step] = float(S[1 + idx])
    boundary[-1] = _terminal_boundary(K, r, q, kind)
    price = float(np.interp(x0, x, V))
    converged = worst < tol
    if not converged:
        warnings.warn(f"PSOR did not converge: update {worst:.3g} > tol {tol:.3g} after {max_iter} sweeps",
                      RuntimeWarning, stacklevel=2)
    return AmericanPDEResult(price=price, grid_S=S, values=V, exercise_boundary=boundary, times=times,
                             converged=converged, residual=float(worst), iterations=sweeps)


# --------------------------------------------------------------------------------------------- Continuous Barriers
def barrier_price(
    S: float,
    K: float,
    H: float,
    r: float,
    sigma: float,
    T: float,
    barrier_type: str,
    q: float = 0.0,
    rebate: float = 0.0,
    n_monitor: int | None = None,
) -> float:
    """Reiner-Rubinstein (1991) closed-form single-barrier option prices.

    `barrier_type` in {"doc", "dic", "uoc", "uic", "dop", "dip", "uop", "uip"}.
    If `n_monitor` is provided, applies the Broadie-Glasserman-Kou (1997) continuity shift
    H -> H * exp(±0.5826 * sigma * sqrt(T / n_monitor)) for discrete monitoring.
    """
    bt = barrier_type.lower()
    if bt not in {"doc", "dic", "uoc", "uic", "dop", "dip", "uop", "uip"}:
        raise ValueError(f"Unknown barrier_type {barrier_type!r}")
    if not (S > 0 and K > 0 and H > 0 and T > 0 and sigma > 0):
        raise ValueError("Require S, K, H, T, sigma > 0")
    if n_monitor is not None and n_monitor <= 0:
        raise ValueError("n_monitor must be a positive integer when provided")

    is_up = bt.startswith("u")
    is_out = bt[1] == "o"
    is_call = bt.endswith("c")
    eta = -1.0 if is_up else 1.0
    phi = 1.0 if is_call else -1.0

    # Check if already knocked at t=0
    if (is_up and S >= H) or ((not is_up) and S <= H):
        if is_out:
            return float(rebate)
        return _bs_q(S, K, r, q, sigma, T, "call" if is_call else "put")

    H_eff = float(H)
    if n_monitor is not None:
        beta_bgk = 0.5826  # -zeta(1/2) / sqrt(2*pi)
        shift = beta_bgk * sigma * math.sqrt(T / n_monitor)
        H_eff = H * math.exp(shift if is_up else -shift)

    b = r - q
    st = sigma * math.sqrt(T)
    mu = (b - 0.5 * sigma * sigma) / (sigma * sigma)
    lam = 0.0
    if rebate != 0.0:  # lambda enters only the knock-out rebate term F
        disc_lam = mu * mu + 2.0 * r / (sigma * sigma)
        if disc_lam < 0:
            raise ValueError("Reiner-Rubinstein parameter lambda is imaginary for these (r, q, sigma) values")
        lam = math.sqrt(disc_lam)

    x1 = math.log(S / K) / st + (1.0 + mu) * st
    x2 = math.log(S / H_eff) / st + (1.0 + mu) * st
    y1 = math.log(H_eff * H_eff / (S * K)) / st + (1.0 + mu) * st
    y2 = math.log(H_eff / S) / st + (1.0 + mu) * st
    z = math.log(H_eff / S) / st + lam * st

    eq = math.exp(-q * T)
    er = math.exp(-r * T)
    h_s = H_eff / S

    A = phi * S * eq * ndtr(phi * x1) - phi * K * er * ndtr(phi * x1 - phi * st)
    B = phi * S * eq * ndtr(phi * x2) - phi * K * er * ndtr(phi * x2 - phi * st)
    C = phi * S * eq * (h_s ** (2.0 * (mu + 1.0))) * ndtr(eta * y1) - phi * K * er * (h_s ** (2.0 * mu)) * ndtr(
        eta * y1 - eta * st
    )
    D = phi * S * eq * (h_s ** (2.0 * (mu + 1.0))) * ndtr(eta * y2) - phi * K * er * (h_s ** (2.0 * mu)) * ndtr(
        eta * y2 - eta * st
    )
    E = rebate * er * (ndtr(eta * x2 - eta * st) - (h_s ** (2.0 * mu)) * ndtr(eta * y2 - eta * st))
    F = 0.0
    if rebate != 0.0:
        F = rebate * ((h_s ** (mu + lam)) * ndtr(eta * z) + (h_s ** (mu - lam)) * ndtr(eta * z - 2.0 * eta * lam * st))

    if bt == "dic":
        val = (C + E) if K > H_eff else (A - B + D + E)
    elif bt == "doc":
        val = (A - C + F) if K > H_eff else (B - D + F)
    elif bt == "uic":
        val = (A + E) if K > H_eff else (B - C + D + E)
    elif bt == "uoc":
        val = F if K > H_eff else (A - B + C - D + F)
    elif bt == "dip":
        val = (B - C + D + E) if K > H_eff else (A + E)
    elif bt == "dop":
        val = (A - B + C - D + F) if K > H_eff else F
    elif bt == "uip":
        val = (A - B + D + E) if K > H_eff else (C + E)
    else:  # uop
        val = (B - D + F) if K > H_eff else (A - C + F)
    return float(max(val, 0.0))
