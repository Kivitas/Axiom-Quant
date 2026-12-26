"""Heston model: semi-closed-form price (characteristic function) and a Monte Carlo scheme.

Price: Gil-Pelaez inversion with the Albrecher et al. "little trap" branch-stable formulation.
MC: full-truncation Euler for the variance, log-Euler for the spot (biased O(dt); we measure it).
"""

from __future__ import annotations

import warnings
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
    if p.xi == 0.0:
        if abs(p.kappa) < 1e-12:
            v_int = p.v0 * T
        else:
            v_int = p.theta * T + (p.v0 - p.theta) * (-np.expm1(-p.kappa * T)) / p.kappa
        return np.exp(i * u * (np.log(S0) + drift * T) - 0.5 * (u * u + i * u) * v_int)
    b = p.kappa - p.rho * p.xi * i * u
    a = i * u + u * u
    d = np.sqrt(b * b + p.xi**2 * a)
    # w = (b - d)/xi^2, taken from whichever of b +- d does not cancel
    stable = np.real(b) >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        bpd = np.where(stable, b + d, -(p.xi**2) * a / np.where(stable, 1.0, b - d))
        bpd = np.where(bpd == 0.0, 1.0, bpd)  # only at kappa = u = 0, where w = 0 and the cf is 1
        w = np.where(stable, -a / np.where(stable, bpd, 1.0), (b - d) / p.xi**2)
    g = p.xi**2 * w / bpd
    e = np.exp(-d * T)
    z = g * (1 - e) / (1 - g)  # (1 - g e)/(1 - g) = 1 + z
    tiny = np.abs(z) < 1e-4
    zs = np.where(tiny, 1.0, z)
    log1p_z = np.where(tiny, 1.0 - z / 2 + z**2 / 3 - z**3 / 4, np.log(1.0 + zs) / zs)  # log(1+z)/z
    C = drift * i * u * T + p.kappa * p.theta * (w * T - 2.0 * log1p_z * (w / bpd) * (1 - e) / (1 - g))
    D = w * (1 - e) / (1 - g * e)
    return np.exp(C + D * p.v0 + i * u * np.log(S0))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def _integrate_panels(integrand, tol: float) -> float:
    """Integral over (0, inf) by composite Gauss-Legendre; for slowly decaying oscillatory cases where quad fails.

    The range doubles until a whole new block is negligible; the result must then agree with panels half as wide.
    """

    def block(a: float, b: float, width: float) -> tuple[float, float]:
        edges = np.linspace(a, b, max(1, int(np.ceil((b - a) / width))) + 1)
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
        vals = integrand(mid[:, None] + half[:, None] * _GL_X) * half[:, None] * _GL_W
        return float(vals.sum()), float(np.abs(vals).sum())

    for width in (8.0, 2.0):
        total, a, b = 0.0, 0.0, 64.0
        while b <= 2.0**15:
            val, mass = block(a, b, width)
            total += val
            if mass < tol:
                if abs(total - block(0.0, b, width / 2)[0]) < tol:
                    return total
                break
            a, b = b, 2.0 * b
    raise RuntimeError("Heston Fourier integral did not converge")


def call_price(S0, K, r, T, p: HestonParams, q: float = 0.0) -> float:
    if T == 0.0:
        return float(max(S0 - K, 0.0))
    fwd = S0 * np.exp((r - q) * T)  # = cf(-i)

    def integrand(u, j):
        if j == 1:
            f = _cf(u - 1j, T, r, p, S0, q=q) / fwd
        else:
            f = _cf(u, T, r, p, S0, q=q)
        return (np.exp(-1j * u * np.log(K)) * f / (1j * u)).real

    if p.v0 == 0.0 and p.kappa * p.theta == 0.0:  # variance stays zero: deterministic terminal spot
        return float(np.exp(-r * T) * max(fwd - K, 0.0))
    res = [quad(integrand, 1e-10, np.inf, args=(j,), limit=400, full_output=1)[:2] for j in (1, 2)]
    scale = (S0 * np.exp(-q * T), K * np.exp(-r * T))
    err = (scale[0] * res[0][1] + scale[1] * res[1][1]) / np.pi
    if not err <= 1e-6 * S0:  # quad is unsure: redo both integrals on fixed panels (raises if that fails too)
        tol = 1e-8 * S0 / max(scale)
        try:
            res = [(_integrate_panels(lambda u, j=j: integrand(u, j), tol), tol) for j in (1, 2)]
            err = 1e-7 * S0
        except RuntimeError:
            if not err <= 1e-4 * S0:
                raise RuntimeError(f"Heston Fourier integral did not converge (price error estimate {err:.3g})") from None
            warnings.warn(f"Heston Fourier integral: price error estimate {err:.3g}", RuntimeWarning, stacklevel=2)
    P1, P2 = (0.5 + x[0] / np.pi for x in res)
    price = float(S0 * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2)
    lo, hi = max(S0 * np.exp(-q * T) - K * np.exp(-r * T), 0.0), S0 * np.exp(-q * T)
    tol = max(10.0 * err, 1e-7 * S0)
    if not (lo - tol <= price <= hi + tol):
        raise RuntimeError(f"Heston price {price:.6g} violates no-arbitrage bounds [{lo:.6g}, {hi:.6g}]")
    return float(min(max(price, lo), hi))  # removes quadrature noise only (checked above)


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
