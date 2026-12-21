"""Conservative finite-volume solver for the 1-D Fokker-Planck (forward Kolmogorov) equation.

Equation. For the SDE  dX = mu(X,t) dt + sigma(X,t) dW  the density p(x,t) solves

    dp/dt = -dF/dx ,     F(x,t) = mu p - d/dx( D p ) ,     D = sigma^2 / 2 .

Scheme (cell-centred finite volume, N cells of width h on [xmin, xmax]):
    dp_j/dt = -(F_{j+1/2} - F_{j-1/2}) / h
with the face flux F_f = Fl_f p_{f-1} + Fr_f p_f linear in the two adjacent cell values. Two fluxes:

* ``central``:      F = mu_f (p_L + p_R)/2 - (D_R p_R - D_L p_L)/h.  Second order, but the off-diagonal entries of the
  operator change sign when the cell Peclet number Pe = |mu| h / D exceeds 2, and the scheme can then produce
  negative densities (a genuine failure of the plain scheme, not a bug).
* ``chang_cooper``: exponential fitting of w = D p (Chang & Cooper 1970 / Scharfetter-Gummel form),
      F = ( B(-lam) D_L p_L - B(lam) D_R p_R ) / h ,   lam = mu_f h / D_f ,  B(z) = z / (e^z - 1).
  It is exact for constant flux with constant mu/D, so the discrete zero-flux equilibrium satisfies
  w_{j+1}/w_j = e^{lam_j}, i.e. p ~ exp(int 2 mu / sigma^2 dx) / D, the exact stationary density up to quadrature.
  With backward Euler the system matrix is an M-matrix and the density stays non-negative for any h and dt.

Time stepping: theta-scheme  (I - theta dt L^{n+1}) p^{n+1} = (I + (1-theta) dt L^n) p^n, theta = 1/2 is
Crank-Nicolson, theta = 1 backward Euler; ``rannacher`` replaces the first CN steps by pairs of half-size backward
Euler steps (damps the oscillations a rough initial profile excites in CN). Note that Crank-Nicolson is NOT positivity
preserving for large dt even with the Chang-Cooper flux: the explicit half needs dt/2 * max|L_jj| <= 1.

Boundaries: ``reflecting`` = zero flux through the end faces, mass is conserved to round-off (telescoping sum).
``absorbing`` = p = 0 on the end faces (ghost value p_ghost = -p_edge, second order); mass is then the survival
probability.

Coefficients may be discontinuous in time only at the given ``breakpoints``; within each segment the operator at the
segment ends uses the one-sided limits (so a step in h(t) or sigma(t) at t_s does not degrade CN).

Limits: 1-D only; the finite domain truncates the tails (reflection at the walls is a modelling choice, not a
free boundary); strict positivity needs Chang-Cooper with theta = 1 (or small dt for theta = 1/2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

Coef = Callable[[np.ndarray, float], np.ndarray]

SCHEMES = ("central", "chang_cooper")
BCS = ("reflecting", "absorbing")


def bernoulli(z: np.ndarray) -> np.ndarray:
    """B(z) = z / (exp(z) - 1), evaluated stably (B(0) = 1)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-6
    hi = z > 700.0
    lo = z < -700.0
    mid = ~(small | hi | lo)
    out[small] = 1.0 - z[small] / 2.0 + z[small] ** 2 / 12.0
    out[hi] = 0.0
    out[lo] = -z[lo]
    if np.any(mid):
        zz = z[mid]
        out[mid] = zz / np.expm1(zz)
    return out


@dataclass(frozen=True)
class Grid:
    xmin: float
    xmax: float
    n: int

    @property
    def h(self) -> float:
        return (self.xmax - self.xmin) / self.n

    @property
    def centers(self) -> np.ndarray:
        return self.xmin + (np.arange(self.n) + 0.5) * self.h

    @property
    def faces(self) -> np.ndarray:
        return self.xmin + np.arange(self.n + 1) * self.h


@dataclass
class FPResult:
    """Solution record. ``p`` rows are snapshots at times ``t`` (cell-average densities)."""

    x: np.ndarray
    h: float
    t: np.ndarray
    p: np.ndarray
    min_density: float  # minimum over ALL cells and ALL time steps
    max_mass_drift: float  # max_n |sum(p^n) h - sum(p^0) h| over all steps
    mass: np.ndarray  # mass at every step (nt+1)
    scheme: str
    bc: str
    theta: float


def _validate(grid: Grid, scheme: str, bc: str, theta: float) -> None:
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    if bc not in BCS:
        raise ValueError(f"bc must be one of {BCS}, got {bc!r}")
    if not (grid.xmax > grid.xmin):
        raise ValueError("need xmax > xmin")
    if grid.n < 4:
        raise ValueError("need at least 4 cells")
    if not (0.5 <= theta <= 1.0):
        raise ValueError("theta must lie in [0.5, 1] (Crank-Nicolson .. backward Euler)")


def _bands(grid: Grid, t: float, mu: Coef, sigma: Coef, scheme: str, bc: str) -> tuple[np.ndarray, ...]:
    """Tridiagonal operator L(t) as (lower, diag, upper) arrays of length n (lower[0], upper[-1] unused)."""
    h = grid.h
    xf = grid.faces
    mu_f = np.asarray(mu(xf, t), dtype=float)
    s_f = np.asarray(sigma(xf, t), dtype=float)
    if np.any(s_f <= 0) or not np.all(np.isfinite(s_f)):
        raise ValueError("sigma must be finite and strictly positive on the grid")
    if not np.all(np.isfinite(mu_f)):
        raise ValueError("mu must be finite on the grid")
    if bc == "reflecting":
        # Boundary fluxes F_0 = F_N = 0, so ghost cell values are never used; stay inside [xmin, xmax].
        s_c = np.asarray(sigma(grid.centers, t), dtype=float)
        if np.any(s_c <= 0) or not np.all(np.isfinite(s_c)):
            raise ValueError("sigma must be finite and strictly positive on the grid")
        D_c = 0.5 * s_c**2
        D_f = 0.5 * s_f**2
        DL = np.concatenate(([D_f[0]], D_c))
        DR = np.concatenate((D_c, [D_f[-1]]))
    else:
        xe = np.concatenate(([grid.xmin - 0.5 * h], grid.centers, [grid.xmax + 0.5 * h]))  # ghost-extended centres
        s_e = np.asarray(sigma(xe, t), dtype=float)
        if np.any(s_e <= 0) or not np.all(np.isfinite(s_e)):
            raise ValueError("sigma must be finite and strictly positive on the grid")
        D_f, D_e = 0.5 * s_f**2, 0.5 * s_e**2
        DL, DR = D_e[:-1], D_e[1:]  # face f sits between extended cells f and f+1
    if scheme == "central":
        Fl = 0.5 * mu_f + DL / h
        Fr = 0.5 * mu_f - DR / h
    else:
        lam = mu_f * h / D_f
        Fl = bernoulli(-lam) * DL / h
        Fr = -bernoulli(lam) * DR / h
    diag = (-Fl[1:] + Fr[:-1]) / h
    upper = -Fr[1:] / h
    lower = Fl[:-1] / h
    if bc == "reflecting":
        diag[0] = -Fl[1] / h  # F_0 = 0
        diag[-1] = Fr[-2] / h  # F_N = 0
    else:
        diag[0] += (-Fl[0]) / h  # ghost p_-1 = -p_0 :  F_0 = (Fr_0 - Fl_0) p_0
        diag[-1] += Fr[-1] / h  # ghost p_N = -p_{N-1}: F_N = (Fl_N - Fr_N) p_{N-1}
    return lower, diag, upper


def _apply(b: tuple[np.ndarray, ...], p: np.ndarray) -> np.ndarray:
    lo, di, up = b
    out = di * p
    out[1:] += lo[1:] * p[:-1]
    out[:-1] += up[:-1] * p[1:]
    return out


def _step(b_old, b_new, p, dt, theta):
    rhs = p + (1.0 - theta) * dt * _apply(b_old, p) if theta < 1.0 else p.copy()
    lo, di, up = b_new
    n = len(p)
    ab = np.zeros((3, n))
    ab[0, 1:] = -theta * dt * up[:-1]
    ab[1, :] = 1.0 - theta * dt * di
    ab[2, :-1] = -theta * dt * lo[1:]
    return solve_banded((1, 1), ab, rhs)


def solve(
    mu: Coef,
    sigma: Coef,
    p0: np.ndarray,
    grid: Grid,
    T: float,
    nt: int,
    scheme: str = "chang_cooper",
    bc: str = "reflecting",
    theta: float = 0.5,
    rannacher: int = 0,
    breakpoints: Sequence[float] = (),
    save_every: int | None = None,
) -> FPResult:
    """Evolve the density ``p0`` (cell averages on ``grid``) from t = 0 to ``T`` in ``nt`` steps.

    ``mu(x, t)`` and ``sigma(x, t)`` take an array x and a scalar t. Breakpoints (times where the coefficients jump)
    are snapped to the nearest step boundary; steps never straddle them. ``save_every`` stores every k-th step
    (plus the first and last); default stores only the endpoints.
    """
    _validate(grid, scheme, bc, theta)
    p0 = np.asarray(p0, dtype=float)
    if p0.shape != (grid.n,):
        raise ValueError(f"p0 must have shape ({grid.n},)")
    if not (T > 0 and nt >= 1):
        raise ValueError("need T > 0 and nt >= 1")
    if rannacher < 0:
        raise ValueError("rannacher must be >= 0")
    dt = T / nt
    bp_steps = sorted({int(round(b / dt)) for b in breakpoints if 0 < b < T})
    seg_starts = [0] + bp_steps  # step indices where a new coefficient regime begins
    eps = 1e-9 * dt
    p = p0.copy()
    h = grid.h
    mass = [p.sum() * h]
    pmin = float(p.min())
    snaps_t, snaps_p = [0.0], [p.copy()]
    sv = save_every if save_every else nt
    cache_t: dict[str, object] = {}

    def bands(t: float):
        return _bands(grid, t, mu, sigma, scheme, bc)

    for k in range(nt):
        t_a, t_b = k * dt, (k + 1) * dt
        # one-sided limits at regime boundaries
        ta_eff = t_a + (eps if k in seg_starts else 0.0)
        tb_eff = t_b - (eps if (k + 1) in bp_steps else 0.0)
        if k < rannacher:
            # two backward-Euler half steps (midpoint operator evaluated at the interior midpoint)
            t_m = 0.5 * (ta_eff + tb_eff)
            b_m = bands(t_m)
            b_new = bands(tb_eff)
            p = _step(None, b_m, p, dt / 2, 1.0)
            p = _step(None, b_new, p, dt / 2, 1.0)
        else:
            if theta < 1.0:
                if cache_t.get("t") == ta_eff:
                    b_old = cache_t["b"]
                else:
                    b_old = bands(ta_eff)
            else:
                b_old = None
            b_new = bands(tb_eff)
            p = _step(b_old, b_new, p, dt, theta)
        cache_t = {"t": tb_eff, "b": b_new}
        mass.append(p.sum() * h)
        pmin = min(pmin, float(p.min()))
        if (k + 1) % sv == 0 or k + 1 == nt:
            snaps_t.append(t_b)
            snaps_p.append(p.copy())
    mass_a = np.array(mass)
    drift = float(np.max(np.abs(mass_a - mass_a[0])))
    return FPResult(grid.centers, h, np.array(snaps_t), np.array(snaps_p), pmin, drift, mass_a, scheme, bc, theta)


# --------------------------------------------------------------------------- helpers: initial data, moments


def gaussian_cell_average(grid: Grid, mean: float, sd: float) -> np.ndarray:
    """Exact cell averages of N(mean, sd^2) (mass-preserving discretisation of a narrow initial density)."""
    f = norm.cdf(grid.faces, mean, sd)
    return np.diff(f) / grid.h


def moments(res_x: np.ndarray, h: float, p: np.ndarray, split: float = 0.0) -> dict[str, float]:
    """Mass, mean, variance (of the normalised density) and the mass left/right of ``split``."""
    m = float(p.sum() * h)
    mean = float((res_x * p).sum() * h / m) if m > 0 else float("nan")
    var = float(((res_x - mean) ** 2 * p).sum() * h / m) if m > 0 else float("nan")
    left = float(p[res_x < split].sum() * h)
    right = float(p[res_x >= split].sum() * h)
    return {"mass": m, "mean": mean, "var": var, "mass_left": left, "mass_right": right}


def count_modes(p: np.ndarray, rel: float = 0.05) -> int:
    """Number of local maxima of p higher than ``rel`` times the global maximum (bimodality indicator)."""
    pm = float(p.max())
    inner = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > rel * pm)
    edge = int(p[0] > p[1] and p[0] > rel * pm) + int(p[-1] > p[-2] and p[-1] > rel * pm)
    return int(inner.sum()) + edge


def max_cell_peclet(grid: Grid, mu: Coef, sigma: Coef, t: float = 0.0) -> float:
    """max over faces of |mu| h / D (cell Peclet number; central scheme is monotone only for Pe <= 2)."""
    xf = grid.faces
    D = 0.5 * np.asarray(sigma(xf, t)) ** 2
    return float(np.max(np.abs(np.asarray(mu(xf, t))) * grid.h / D))


# --------------------------------------------------------------------------- known answers


def ou_moments(t: float, kappa: float, theta: float, s: float, x0: float, var0: float = 0.0) -> tuple[float, float]:
    """Exact mean and variance of dX = kappa (theta - X) dt + s dW, X_0 ~ N(x0, var0)."""
    if kappa == 0.0:
        return x0, var0 + s**2 * t
    e = np.exp(-kappa * t)
    return theta + (x0 - theta) * e, var0 * e**2 + s**2 * (-np.expm1(-2.0 * kappa * t)) / (2.0 * kappa)


def ou_exact_cell_average(grid: Grid, t: float, kappa: float, theta: float, s: float, x0: float, sd0: float):
    """Exact transient OU density, cell-averaged on ``grid`` (the OU transition is Gaussian for Gaussian start)."""
    m, v = ou_moments(t, kappa, theta, s, x0, sd0**2)
    return gaussian_cell_average(grid, m, float(np.sqrt(v)))


def discrete_stationary(grid: Grid, mu: Coef, sigma: Coef, scheme: str, t: float = 0.0) -> np.ndarray:
    """Zero-flux solution of the DISCRETE operator (normalised to unit mass).

    Recursion from F_f = 0 between neighbours. For ``central`` the ratio p_{j+1}/p_j can be negative when Pe > 2:
    the returned vector then contains negative entries (that is the failure mode, reported not hidden).
    """
    h = grid.h
    xf = grid.faces[1:-1]
    xe = grid.centers
    mu_f = np.asarray(mu(xf, t), dtype=float)
    D_f = 0.5 * np.asarray(sigma(xf, t), dtype=float) ** 2
    D_c = 0.5 * np.asarray(sigma(xe, t), dtype=float) ** 2
    if scheme == "chang_cooper":
        lam = mu_f * h / D_f
        logw = np.concatenate(([0.0], np.cumsum(lam)))
        logw -= logw.max()
        p = np.exp(logw) / D_c
    else:
        # F=0: p_{j+1} (D_{j+1}/h - mu/2) = p_j (D_j/h + mu/2)
        den = D_c[1:] / h - 0.5 * mu_f
        num = D_c[:-1] / h + 0.5 * mu_f
        if np.any(den == 0.0):
            raise ValueError("central discrete stationary solution is singular (cell Peclet number Pe == 2)")
        ratio = num / den
        p = np.concatenate(([1.0], np.cumprod(ratio)))
    return p / (p.sum() * h)


def stationary_exact_cell_average(grid: Grid, potential: Callable[[np.ndarray], np.ndarray], s: float) -> np.ndarray:
    """Cell-averaged exp(-2 U(x)/s^2)/Z for the gradient drift mu = -U'(x) with constant s (zero-flux solution).

    Fine-grid midpoint quadrature inside each cell; Z from the same quadrature over the whole domain.
    """
    sub = 16
    xs = grid.xmin + (np.arange(grid.n * sub) + 0.5) * (grid.h / sub)
    w = np.exp(-2.0 * (potential(xs) - potential(xs).min()) / s**2)
    cell = w.reshape(grid.n, sub).mean(axis=1)
    return cell / (cell.sum() * grid.h)


def absorbing_survival_exact(t: float, D: float, b: float, sd0: float, kmax: int = 400) -> float:
    """Survival probability of driftless diffusion (diffusivity D) on (-b, b), absorbed at +-b, X_0 ~ N(0, sd0^2).

    S(t) = sum_k 4 (-1)^k / ((2k+1) pi) exp(-kap_k^2 sd0^2 / 2) exp(-D kap_k^2 t),  kap_k = (2k+1) pi / (2b).
    (Cosine-eigenfunction expansion; the Gaussian factor is the projection of the initial profile, tails beyond +-b
    are negligible when sd0 << b.)
    """
    k = np.arange(kmax)
    kap = (2 * k + 1) * np.pi / (2 * b)
    return float(np.sum(4.0 * (-1.0) ** k / ((2 * k + 1) * np.pi) * np.exp(-0.5 * kap**2 * sd0**2 - D * kap**2 * t)))


# --------------------------------------------------------------------------- Monte Carlo cross-check


def euler_maruyama_paths(
    mu: Coef,
    sigma: Coef,
    x0: np.ndarray,
    T: float,
    nsteps: int,
    rng: np.random.Generator,
    xmin: float,
    xmax: float,
) -> np.ndarray:
    """Euler-Maruyama endpoints of dX = mu dt + sigma dW for the starting points ``x0`` (reflected into [xmin, xmax]).

    Reflection mirrors the finite-volume zero-flux wall. Weak error O(dt).
    """
    x = np.asarray(x0, dtype=float).copy()
    dt = T / nsteps
    sq = np.sqrt(dt)
    span = xmax - xmin
    period = 2.0 * span
    for k in range(nsteps):
        t = k * dt
        x = x + np.asarray(mu(x, t)) * dt + np.asarray(sigma(x, t)) * sq * rng.standard_normal(x.shape)
        # Triangle-wave reflection keeps arbitrarily large steps inside [xmin, xmax]
        u = np.mod(x - xmin, period)
        x = xmin + np.where(u <= span, u, period - u)
    return x
