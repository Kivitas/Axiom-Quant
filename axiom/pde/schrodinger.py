"""Spectral analysis of 1-D diffusions through the Schrodinger (ground-state) transformation.

MODEL ANALOGY ONLY. "Quantum" is meant in the mathematical sense: relaxation rates of a Fokker-Planck /
generator operator are eigenvalues of a Hermitian Schrodinger operator. Nothing here is a claim about real
interest rates, exchange rates or any market; all inputs are model parameters and all outputs synthetic.

Math
----
For dx = mu(x) dt + s dW with constant s and mu = -U', the Fokker-Planck equation is
    p_t = (s^2/2) p_xx + (U' p)_x ,        stationary density  p_inf ~ exp(-2 U / s^2).
Writing p = sqrt(p_inf) psi gives psi_t = -H psi with the Hermitian operator
    H = -(s^2/2) d^2/dx^2 + V(x),          V = U'^2 / (2 s^2) - U'' / 2 .
H >= 0, its ground state is psi_0 = sqrt(p_inf) with lambda_0 = 0 (stationarity), and the other eigenvalues
lambda_n are exactly the FP relaxation rates: p(x,t) = sqrt(p_inf) sum_n c_n exp(-lambda_n t) psi_n(x),
c_n = <psi_n, p_0 / sqrt(p_inf)>. The spectral gap lambda_1 is the slowest exponential relaxation rate.

Discretisation: second-order finite differences, giving a symmetric tridiagonal matrix solved with
``scipy.linalg.eigh_tridiagonal``. Dirichlet (domain truncation, error exponentially small when the domain
is wide compared with the stationary density) or Neumann (reflecting walls, cell-centred) boundaries.

CIR (state-dependent diffusion)
-------------------------------
For dr = kappa (theta - r) dt + sigma sqrt(r) dW the generator L f = kappa (theta - r) f' + (sigma^2 r / 2) f''
is self-adjoint in L^2(p_inf), p_inf = Gamma(shape nu = 2 kappa theta / sigma^2, rate beta = 2 kappa / sigma^2),
because with a(r) = sigma^2 r / 2 one has (a p_inf)' / p_inf = kappa (theta - r), i.e. L f = (a p_inf f')' / p_inf
(Sturm-Liouville form). Known exact result (verified numerically below, not assumed): eigenvalues of -L are
n * kappa with eigenfunctions the Laguerre polynomials L_n^{(nu-1)}(beta r). The Lamperti map y = 2 sqrt(r) / sigma
turns the problem into a Schrodinger operator with unit diffusion and the *singular* radial-oscillator
potential V = kappa^2 y^2 / 8 + c (c - 1) / (2 y^2) + const, c = nu - 1/2, which a plain finite-difference
scheme resolves badly at y = 0. We therefore solve the Sturm-Liouville form directly with a conservative
finite-volume scheme (face conductances a p / h, exact cell masses of the Gamma law), symmetrised to a
tridiagonal standard eigenproblem. Natural no-flux conditions hold at r = 0 (a(0) = 0) and at the truncation r_max.

Limits: one dimension; constant diffusion for the Schrodinger map (CIR handled separately); finite domain
truncation; discretisation error O(h^2) for smooth potentials (reduced for non-smooth weights, see CIR).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats
from scipy.linalg import eigh_tridiagonal
from scipy.special import eval_genlaguerre

__all__ = [
    "Spectrum",
    "FVSpectrum",
    "schrodinger_potential",
    "solve_schrodinger",
    "solve_susy",
    "diffusion_spectrum",
    "ou_spectrum",
    "ou_exact_eigenfunction",
    "stationary_density",
    "fp_mode",
    "evolve_density",
    "density_moments",
    "ou_exact_moments",
    "cir_spectrum",
    "cir_exact_eigenfunction",
    "cir_mean_from_spectrum",
    "box_eigenvalues_exact",
    "box_survival_exact",
    "box_survival_expansion",
    "simulate_exit_times",
    "kramers_gap",
]


@dataclass(frozen=True)
class Spectrum:
    """Eigen-decomposition of H = -(s^2/2) d^2/dx^2 + V on a uniform grid.

    ``psi[:, n]`` is normalised so that sum(psi^2) * h = 1; the sign is fixed so that the right-most
    component with |psi| > 1e-3 max|psi| is positive.
    """

    x: np.ndarray
    h: float
    s: float
    bc: str
    V: np.ndarray
    eigenvalues: np.ndarray
    psi: np.ndarray


@dataclass(frozen=True)
class FVSpectrum:
    """Spectrum of -L for a 1-D generator in Sturm-Liouville form; ``f`` is L^2(p)-normalised: sum(m f^2) = 1."""

    r: np.ndarray
    faces: np.ndarray
    mass: np.ndarray
    eigenvalues: np.ndarray
    f: np.ndarray


# ----------------------------------------------------------------------------- Schrodinger construction
def schrodinger_potential(dU: Callable, d2U: Callable, s: float) -> Callable:
    """V(x) = U'(x)^2 / (2 s^2) - U''(x) / 2 for the drift mu = -U'."""
    if not s > 0:
        raise ValueError("s must be positive")
    return lambda x: np.asarray(dU(x), float) ** 2 / (2 * s**2) - np.asarray(d2U(x), float) / 2


def _fix_sign(psi: np.ndarray) -> np.ndarray:
    out = psi.copy()
    for k in range(out.shape[1]):
        col = out[:, k]
        idx = np.nonzero(np.abs(col) > 1e-3 * np.abs(col).max())[0][-1]
        if col[idx] < 0:
            out[:, k] = -col
    return out


def _grid(xl: float, xr: float, n: int, n_eigs: int, s: float, bc: str) -> tuple[float, np.ndarray]:
    if not s > 0:
        raise ValueError("s must be positive")
    if not xr > xl:
        raise ValueError("need xr > xl")
    if n < 8:
        raise ValueError("n must be at least 8")
    if bc not in ("dirichlet", "neumann"):
        raise ValueError("bc must be 'dirichlet' or 'neumann'")
    if not 1 <= n_eigs <= n:
        raise ValueError("n_eigs must be in [1, n]")
    if bc == "dirichlet":
        h = (xr - xl) / (n + 1)
        return h, xl + h * np.arange(1, n + 1)
    h = (xr - xl) / n
    return h, xl + h * (np.arange(n) + 0.5)


def solve_schrodinger(
    V: Callable | np.ndarray,
    xl: float,
    xr: float,
    n: int,
    s: float,
    n_eigs: int = 8,
    bc: str = "dirichlet",
) -> Spectrum:
    """Lowest ``n_eigs`` eigenpairs of H = -(s^2/2) d^2/dx^2 + V on [xl, xr].

    bc="dirichlet": n interior nodes x_i = xl + i h, h = (xr - xl) / (n + 1)   (psi = 0 at the ends).
    bc="neumann":   n cell centres x_i = xl + (i - 1/2) h, h = (xr - xl) / n   (psi' = 0 at the ends, reflecting).
    """
    h, x = _grid(xl, xr, n, n_eigs, s, bc)
    Vx = np.asarray(V(x), float) if callable(V) else np.asarray(V, float)
    if Vx.shape != x.shape or not np.all(np.isfinite(Vx)):
        raise ValueError("potential must be finite and match the grid")
    k = 0.5 * s**2 / h**2
    d = 2 * k + Vx
    if bc == "neumann":
        d[0] -= k
        d[-1] -= k
    e = np.full(n - 1, -k)
    w, v = eigh_tridiagonal(d, e, select="i", select_range=(0, n_eigs - 1))
    psi = _fix_sign(v / np.sqrt(h))
    return Spectrum(x=x, h=h, s=s, bc=bc, V=Vx, eigenvalues=w, psi=psi)


def solve_susy(
    U: Callable, xl: float, xr: float, n: int, s: float, n_eigs: int = 8, bc: str = "dirichlet"
) -> Spectrum:
    """Same operator as ``solve_schrodinger`` for the drift -U', discretised so the zero mode is exact.

    Off-diagonals are -(s^2/2)/h^2 as before, but the diagonal is the exponentially fitted
        d_i = (s^2 / (2 h^2)) [exp((U_i - U_{i-1})/s^2) + exp((U_i - U_{i+1})/s^2)],
    which is the symmetrised conservative FP scheme with weights P_i = exp(-2 U_i / s^2) (face weight
    sqrt(P_i P_{i+1})). It equals 2k + V + O(h^2) (so it is second order) but has psi_i = sqrt(P_i) as exact
    null vector, so lambda_0 = 0 to rounding and a tiny gap (deep double well) is not swamped by the
    O(h^2) error of lambda_0 that the plain finite-difference diagonal carries.
    Dirichlet: U is also evaluated at the two end points xl, xr. Neumann: the missing neighbour term is dropped.
    """
    h, x = _grid(xl, xr, n, n_eigs, s, bc)
    k = 0.5 * s**2 / h**2
    if bc == "dirichlet":
        xe = np.concatenate([[xl], x, [xr]])
        Ue = np.asarray(U(xe), float)
        dm = np.exp((Ue[1:-1] - Ue[:-2]) / s**2)
        dp = np.exp((Ue[1:-1] - Ue[2:]) / s**2)
    else:
        Ue = np.asarray(U(x), float)
        dm = np.zeros(n)
        dp = np.zeros(n)
        dm[1:] = np.exp((Ue[1:] - Ue[:-1]) / s**2)
        dp[:-1] = np.exp((Ue[:-1] - Ue[1:]) / s**2)
    if not (np.all(np.isfinite(dm)) and np.all(np.isfinite(dp))):
        raise ValueError("overflow in exp(dU/s^2): grid too coarse or potential too steep")
    d = k * (dm + dp)
    e = np.full(n - 1, -k)
    w, v = eigh_tridiagonal(d, e, select="i", select_range=(0, n_eigs - 1))
    psi = _fix_sign(v / np.sqrt(h))
    # effective Schrodinger potential implied by the scheme (for plotting): d_i - 2k  (+k at Neumann ends)
    Veff = d - 2 * k
    if bc == "neumann":
        Veff[0] += k
        Veff[-1] += k
    return Spectrum(x=x, h=h, s=s, bc=bc, V=Veff, eigenvalues=w, psi=psi)


def diffusion_spectrum(
    dU: Callable, d2U: Callable, s: float, xl: float, xr: float, n: int, n_eigs: int = 8, bc: str = "dirichlet"
) -> Spectrum:
    """Spectrum of the FP operator for dx = -U'(x) dt + s dW via the Schrodinger map."""
    return solve_schrodinger(schrodinger_potential(dU, d2U, s), xl, xr, n, s, n_eigs, bc)


def ou_spectrum(kappa: float, s: float, n: int, n_eigs: int = 8, half_width_sd: float = 9.0) -> Spectrum:
    """Ornstein-Uhlenbeck / Vasicek dx = -kappa x dt + s dW on [-L, L], L = half_width_sd * stationary sd.

    U = kappa x^2 / 2 gives V = kappa^2 x^2 / (2 s^2) - kappa / 2: a harmonic oscillator with
    lambda_n = n kappa exactly (hbar = 1, mass 1/s^2, frequency kappa, zero-point energy removed).
    """
    if not kappa > 0:
        raise ValueError("kappa must be positive")
    L = half_width_sd * s / np.sqrt(2 * kappa)
    return diffusion_spectrum(lambda x: kappa * x, lambda x: np.full_like(x, kappa), s, -L, L, n, n_eigs)


def ou_exact_eigenfunction(k: int, kappa: float, s: float, x: np.ndarray) -> np.ndarray:
    """Hermite function psi_k(x) = He_k(z) phi(z)^{1/2} / sqrt(k!) / sqrt(sd), z = x / sd, sd = s / sqrt(2 kappa)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    sd = s / np.sqrt(2 * kappa)
    z = np.asarray(x, float) / sd
    psi_prev = (2 * np.pi) ** -0.25 * np.exp(-(z**2) / 4) / np.sqrt(sd)
    if k == 0:
        return psi_prev
    psi_curr = z * psi_prev
    for n in range(1, k):
        psi_next = (z * psi_curr - np.sqrt(n) * psi_prev) / np.sqrt(n + 1)
        psi_prev, psi_curr = psi_curr, psi_next
    return psi_curr


# ----------------------------------------------------------------------------- FP densities and relaxation
def stationary_density(spec: Spectrum) -> np.ndarray:
    """Numerical stationary density psi_0^2 (integrates to 1 on the grid)."""
    return spec.psi[:, 0] ** 2


def fp_mode(spec: Spectrum, k: int) -> np.ndarray:
    """Fokker-Planck eigenmode sqrt(p_inf) psi_k = psi_0 psi_k (integrates to 0 for k >= 1)."""
    return spec.psi[:, 0] * spec.psi[:, k]


def evolve_density(spec: Spectrum, p0: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Evolve a density through the truncated eigen-expansion; returns shape (len(t), n) (or (n,) for scalar t).

    p(t) = psi_0 sum_n c_n exp(-lambda_n t) psi_n, c_n = h sum_i psi_n(x_i) p0(x_i) / psi_0(x_i).
    ``p0`` is the initial density on the grid (a delta at node i is ``e_i / h``). Truncation at
    ``n_eigs`` modes is exact for moments up to that order when started from a delta/Gaussian (see tests).
    """
    p0 = np.asarray(p0, float)
    ratio = p0 / spec.psi[:, 0]
    c = spec.h * spec.psi.T @ ratio
    tt = np.atleast_1d(np.asarray(t, float))
    amp = c[None, :] * np.exp(-np.outer(tt, spec.eigenvalues))
    out = (amp @ spec.psi.T) * spec.psi[:, 0][None, :]
    return out[0] if np.ndim(t) == 0 else out


def density_moments(x: np.ndarray, h: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mass, mean, variance) of a density (or rows of densities) on a uniform grid."""
    p = np.atleast_2d(p)
    x = np.asarray(x, float)
    mass = p.sum(axis=1) * h
    mean = (p * x).sum(axis=1) * h / mass
    var = (p * (x[None, :] - mean[:, None]) ** 2).sum(axis=1) * h / mass
    return mass, mean, var


def ou_exact_moments(t, kappa: float, s: float, m0: float, v0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact OU mean and variance from a Gaussian start N(m0, v0): m0 e^{-kt}, v0 e^{-2kt} + s^2/(2k)(1 - e^{-2kt})."""
    t = np.asarray(t, float)
    return m0 * np.exp(-kappa * t), v0 * np.exp(-2 * kappa * t) + s**2 / (2 * kappa) * (-np.expm1(-2 * kappa * t))


# ----------------------------------------------------------------------------- CIR (Sturm-Liouville FV)
def cir_spectrum(
    kappa: float, theta: float, sigma: float, n: int, n_eigs: int = 6, tail: float = 1e-20
) -> FVSpectrum:
    """Eigenvalues of -L for dr = kappa(theta - r)dt + sigma sqrt(r) dW on a uniform r-grid [0, r_max], n cells.

    r_max is the (1 - tail) quantile of the stationary Gamma law. Requires the Feller condition
    2 kappa theta >= sigma^2 (shape >= 1) so that r = 0 is not attainable.
    """
    if not (kappa > 0 and theta > 0 and sigma > 0):
        raise ValueError("kappa, theta, sigma must be positive")
    shape = 2 * kappa * theta / sigma**2
    if shape < 1:
        raise ValueError("Feller condition 2 kappa theta >= sigma^2 violated")
    if n < 8 or not 1 <= n_eigs <= n:
        raise ValueError("need n >= 8 and 1 <= n_eigs <= n")
    law = stats.gamma(shape, scale=sigma**2 / (2 * kappa))
    rmax = float(law.isf(tail))
    faces = np.linspace(0.0, rmax, n + 1)
    h = faces[1] - faces[0]
    r = 0.5 * (faces[:-1] + faces[1:])
    mid = law.median()
    lo, hi = faces[:-1], faces[1:]
    mass = np.where(lo < mid, law.cdf(hi) - law.cdf(lo), law.sf(lo) - law.sf(hi))
    if np.any(mass <= 0.0):
        raise ValueError("zero cell mass in cir_spectrum; reduce n or increase tail")
    a_face = 0.5 * sigma**2 * faces[1:-1]
    cond = a_face * law.pdf(faces[1:-1]) / h  # conductance at interior faces
    diag = np.zeros(n)
    diag[:-1] += cond
    diag[1:] += cond
    diag /= mass
    off = -cond / np.sqrt(mass[:-1] * mass[1:])
    w, g = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_eigs - 1))
    f = g / np.sqrt(mass)[:, None]
    for k in range(f.shape[1]):  # sign: positive at the right end (Laguerre leading coeff (-1)^k: compare with exact)
        idx = np.nonzero(np.abs(f[:, k]) > 1e-3 * np.abs(f[:, k]).max())[0][-1]
        if f[idx, k] * (-1) ** k < 0:
            f[:, k] = -f[:, k]
    return FVSpectrum(r=r, faces=faces, mass=mass, eigenvalues=w, f=f)


def cir_exact_eigenfunction(k: int, kappa: float, theta: float, sigma: float, r: np.ndarray) -> np.ndarray:
    """Laguerre polynomial L_k^{(nu-1)}(beta r), nu = 2 kappa theta / sigma^2, beta = 2 kappa / sigma^2."""
    shape = 2 * kappa * theta / sigma**2
    return eval_genlaguerre(k, shape - 1.0, 2 * kappa / sigma**2 * np.asarray(r, float))


def cir_mean_from_spectrum(spec: FVSpectrum, r0: float, t: np.ndarray) -> np.ndarray:
    """E[r_t | r_0] from the eigen-expansion E[g(r_t)] = sum_n e^{-lambda_n t} f_n(r0) <f_n, g>_p, g(r) = r.

    r0 is located by linear interpolation of each eigenfunction. Exact value: theta + (r0 - theta) e^{-kappa t}.
    """
    t = np.asarray(t, float)
    fn0 = np.array([np.interp(r0, spec.r, spec.f[:, k]) for k in range(spec.f.shape[1])])
    proj = (spec.mass[:, None] * spec.r[:, None] * spec.f).sum(axis=0)
    return (np.exp(-np.outer(t, spec.eigenvalues)) * (fn0 * proj)[None, :]).sum(axis=1)


# ----------------------------------------------------------------------------- target zone (box)
def box_eigenvalues_exact(a: float, s: float, n: int, bc: str = "neumann") -> np.ndarray:
    """Brownian motion s dW on (-a, a): lambda_n = (s^2/2)(n pi / (2a))^2, n = 0.. (Neumann) or n = 1.. (Dirichlet)."""
    k = np.arange(0, n) if bc == "neumann" else np.arange(1, n + 1)
    return 0.5 * s**2 * (k * np.pi / (2 * a)) ** 2


def box_survival_exact(t, a: float, s: float, x0: float = 0.0, terms: int = 400) -> np.ndarray:
    """Exact survival probability of BM in (-a, a) absorbed at +-a, started at x0:
    S(t) = sum_{n odd} 4/(n pi) sin(n pi (x0 + a) / (2a)) exp(-lambda_n t)."""
    t = np.atleast_1d(np.asarray(t, float))
    n = np.arange(1, 2 * terms, 2)
    lam = 0.5 * s**2 * (n * np.pi / (2 * a)) ** 2
    coef = 4 / (n * np.pi) * np.sin(n * np.pi * (x0 + a) / (2 * a))
    return (coef[None, :] * np.exp(-np.outer(t, lam))).sum(axis=1)


def box_survival_expansion(spec: Spectrum, x0: float, t) -> np.ndarray:
    """Survival from a numerical Dirichlet spectrum: S(t) = sum_n e^{-lambda_n t} psi_n(x0) h sum_i psi_n(x_i)."""
    if spec.bc != "dirichlet":
        raise ValueError("survival needs a Dirichlet (absorbing) spectrum")
    i0 = int(np.argmin(np.abs(spec.x - x0)))
    if abs(spec.x[i0] - x0) > 1e-9 * max(1.0, abs(x0)):
        raise ValueError("x0 must be a grid node")
    t = np.atleast_1d(np.asarray(t, float))
    coef = spec.psi[i0, :] * spec.psi.sum(axis=0) * spec.h
    return (coef[None, :] * np.exp(-np.outer(t, spec.eigenvalues))).sum(axis=1)


def simulate_exit_times(
    a: float,
    s: float,
    x0: float,
    horizon: float,
    dt: float,
    n_paths: int,
    rng: np.random.Generator,
    bridge: bool = True,
) -> np.ndarray:
    """First-exit times of s W from (-a, a), started at x0, by Gaussian steps (exact at the grid times).

    Between grid times a path may cross and return. With ``bridge=True`` each step that ends inside is
    killed with the Brownian-bridge crossing probability exp(-2 (a - x)(a - x') / (s^2 dt)) for each wall
    (their sum slightly over-counts only paths that could touch both walls within one step, negligible for
    a >> s sqrt(dt)); this is exact in law up to that term. With ``bridge=False`` it is plain discrete
    monitoring, whose survival is biased high (equivalent to walls pushed out by ~0.5826 s sqrt(dt)).
    Returns an array of kill times, ``inf`` for paths still alive at the horizon.
    """
    if not (a > 0 and s > 0 and dt > 0 and horizon > 0 and n_paths > 0):
        raise ValueError("a, s, dt, horizon, n_paths must be positive")
    if abs(x0) >= a:
        raise ValueError("x0 must be inside the zone")
    n_steps = int(round(horizon / dt))
    tau = np.full(n_paths, np.inf)
    alive = np.arange(n_paths)
    x = np.full(n_paths, float(x0))
    sq = s * np.sqrt(dt)
    for k in range(n_steps):
        xn = x + sq * rng.standard_normal(x.size)
        out = np.abs(xn) >= a
        if bridge:
            alive_step = ~out
            if np.any(alive_step):
                xs, xns = x[alive_step], xn[alive_step]
                pc = np.exp(-2 * (a - xs) * (a - xns) / (s**2 * dt)) + np.exp(-2 * (a + xs) * (a + xns) / (s**2 * dt))
                out[alive_step] = rng.random(xs.size) < pc
        tau[alive[out]] = (k + 1) * dt
        keep = ~out
        alive, x = alive[keep], xn[keep]
        if alive.size == 0:
            break
    return tau


# ----------------------------------------------------------------------------- Kramers
def kramers_gap(delta_u: float, s: float) -> float:
    """Kramers-type asymptotic gap for U = dU (x^2 - 1)^2 (minima at +-1, barrier dU at 0):
    lambda_1 ~ 2 r_K, r_K = sqrt(U''(1) |U''(0)|) / (2 pi) exp(-2 dU / s^2) = sqrt(32) dU / (2 pi) exp(-2 dU / s^2).
    The factor 2 is because the gap is the sum of the forward and backward hopping rates of a symmetric well.
    Asymptotic (large dU / s^2); corrections are O(s^2 / dU)."""
    return float(np.sqrt(32.0) * delta_u / np.pi * np.exp(-2.0 * delta_u / s**2))
