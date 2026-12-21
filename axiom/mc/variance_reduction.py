"""Variance reduction, randomized QMC, PCA path construction, pathwise/vibrato Greeks, and Brownian-bridge barriers."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import qmc

from axiom.mc.qmc import sobol_owen

_SQ2PI = np.sqrt(2.0 * np.pi)


def _phi(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / _SQ2PI


def halton_scrambled(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """``n`` scrambled Halton points strictly inside ``(0, 1)^dim``."""
    if n < 1 or dim < 1:
        raise ValueError("Require n >= 1 and dim >= 1")
    pts = qmc.Halton(d=dim, scramble=True, seed=seed).random(n)
    eps = 1e-12
    return np.clip(pts, eps, 1.0 - eps)


def latin_hypercube(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """``n`` Latin Hypercube samples strictly inside ``(0, 1)^dim``."""
    if n < 1 or dim < 1:
        raise ValueError("Require n >= 1 and dim >= 1")
    pts = qmc.LatinHypercube(d=dim, seed=seed).random(n)
    eps = 1e-12
    return np.clip(pts, eps, 1.0 - eps)


def pca_path_matrix(n: int, T: float = 1.0) -> np.ndarray:
    """PCA factor matrix ``A`` (n x n) with ``W(t_i) = (A z)_i``, ``C_ij = min(t_i, t_j) = (A A^T)_ij``.

    Columns are ordered by descending eigenvalue so leading QMC coordinates capture maximal path variance.
    """
    if n < 1 or T <= 0.0:
        raise ValueError("Require n >= 1 and T > 0")
    t = np.linspace(T / n, T, n)
    C = np.minimum(t[:, None], t[None, :])
    eigvals, eigvecs = np.linalg.eigh(C)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    eigvecs = eigvecs[:, idx]
    return eigvecs * np.sqrt(eigvals)[None, :]


def rqmc_estimate(
    fn: Callable[[np.ndarray], np.ndarray],
    n_points: int,
    dim: int,
    n_replicates: int = 16,
    method: str = "sobol",
    seed: int = 0,
) -> dict:
    """Randomized QMC estimate of ``E[fn(U)]`` for ``U ~ Uniform(0, 1)^dim``.

    ``method`` in ``{"sobol", "halton", "lhs", "mc"}``.
    ``fn`` takes an array of shape ``(n_points, dim)`` and returns a 1D array of shape ``(n_points,)``.
    """
    m = method.lower()
    if m not in ("sobol", "halton", "lhs", "mc"):
        raise ValueError("method must be one of 'sobol', 'halton', 'lhs', 'mc'")
    if n_points < 1 or dim < 1 or n_replicates < 2:
        raise ValueError("Require n_points >= 1, dim >= 1, n_replicates >= 2")

    is_pow2 = (n_points & (n_points - 1)) == 0
    m_pow = int(round(np.log2(n_points))) if is_pow2 else -1
    seeds = np.random.SeedSequence(seed).generate_state(n_replicates, dtype=np.uint32)
    reps = np.empty(n_replicates, dtype=float)
    for r_idx, s in enumerate(seeds):
        si = int(s)
        if m == "sobol":
            if is_pow2:
                u = sobol_owen(m_pow, dim, si)
            else:
                u = np.clip(qmc.Sobol(dim, scramble=True, seed=si).random(n_points), 1e-12, 1.0 - 1e-12)
        elif m == "halton":
            u = halton_scrambled(n_points, dim, seed=si)
        elif m == "lhs":
            u = latin_hypercube(n_points, dim, seed=si)
        else:
            u = np.clip(np.random.default_rng(si).random((n_points, dim)), 1e-12, 1.0 - 1e-12)
        vals = np.asarray(fn(u), dtype=float)
        reps[r_idx] = float(np.mean(vals))

    return {
        "mean": float(reps.mean()),
        "se": float(reps.std(ddof=1) / np.sqrt(n_replicates)),
        "replicates": reps,
        "method": m,
    }


def pathwise_bs_call(
    z: np.ndarray,
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    q: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample pathwise derivative estimators ``(delta, vega)`` for a BS European call."""
    z_a = np.asarray(z, dtype=float)
    disc = np.exp(-r * T)
    sqT = np.sqrt(T)
    ST = S0 * np.exp((r - q - 0.5 * sigma * sigma) * T + sigma * sqT * z_a)
    itm = (ST > K).astype(float)
    delta = disc * itm * (ST / S0)
    vega = disc * itm * ST * (-sigma * T + sqT * z_a)
    return delta, vega


def vibrato_digital(
    z1: np.ndarray,
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_sub: int = 16,
    q: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Giles (2009) Vibrato Monte Carlo per-sample ``(delta, vega)`` for a BS cash-or-nothing digital call.

    Splits maturity into ``T = (T - h) + h`` with ``h = T / n_sub``. ``z1`` drives the path up to ``T - h``
    and the final step is integrated analytically, eliminating the discontinuous indicator jump.
    """
    if n_sub < 1 or S0 <= 0.0 or K <= 0.0 or sigma <= 0.0 or T <= 0.0:
        raise ValueError("Require n_sub >= 1 and S0, K, sigma, T > 0")
    z_a = np.asarray(z1, dtype=float)
    h = T / n_sub
    t_pre = T - h
    sq_pre = np.sqrt(t_pre)
    sq_h = np.sqrt(h)
    disc = np.exp(-r * T)

    log_S_pre = np.log(S0) + (r - q - 0.5 * sigma * sigma) * t_pre + sigma * sq_pre * z_a
    mu_x = log_S_pre + (r - q - 0.5 * sigma * sigma) * h
    sig_x = sigma * sq_h
    d = (mu_x - np.log(K)) / sig_x
    pdf_d = _phi(d)

    delta = disc * pdf_d / (S0 * sig_x)
    dmu_dsig = -sigma * T + sq_pre * z_a
    vega = disc * pdf_d * (dmu_dsig / sig_x - d / sigma)
    return delta, vega


def bridge_barrier_call(
    z: np.ndarray,
    S0: float,
    K: float,
    B: float,
    r: float,
    sigma: float,
    T: float,
    q: float = 0.0,
    barrier_type: str = "uoc",
    seed: int = 0,
) -> tuple[float, float]:
    """Brownian-bridge continuous-monitoring barrier call price and standard error (Glasserman 2004).

    Uses the exact conditional survival probability across each time step (Rao-Blackwellized estimator).
    ``barrier_type`` in ``{"uoc", "uic", "doc", "dic"}``.
    """
    _ = seed  # kept for interface symmetry; exact survival weight needs no extra draws
    bt = barrier_type.lower()
    if bt not in ("uoc", "uic", "doc", "dic"):
        raise ValueError("barrier_type must be one of 'uoc', 'uic', 'doc', 'dic'")
    z_a = np.asarray(z, dtype=float)
    if z_a.ndim != 2 or z_a.shape[1] < 1:
        raise ValueError("z must be a 2D array of shape (n_paths, n_steps)")
    if S0 <= 0.0 or K <= 0.0 or B <= 0.0 or sigma <= 0.0 or T <= 0.0:
        raise ValueError("Require S0, K, B, sigma, T > 0")

    n_paths, n_steps = z_a.shape
    dt = T / n_steps
    var_dt = sigma * sigma * dt
    inc = (r - q - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * z_a

    x = np.empty((n_paths, n_steps + 1), dtype=float)
    x[:, 0] = np.log(S0)
    x[:, 1:] = np.log(S0) + np.cumsum(inc, axis=1)
    log_B = float(np.log(B))

    is_up = bt.startswith("u")
    is_out = bt[1] == "o"

    if (is_up and S0 >= B) or ((not is_up) and S0 <= B):
        surv = np.zeros(n_paths, dtype=float)
    else:
        xi = x[:, :-1]
        xj = x[:, 1:]
        if is_up:
            crossed = np.maximum(xi, xj) >= log_B
            exponent = -2.0 * (log_B - xi) * (log_B - xj) / var_dt
        else:
            crossed = np.minimum(xi, xj) <= log_B
            exponent = -2.0 * (xi - log_B) * (xj - log_B) / var_dt
        p_hit = np.where(crossed, 1.0, np.exp(np.minimum(exponent, 0.0)))
        surv = np.prod(1.0 - p_hit, axis=1)

    weight = surv if is_out else (1.0 - surv)
    ST = np.exp(x[:, -1])
    pay = np.exp(-r * T) * weight * np.maximum(ST - K, 0.0)
    return float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(n_paths))
