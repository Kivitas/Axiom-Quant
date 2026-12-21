"""Non-equilibrium Langevin dynamics, symplectic integrators, fluctuation theorems, Kramers rates, and 2-D Fokker-Planck.

Pure NumPy/SciPy implementations for classical statistical mechanics:

* Symplectic Hamiltonian integrators: ``stormer_verlet`` (2nd order) and ``ruth_forest_4`` (4th order Forest-Ruth / Yoshida).
* Underdamped Langevin integrator: ``baoab_simulate`` (Leimkuhler-Matthews BAOAB splitting) with First-Law work ``W`` and
  heat ``Q`` bookkeeping for driven protocols.
* Fluctuation theorems: ``jarzynski_protocol`` (Jarzynski equality and cumulant estimator) and ``crooks_test``
  (Crooks log-ratio regression and Bennett acceptance ratio ``BAR`` free-energy estimator).
* Linear response: ``fdt_response`` (fluctuation-dissipation theorem comparing integrated response to correlation decay).
* Barrier crossing: ``mfpt_ode_1d`` (exact conservative FV solution of the backward Kolmogorov ODE) and
  ``eyring_kramers_rate`` (overdamped and underdamped Kramers escape rates).
* 2-D Fokker-Planck: ``solve_fp_2d`` (sparse implicit conservative Chang-Cooper FV solver supporting non-reversible
  drift fields with non-zero stationary probability curl currents ``J_inf != 0`` and entropy production rate).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.special import expit, logsumexp

__all__ = [
    "stormer_verlet",
    "ruth_forest_4",
    "baoab_simulate",
    "jarzynski_protocol",
    "crooks_test",
    "fdt_response",
    "mfpt_ode_1d",
    "eyring_kramers_rate",
    "solve_fp_2d",
]


def _bernoulli_scalar(z: np.ndarray) -> np.ndarray:
    """Stable Bernoulli function B(z) = z / (exp(z) - 1)."""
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


# ----------------------------------------------------------------------------- symplectic integrators
def stormer_verlet(
    grad_U: Callable[[np.ndarray], np.ndarray],
    q0: np.ndarray | float,
    p0: np.ndarray | float,
    dt: float,
    n_steps: int,
    mass: float = 1.0,
) -> dict:
    """Velocity-Verlet (Stormer-Verlet) symplectic integrator for H(q, p) = p^2 / (2m) + U(q).

    Second-order accurate, time-reversible, and phase-space volume preserving (det J = 1 exactly).
    """
    if dt <= 0 or n_steps < 1 or mass <= 0:
        raise ValueError("dt, n_steps, and mass must be positive")
    q = np.array(q0, dtype=float, copy=True)
    p = np.array(p0, dtype=float, copy=True)
    if q.shape != p.shape:
        raise ValueError("q0 and p0 must have the same shape")
    q_tr = np.empty((n_steps + 1,) + q.shape, dtype=float)
    p_tr = np.empty((n_steps + 1,) + p.shape, dtype=float)
    q_tr[0], p_tr[0] = q, p
    f = -np.asarray(grad_U(q), dtype=float)
    half_dt = 0.5 * dt
    dt_over_m = dt / mass
    for k in range(1, n_steps + 1):
        p = p + half_dt * f
        q = q + dt_over_m * p
        f = -np.asarray(grad_U(q), dtype=float)
        p = p + half_dt * f
        q_tr[k], p_tr[k] = q, p
    return dict(t=np.arange(n_steps + 1, dtype=float) * dt, q=q_tr, p=p_tr)


# Forest-Ruth / Yoshida 4th-order triple-jump composition coefficients
_CBRT2 = 2.0 ** (1.0 / 3.0)
_FR_W1 = 1.0 / (2.0 - _CBRT2)
_FR_W0 = -_CBRT2 / (2.0 - _CBRT2)
_FR_C = (0.5 * _FR_W1, 0.5 * (_FR_W0 + _FR_W1), 0.5 * (_FR_W0 + _FR_W1), 0.5 * _FR_W1)
_FR_D = (_FR_W1, _FR_W0, _FR_W1)


def ruth_forest_4(
    grad_U: Callable[[np.ndarray], np.ndarray],
    q0: np.ndarray | float,
    p0: np.ndarray | float,
    dt: float,
    n_steps: int,
    mass: float = 1.0,
) -> dict:
    """Fourth-order Forest-Ruth (Yoshida) symplectic integrator for H(q, p) = p^2 / (2m) + U(q)."""
    if dt <= 0 or n_steps < 1 or mass <= 0:
        raise ValueError("dt, n_steps, and mass must be positive")
    q = np.array(q0, dtype=float, copy=True)
    p = np.array(p0, dtype=float, copy=True)
    if q.shape != p.shape:
        raise ValueError("q0 and p0 must have the same shape")
    q_tr = np.empty((n_steps + 1,) + q.shape, dtype=float)
    p_tr = np.empty((n_steps + 1,) + p.shape, dtype=float)
    q_tr[0], p_tr[0] = q, p
    inv_m = 1.0 / mass
    for k in range(1, n_steps + 1):
        q = q + (_FR_C[0] * dt * inv_m) * p
        for j in range(3):
            p = p - (_FR_D[j] * dt) * np.asarray(grad_U(q), dtype=float)
            q = q + (_FR_C[j + 1] * dt * inv_m) * p
        q_tr[k], p_tr[k] = q, p
    return dict(t=np.arange(n_steps + 1, dtype=float) * dt, q=q_tr, p=p_tr)


# ----------------------------------------------------------------------------- BAOAB Langevin integrator
def baoab_simulate(
    grad_U: Callable,
    q0: np.ndarray | float,
    p0: np.ndarray | float,
    dt: float,
    n_steps: int,
    gamma: float,
    beta: float,
    mass: float = 1.0,
    rng: np.random.Generator | None = None,
    U: Callable | None = None,
    protocol: np.ndarray | Callable[[float], float] | None = None,
    record_every: int = 1,
) -> dict:
    """Underdamped Langevin simulation via the Leimkuhler-Matthews BAOAB splitting.

    Integrates  dq = (p/m) dt,  dp = -grad U(q, lam_t) dt - gamma p dt + sqrt(2 gamma m / beta) dW.
    For harmonic potentials, BAOAB reproduces the exact canonical configurational variance for all stable ``dt``.

    When ``protocol`` is provided, ``grad_U(q, lam)`` (and ``U(q, lam)`` for exact work bookkeeping) takes the
    control parameter ``lam`` as a second argument.  ``protocol`` may be an array of length ``n_steps + 1`` or a
    callable ``lam(t)``.  Work ``W`` follows the discrete protocol increment ``U(q_k, lam_{k+1}) - U(q_k, lam_k)``
    before propagating at ``lam_{k+1}``; heat ``Q`` is the kinetic-energy change across the Ornstein-Uhlenbeck step
    ``O(dt)`` (positive = heat absorbed by the system from the thermostat).
    """
    if dt <= 0 or n_steps < 1 or gamma < 0 or beta <= 0 or mass <= 0 or record_every < 1:
        raise ValueError("invalid parameters: need dt, n_steps, beta, mass, record_every > 0 and gamma >= 0")
    rng = rng or np.random.default_rng()
    q = np.array(q0, dtype=float, copy=True)
    p = np.array(p0, dtype=float, copy=True)
    if q.shape != p.shape:
        raise ValueError("q0 and p0 must have the same shape")

    driven = protocol is not None
    if driven:
        if callable(protocol):
            lams = np.array([float(protocol(k * dt)) for k in range(n_steps + 1)], dtype=float)
        else:
            lams = np.asarray(protocol, dtype=float)
            if lams.shape != (n_steps + 1,):
                raise ValueError(f"protocol array must have shape ({n_steps + 1},), got {lams.shape}")
        grad_fn = lambda x, lam: np.asarray(grad_U(x, lam), dtype=float)
    else:
        lams = None
        grad_fn = lambda x, lam: np.asarray(grad_U(x), dtype=float)

    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt((-np.expm1(-2.0 * gamma * dt)) * mass / beta)
    half_dt = 0.5 * dt
    half_dt_over_m = 0.5 * dt / mass

    W = np.zeros_like(q, dtype=float)
    Q = np.zeros_like(q, dtype=float)
    rec_t = [0.0]
    rec_q = [q.copy()]
    rec_p = [p.copy()]
    rec_W = [W.copy()]
    rec_Q = [Q.copy()]

    lam_cur = lams[0] if driven else 0.0
    g = grad_fn(q, lam_cur)

    for k in range(1, n_steps + 1):
        if driven:
            lam_next = lams[k]
            if U is not None:
                W = W + (np.asarray(U(q, lam_next), dtype=float) - np.asarray(U(q, lam_cur), dtype=float))
            lam_cur = lam_next
            g = grad_fn(q, lam_cur)
        # B(dt/2)
        p = p - half_dt * g
        # A(dt/2)
        q = q + half_dt_over_m * p
        # O(dt)
        ke_before = 0.5 * (p**2) / mass
        p = c1 * p + c2 * rng.standard_normal(p.shape)
        ke_after = 0.5 * (p**2) / mass
        Q = Q + (ke_after - ke_before)
        # A(dt/2)
        q = q + half_dt_over_m * p
        # B(dt/2)
        g = grad_fn(q, lam_cur)
        p = p - half_dt * g

        if k % record_every == 0 or k == n_steps:
            rec_t.append(k * dt)
            rec_q.append(q.copy())
            rec_p.append(p.copy())
            rec_W.append(W.copy())
            rec_Q.append(Q.copy())

    return dict(
        t=np.array(rec_t, dtype=float),
        q=np.array(rec_q, dtype=float),
        p=np.array(rec_p, dtype=float),
        work=np.array(rec_W, dtype=float),
        heat=np.array(rec_Q, dtype=float),
        total_work=W,
        total_heat=Q,
    )


# ----------------------------------------------------------------------------- Jarzynski & Crooks / BAR
def jarzynski_protocol(
    U: Callable[[np.ndarray, float], np.ndarray],
    grad_U: Callable[[np.ndarray, float], np.ndarray],
    q_init: np.ndarray,
    p_init: np.ndarray,
    lam_schedule: np.ndarray,
    dt: float,
    gamma: float,
    beta: float,
    mass: float = 1.0,
    rng: np.random.Generator | None = None,
    steps_per_lam: int = 1,
) -> dict:
    """Drive an ensemble along ``lam_schedule`` using BAOAB and evaluate the Jarzynski free-energy estimator.

    Returns ``W`` (per-trajectory work), ``dF_jarz = -(1/beta) ln <exp(-beta W)>``, ``dF_cum`` (2nd-order cumulant
    approximation ``<W> - beta Var(W) / 2``, exact when ``W`` is Gaussian), and final phase-space coordinates.
    """
    lam_schedule = np.asarray(lam_schedule, dtype=float)
    if lam_schedule.ndim != 1 or lam_schedule.size < 2:
        raise ValueError("lam_schedule must be a 1-D array with at least 2 points")
    if steps_per_lam < 1:
        raise ValueError("steps_per_lam must be >= 1")
    rng = rng or np.random.default_rng()

    # Build step-level protocol holding each new lambda for steps_per_lam steps
    prot = np.concatenate([[lam_schedule[0]], np.repeat(lam_schedule[1:], steps_per_lam)])
    n_steps = prot.size - 1
    sim = baoab_simulate(
        grad_U, q_init, p_init, dt, n_steps, gamma, beta, mass=mass, rng=rng, U=U, protocol=prot, record_every=n_steps
    )
    W = np.asarray(sim["total_work"], dtype=float).ravel()
    dF_jarz = float(-(logsumexp(-beta * W) - np.log(W.size)) / beta)
    dF_cum = float(W.mean() - 0.5 * beta * W.var(ddof=1)) if W.size > 1 else float(W.mean())
    return dict(
        W=W,
        dF_jarz=dF_jarz,
        dF_cum=dF_cum,
        q_final=sim["q"][-1],
        p_final=sim["p"][-1],
        heat=np.asarray(sim["total_heat"], dtype=float).ravel(),
    )


def crooks_test(W_F: np.ndarray, W_R: np.ndarray, beta: float, n_bins: int = 30) -> dict:
    """Crooks fluctuation theorem check and Bennett acceptance ratio (BAR) free-energy estimator.

    Convention: forward protocol switches ``A -> B`` with ``dF = F_B - F_A``; reverse protocol switches ``B -> A``.
    Crooks relation: ``ln [P_F(W) / P_R(-W)] = beta (W - dF)``.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    W_F = np.asarray(W_F, dtype=float).ravel()
    W_R = np.asarray(W_R, dtype=float).ravel()
    if W_F.size < 2 or W_R.size < 2:
        raise ValueError("need at least 2 forward and 2 reverse work samples")

    nF, nR = W_F.size, W_R.size
    C = float(np.log(nF / nR))
    dF_jarz_F = float(-(logsumexp(-beta * W_F) - np.log(nF)) / beta)
    dF_jarz_R = float((logsumexp(-beta * W_R) - np.log(nR)) / beta)

    def bar_residual(dF: float) -> float:
        return float(np.sum(expit(-beta * (W_F - dF) + C)) - np.sum(expit(-beta * (W_R + dF) - C)))

    # Bracket guaranteed by strict monotonicity of bar_residual in dF
    lo = min(float(W_F.min()), float(-W_R.max())) - 5.0 / beta
    hi = max(float(W_F.max()), float(-W_R.min())) + 5.0 / beta
    while bar_residual(lo) > 0:
        lo -= 10.0 / beta
    while bar_residual(hi) < 0:
        hi += 10.0 / beta
    dF_bar = float(brentq(bar_residual, lo, hi, xtol=1e-12))

    # Bennett asymptotic variance (for uncorrelated samples)
    fF = expit(-beta * (W_F - dF_bar) + C)
    fR = expit(-beta * (W_R + dF_bar) - C)
    denom = (np.sum(fF * (1.0 - fF)) + np.sum(fR * (1.0 - fR)))
    if denom > 0:
        var_bar = (
            np.sum(fF**2) / np.sum(fF) ** 2
            + np.sum(fR**2) / np.sum(fR) ** 2
            - 1.0 / nF
            - 1.0 / nR
        ) / (beta**2)
        bar_err = float(np.sqrt(max(0.0, var_bar)))
    else:
        bar_err = float("nan")

    # Histogram log-ratio in overlapping region of W_F and -W_R
    neg_WR = -W_R
    ov_lo = max(float(W_F.min()), float(neg_WR.min()))
    ov_hi = min(float(W_F.max()), float(neg_WR.max()))
    if ov_hi > ov_lo:
        edges = np.linspace(ov_lo, ov_hi, n_bins + 1)
        cF, _ = np.histogram(W_F, bins=edges)
        cR, _ = np.histogram(neg_WR, bins=edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        valid = (cF >= 5) & (cR >= 5)
        if np.sum(valid) >= 2:
            pF = cF[valid] / nF
            pR = cR[valid] / nR
            lr = np.log(pF / pR)
            xc = centers[valid]
            w = 1.0 / (1.0 / cF[valid] + 1.0 / cR[valid])
            A = np.stack([xc, np.ones_like(xc)], axis=1)
            cov = np.linalg.inv(A.T @ (A * w[:, None]))
            slope, intercept = cov @ (A.T @ (w * lr))
            dF_cross = float(-intercept / slope) if slope != 0 else float("nan")
            lr_hat = slope * xc + intercept
            ss_res = float(np.sum((lr - lr_hat) ** 2))
            ss_tot = float(np.sum((lr - lr.mean()) ** 2))
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        else:
            xc, lr, slope, intercept, dF_cross, r2 = np.array([]), np.array([]), np.nan, np.nan, np.nan, np.nan
    else:
        xc, lr, slope, intercept, dF_cross, r2 = np.array([]), np.array([]), np.nan, np.nan, np.nan, np.nan

    return dict(
        dF_bar=dF_bar,
        bar_err=bar_err,
        dF_jarz_F=dF_jarz_F,
        dF_jarz_R=dF_jarz_R,
        bin_centers=xc,
        log_ratio=lr,
        slope=float(slope),
        intercept=float(intercept),
        r2=float(r2),
        dF_cross=dF_cross,
    )


# ----------------------------------------------------------------------------- Fluctuation-Dissipation Theorem
def fdt_response(
    grad_U: Callable[[np.ndarray], np.ndarray],
    q_eq: np.ndarray,
    p_eq: np.ndarray,
    h_eps: float,
    dt: float,
    n_steps: int,
    gamma: float,
    beta: float,
    mass: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Linear response ``chi(t)`` vs equilibrium correlation ``beta (C(0) - C(t))`` (FDT check).

    Uses common random numbers across unperturbed (``h = 0``), ``+h_eps``, and ``-h_eps`` BAOAB trajectories
    starting from equilibrium samples ``(q_eq, p_eq)`` with perturbation ``U_h(q) = U(q) - h q``.
    In equilibrium, ``chi(t) = beta * (C(0) - C(t))`` so the FDT ratio equals 1 for all ``t > 0``.
    """
    if h_eps <= 0:
        raise ValueError("h_eps must be positive")
    rng = rng or np.random.default_rng()
    seed_state = rng.integers(0, 2**63 - 1)
    q_eq = np.asarray(q_eq, dtype=float)
    p_eq = np.asarray(p_eq, dtype=float)

    s0 = baoab_simulate(grad_U, q_eq, p_eq, dt, n_steps, gamma, beta, mass=mass, rng=np.random.default_rng(seed_state))
    sp = baoab_simulate(
        lambda q: np.asarray(grad_U(q), dtype=float) - h_eps,
        q_eq, p_eq, dt, n_steps, gamma, beta, mass=mass, rng=np.random.default_rng(seed_state),
    )
    sm = baoab_simulate(
        lambda q: np.asarray(grad_U(q), dtype=float) + h_eps,
        q_eq, p_eq, dt, n_steps, gamma, beta, mass=mass, rng=np.random.default_rng(seed_state),
    )

    chi = ((sp["q"] - sm["q"]) / (2.0 * h_eps)).mean(axis=tuple(range(1, sp["q"].ndim)))
    q0_c = s0["q"][0] - s0["q"][0].mean()
    qt_c = s0["q"] - s0["q"].mean(axis=tuple(range(1, s0["q"].ndim)), keepdims=True)
    C = (qt_c * q0_c[None, ...]).mean(axis=tuple(range(1, s0["q"].ndim)))
    chi_fdt = beta * (C[0] - C)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(chi_fdt) > 1e-12, chi / chi_fdt, np.nan)
    return dict(t=s0["t"], chi=chi, C=C, chi_fdt=chi_fdt, ratio=ratio)


# ----------------------------------------------------------------------------- MFPT ODE & Eyring-Kramers
def mfpt_ode_1d(
    U: Callable[[np.ndarray], np.ndarray],
    x_min: float,
    x_max: float,
    n: int,
    D: float,
    absorb: str = "right",
) -> dict:
    """Solve the 1-D Mean First Passage Time ODE  D e^{U/D} d/dx (e^{-U/D} tau') = -1  by conservative finite volumes.

    ``absorb`` in ``{"right", "left", "both"}`` selects absorbing wall(s); any non-absorbing wall is reflecting
    (zero-flux, ``tau' = 0``).  Uses log-weight shifting so arbitrarily deep barriers remain well-conditioned.
    """
    if not (x_max > x_min) or n < 4 or D <= 0:
        raise ValueError("need x_max > x_min, n >= 4, and D > 0")
    if absorb not in ("right", "left", "both"):
        raise ValueError("absorb must be 'right', 'left', or 'both'")
    h = (x_max - x_min) / n
    faces = np.linspace(x_min, x_max, n + 1)
    xc = 0.5 * (faces[:-1] + faces[1:])
    Uc = np.asarray(U(xc), dtype=float)
    Uf = np.asarray(U(faces), dtype=float)
    # Shift by min(U) for exact cancellation without overflow; use log-space scaling for cell equations
    U0 = min(float(Uc.min()), float(Uf.min()))
    Uc = Uc - U0
    Uf = Uf - U0

    # At cell i: (D/h^2) [ exp(-(U_{i+1/2}-U_i)/D) (tau_{i+1}-tau_i) - exp(-(U_{i-1/2}-U_i)/D) (tau_i-tau_{i-1}) ] = -1
    # Equiv: multiply cell i by exp(-U_i/D) -> symmetric tridiagonal M with conductance c_f = (D/h^2) exp(-U_f/D)
    # To avoid underflow when U_i >> D, solve the unsymmetric M-matrix form directly!
    k = D / (h * h)
    # Face exponents relative to left and right cell centers (for deep barriers, use log-weight exact harmonic mean or midpoint)
    # Use Chang-Cooper-consistent exact flux: tau' = (tau_R - tau_L) / h weighted by 1 / mean(exp(U/D))
    # For cell i, flux_R = D / h * (tau_{i+1} - tau_i) / (0.5*(exp((U_R-U_f)/D) ...))
    # Standard Sturm-Liouville form with U at faces is exact to O(h^2):
    dU_r = np.clip((Uf[1:-1] - Uc[:-1]) / D, -700.0, 700.0)
    dU_l = np.clip((Uf[1:-1] - Uc[1:]) / D, -700.0, 700.0)
    up = k * np.exp(-dU_r)  # coefficient of tau_{i+1} in eq i
    lo = k * np.exp(-dU_l)  # coefficient of tau_{i-1} in eq i

    diag = np.zeros(n, dtype=float)
    upper = np.zeros(n, dtype=float)
    lower = np.zeros(n, dtype=float)
    diag[:-1] -= up
    diag[1:] -= lo
    upper[:-1] = up
    lower[1:] = lo

    # Absorbing boundaries at x_min (face 0) / x_max (face n): ghost tau_ghost = -tau_edge (midpoint = 0, O(h^2))
    if absorb in ("left", "both"):
        c_left = 2.0 * k * np.exp(-np.clip((Uf[0] - Uc[0]) / D, -700.0, 700.0))
        diag[0] -= c_left
    if absorb in ("right", "both"):
        c_right = 2.0 * k * np.exp(-np.clip((Uf[-1] - Uc[-1]) / D, -700.0, 700.0))
        diag[-1] -= c_right

    ab = np.zeros((3, n), dtype=float)
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]
    rhs = np.full(n, -1.0, dtype=float)
    tau = solve_banded((1, 1), ab, rhs)
    return dict(x=xc, tau=tau)


def eyring_kramers_rate(
    U_well: float,
    U_saddle: float,
    d2U_well: float,
    d2U_saddle: float,
    D: float,
    gamma: float | None = None,
    mass: float = 1.0,
) -> float:
    """Eyring-Kramers escape rate over a 1-D smooth barrier.

    * Overdamped (``gamma is None``): ``dx = -U'(x) dt + sqrt(2 D) dW`` gives
      ``k = sqrt(U''(x_w) |U''(x_s)|) / (2 pi) * exp(-(U_s - U_w) / D)``.
    * Underdamped (``gamma is not None``): ``dq = (p/m) dt, dp = -U'(q) dt - gamma p dt + sqrt(2 gamma m D) dW`` gives
      ``k = (omega_w / (2 pi omega_s)) * (sqrt(gamma^2/4 + omega_s^2) - gamma/2) * exp(-(U_s - U_w) / D)``.
    """
    if D <= 0 or mass <= 0:
        raise ValueError("D and mass must be positive")
    if d2U_well <= 0 or d2U_saddle >= 0:
        raise ValueError("need d2U_well > 0 and d2U_saddle < 0")
    dU = U_saddle - U_well
    if dU < 0:
        raise ValueError("need U_saddle >= U_well")
    boltz = float(np.exp(-dU / D))
    if gamma is None:
        return float(np.sqrt(d2U_well * abs(d2U_saddle)) / (2.0 * np.pi) * boltz)
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    omega_w = np.sqrt(d2U_well / mass)
    omega_s = np.sqrt(abs(d2U_saddle) / mass)
    pref = (omega_w / (2.0 * np.pi * omega_s)) * (np.sqrt(0.25 * gamma**2 + omega_s**2) - 0.5 * gamma)
    return float(pref * boltz)


# ----------------------------------------------------------------------------- 2-D Fokker-Planck (sparse FV)
def solve_fp_2d(
    drift_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    D: float | tuple[float, float],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    nx: int,
    ny: int,
    p0: np.ndarray,
    dt: float,
    n_steps: int,
    scheme: str = "chang_cooper",
) -> dict:
    """Sparse implicit backward-Euler finite-volume solver for the 2-D Fokker-Planck equation.

    Solves  dp/dt = -div(J),  J = f(x, y) p - D grad p  on ``[xmin, xmax] x [ymin, ymax]`` with reflecting (zero-flux)
    walls.  Supports non-reversible drift fields ``f`` so the stationary state can sustain non-zero curl currents
    ``J_inf != 0`` and positive entropy production rate ``EPR = int |J|^2 / (D p) dx dy``.

    ``p0`` has shape ``(nx, ny)`` matching ``meshgrid(x, y, indexing="ij")``.
    """
    if not (xmax > xmin and ymax > ymin and nx >= 4 and ny >= 4 and dt > 0 and n_steps >= 1):
        raise ValueError("invalid domain, grid, or time-stepping parameters")
    if scheme not in ("chang_cooper", "central"):
        raise ValueError("scheme must be 'chang_cooper' or 'central'")
    if isinstance(D, tuple):
        Dx, Dy = float(D[0]), float(D[1])
    else:
        Dx = Dy = float(D)
    if Dx <= 0 or Dy <= 0:
        raise ValueError("diffusivity D must be positive")
    p0 = np.asarray(p0, dtype=float)
    if p0.shape != (nx, ny):
        raise ValueError(f"p0 must have shape ({nx}, {ny}), got {p0.shape}")

    hx = (xmax - xmin) / nx
    hy = (ymax - ymin) / ny
    xf = np.linspace(xmin, xmax, nx + 1)
    yf = np.linspace(ymin, ymax, ny + 1)
    xc = xmin + (np.arange(nx) + 0.5) * hx
    yc = ymin + (np.arange(ny) + 0.5) * hy

    # Interior x-faces: (nx - 1, ny); interior y-faces: (nx, ny - 1)
    XX_x, YY_x = np.meshgrid(xf[1:-1], yc, indexing="ij")
    fx_int, _ = drift_fn(XX_x, YY_x)
    fx_int = np.asarray(fx_int, dtype=float)

    XX_y, YY_y = np.meshgrid(xc, yf[1:-1], indexing="ij")
    _, fy_int = drift_fn(XX_y, YY_y)
    fy_int = np.asarray(fy_int, dtype=float)

    if scheme == "chang_cooper":
        lam_x = fx_int * hx / Dx
        Fl_x = _bernoulli_scalar(-lam_x) * (Dx / hx)
        Fr_x = -_bernoulli_scalar(lam_x) * (Dx / hx)
        lam_y = fy_int * hy / Dy
        Fl_y = _bernoulli_scalar(-lam_y) * (Dy / hy)
        Fr_y = -_bernoulli_scalar(lam_y) * (Dy / hy)
    else:
        Fl_x = 0.5 * fx_int + Dx / hx
        Fr_x = 0.5 * fx_int - Dx / hx
        Fl_y = 0.5 * fy_int + Dy / hy
        Fr_y = 0.5 * fy_int - Dy / hy

    # Cell index idx(i, j) = i * ny + j
    N = nx * ny
    idx = np.arange(N, dtype=np.int32).reshape(nx, ny)
    rows, cols, vals = [], [], []

    # x-fluxes across interior faces between (i, j) and (i+1, j)
    il, ir = idx[:-1, :].ravel(), idx[1:, :].ravel()
    flx, frx = Fl_x.ravel() / hx, Fr_x.ravel() / hx
    # dp_L/dt -= J_x/hx, dp_R/dt += J_x/hx
    rows.extend([il, il, ir, ir])
    cols.extend([il, ir, il, ir])
    vals.extend([-flx, -frx, flx, frx])

    # y-fluxes across interior faces between (i, j) and (i, j+1)
    ib, it = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    fly, fry = Fl_y.ravel() / hy, Fr_y.ravel() / hy
    rows.extend([ib, ib, it, it])
    cols.extend([ib, it, ib, it])
    vals.extend([-fly, -fry, fly, fry])

    L = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)
    ).tocsc()
    A = (sparse.eye(N, format="csc") - dt * L).tocsc()
    lu = splu(A)

    area = hx * hy
    p = p0.ravel().copy()
    mass = np.empty(n_steps + 1, dtype=float)
    mass[0] = float(p.sum() * area)
    pmin = float(p.min())
    for k in range(1, n_steps + 1):
        p = lu.solve(p)
        mass[k] = float(p.sum() * area)
        pmin = min(pmin, float(p.min()))

    p_final = p.reshape(nx, ny)
    # Face currents Jx (nx-1, ny) and Jy (nx, ny-1), zero on boundary walls
    Jx_face = np.zeros((nx + 1, ny), dtype=float)
    Jx_face[1:-1, :] = Fl_x * p_final[:-1, :] + Fr_x * p_final[1:, :]
    Jy_face = np.zeros((nx, ny + 1), dtype=float)
    Jy_face[:, 1:-1] = Fl_y * p_final[:, :-1] + Fr_y * p_final[:, 1:]
    Jx_c = 0.5 * (Jx_face[:-1, :] + Jx_face[1:, :])
    Jy_c = 0.5 * (Jy_face[:, :-1] + Jy_face[:, 1:])

    # Discrete curl dJy/dx - dJx/dy on interior cells
    curl_J = np.zeros((nx, ny), dtype=float)
    curl_J[1:-1, 1:-1] = (Jy_c[2:, 1:-1] - Jy_c[:-2, 1:-1]) / (2.0 * hx) - (
        Jx_c[1:-1, 2:] - Jx_c[1:-1, :-2]
    ) / (2.0 * hy)

    # Steady-state entropy production rate int (Jx^2/Dx + Jy^2/Dy) / p dx dy
    safe_p = np.where(p_final > 1e-15, p_final, np.inf)
    epr = float(np.sum((Jx_c**2 / Dx + Jy_c**2 / Dy) / safe_p) * area)

    return dict(
        x=xc,
        y=yc,
        hx=hx,
        hy=hy,
        t=np.arange(n_steps + 1, dtype=float) * dt,
        p=p_final,
        p_final=p_final,
        Jx_c=Jx_c,
        Jy_c=Jy_c,
        curl_J=curl_J,
        mass=mass,
        max_mass_drift=float(np.max(np.abs(mass - mass[0]))),
        min_density=pmin,
        epr=epr,
    )
