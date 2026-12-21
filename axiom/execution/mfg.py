"""Mean-field game of optimal execution with price impact from the AVERAGE trading rate (Cartea-Jaimungal style, LQ).

ALL results are SIMULATED (synthetic); the model is a stylised linear-quadratic game, not calibrated to any market.

Model. A continuum of traders i with inventory q_i (units: shares, scaled), controlled trading rate nu_i (buying > 0):
    dq_i = nu_i dt + s dW_i                      (s: idiosyncratic inventory noise; s = 0 allowed in theory, s > 0 for the FP solver)
    dS   = b nubar_t dt + sigma dW               (permanent impact driven by the population average rate nubar_t = E[nu(t, q)])
    executed price S + a nu_i                    (own temporary impact a)
Wealth + inventory value Y = X + q S:  dY = -a nu^2 dt + q dS. Each trader maximises (risk neutral in the noise, which has zero mean)
    J = E[ int_0^T ( -a nu^2 + b nubar q - phi q^2 ) dt - zeta q_T^2 ] .
(phi q^2 is the running inventory penalty, the analogue of lambda sigma^2 x^2 in Almgren-Chriss; zeta the terminal penalty.)

DERIVATION (what is derived, then verified numerically below).
HJB:  0 = h_t + sup_nu {nu h_q - a nu^2} + (s^2/2) h_qq + b nubar q - phi q^2,   h(T,q) = -zeta q^2,   nu* = h_q / (2a).
Ansatz h = h2(t) q^2 + h1(t) q + h0(t):   h2' = phi - h2^2/a,  h2(T) = -zeta;   h1' = -h2 h1/a - b nubar,  h1(T) = 0;
    h0' = -h1^2/(4a) - s^2 h2.   The noise s only enters h0, so nu* = psi q + p with psi = h2/a, p = h1/(2a) is independent of s.
Riccati: psi' = rho^2 - psi^2, rho^2 = phi/a;  with c = sqrt(a phi):  h2 = -c y,  y = tanh(rho (T-t) + atanh(zeta/c)) if zeta < c
    (coth form if zeta > c, y = 1 if zeta = c).
Mean field: nubar = E[nu*] = psi qbar + p, qbar' = nubar.  Then nubar' = psi' qbar + psi nubar + p', and p' = -psi p - kc nubar with
    kc = b/(2a), which gives  nubar' = (psi' + psi^2) qbar - kc nubar = rho^2 qbar - kc nubar. Hence the equilibrium MEAN inventory solves
        qbar'' + kc qbar' - rho^2 qbar = 0,   qbar(0) = Q0,   qbar'(T) = -(zeta/a) qbar(T)       (nubar(T) = psi(T) qbar(T) + 0)
    with closed form qbar = A e^{r+ t} + B e^{r- t}, r_pm = (-kc pm sqrt(kc^2 + 4 rho^2))/2.  The full equilibrium feedback is
        nu*(t,q) = psi(t) (q - qbar(t)) + nubar(t).
Cross-check (independent of the HJB algebra): for fixed nubar the trader at the mean solves a deterministic calculus-of-variations problem with
Euler-Lagrange 2 a q'' + b nubar - 2 phi q = 0, which with nubar = qbar' is the same ODE.
b = 0 (no coupling): qbar'' = rho^2 qbar, i.e. the Almgren-Chriss trajectory with kappa = rho = sqrt(phi/a), a = eta, phi = lambda sigma^2
(zeta -> infinity gives the liquidation boundary condition qbar(T) = 0: sinh(kappa (T-t))/sinh(kappa T)).
Crowding: kc > 0 adds a friction term kc qbar' that front-loads trading (price drifts against sellers when the crowd sells).

Numerical solution (finite differences): backward HJB on a q-grid with upwind Hamiltonian
H(D+,D-) = (max(D+,0)^2 + min(D-,0)^2)/(4a), implicit diffusion, explicit H (first order); forward density from the conservative
Fokker-Planck solver axiom.pde.fokker_planck with drift nu*(t,q) (Chang-Cooper, Crank-Nicolson, reflecting walls); nubar(t) = int nu m dq;
damped fixed-point iteration nubar <- (1-omega) nubar + omega T(nubar).

Limits: linear-quadratic, symmetric players, no common noise, nubar enters only through a linear price drift, inventory noise is
idiosyncratic; wall truncation of the q-grid; first-order accuracy of the upwind HJB scheme.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from axiom.pde import fokker_planck as fp


@dataclass(frozen=True)
class MFGParams:
    a: float = 1.0  # own temporary impact
    b: float = 0.0  # price drift per unit average rate
    phi: float = 2.0  # running inventory penalty
    zeta: float = 5.0  # terminal inventory penalty
    T: float = 1.0
    s: float = 0.15  # idiosyncratic inventory noise
    q0_mean: float = 1.0
    q0_sd: float = 0.2

    def __post_init__(self):
        if not (self.a > 0 and self.phi > 0 and self.zeta >= 0 and self.T > 0 and self.s > 0 and self.q0_sd > 0 and self.b >= 0):
            raise ValueError("need a, phi, T, s, q0_sd > 0 and zeta, b >= 0")

    @property
    def rho(self) -> float:
        return float(np.sqrt(self.phi / self.a))

    @property
    def kc(self) -> float:
        return self.b / (2 * self.a)


def psi(p: MFGParams, t: np.ndarray) -> np.ndarray:
    """psi(t) = h2/a from the closed-form Riccati solution."""
    c = np.sqrt(p.a * p.phi)
    tt = p.T - np.asarray(t, float)
    r = p.zeta / c
    if abs(r - 1) < 1e-14:
        y = np.ones_like(tt)
    elif r < 1:
        y = np.tanh(p.rho * tt + np.arctanh(r))
    else:
        y = 1.0 / np.tanh(p.rho * tt + np.arctanh(1.0 / r))
    return -p.rho * y


def closed_form(p: MFGParams, t: np.ndarray):
    """(qbar, nubar) of the mean-field equilibrium from the 2x2 boundary-value problem."""
    t = np.asarray(t, float)
    d = np.sqrt(p.kc**2 + 4 * p.rho**2)
    rp, rm = 0.5 * (-p.kc + d), 0.5 * (-p.kc - d)
    z = p.zeta / p.a
    # Scale A_tilde = A * exp(rp * T) so all exponentials have non-positive arguments:
    # A_tilde * exp(-rp * T) + B = Q0 ; A_tilde * (rp + z) + B * exp(rm * T) * (rm + z) = 0
    m = np.array([[np.exp(-rp * p.T), 1.0], [rp + z, np.exp(rm * p.T) * (rm + z)]])
    a_tilde, B = np.linalg.solve(m, [p.q0_mean, 0.0])
    ep = np.exp(-rp * (p.T - t))
    em = np.exp(rm * t)
    return a_tilde * ep + B * em, a_tilde * rp * ep + B * rm * em


def feedback(p: MFGParams, t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Closed-form equilibrium rate nu*(t,q) = psi (q - qbar) + nubar (arrays broadcast as t[:,None], q[None,:])."""
    qb, nb = closed_form(p, t)
    return psi(p, t)[:, None] * (q[None, :] - qb[:, None]) + nb[:, None]


def riccati_check(p: MFGParams, n: int = 2001) -> float:
    """Max |h2 closed form - numerical RK4 of h2' = phi - h2^2/a| (h2 = a psi)."""
    t = np.linspace(0, p.T, n)
    h = -p.zeta
    out = [h]
    ds = p.T / (n - 1)
    f = lambda h: -(p.phi - h * h / p.a)  # noqa: E731  (d h2 / d s, s = T - t)
    for _ in range(n - 1):
        k1 = f(h); k2 = f(h + 0.5 * ds * k1); k3 = f(h + 0.5 * ds * k2); k4 = f(h + ds * k3)  # noqa: E702
        h += ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(h)
    return float(np.max(np.abs(np.array(out[::-1]) - p.a * psi(p, t))))


def _hjb_backward(p: MFGParams, grid: fp.Grid, nt: int, nubar: np.ndarray):
    """Backward upwind/implicit solve. Returns the rate field nu[n, j] = (max(D+,0) + min(D-,0)) / (2a) at t_n and the value h at t=0."""
    x, dq, dt = grid.centers, grid.h, p.T / nt
    n = grid.n
    hq = -p.zeta * x**2
    nu = np.zeros((nt + 1, n))
    r = 0.5 * p.s**2 * dt / dq**2
    ab = np.zeros((3, n))
    ab[1] = 1 + 2 * r
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[1, 0] = ab[1, -1] = 1.0  # no diffusion at the edge cells
    ab[0, 1] = 0.0
    ab[2, -2] = 0.0

    def rates(h):
        dp = np.empty(n)
        dm = np.empty(n)
        dp[:-1] = (h[1:] - h[:-1]) / dq
        dp[-1] = dp[-2]
        dm[1:] = dp[:-1]
        dm[0] = dm[1]
        return (np.maximum(dp, 0) + np.minimum(dm, 0)) / (2 * p.a), (np.maximum(dp, 0) ** 2 + np.minimum(dm, 0) ** 2) / (4 * p.a)

    nu[nt], _ = rates(hq)
    for k in range(nt - 1, -1, -1):
        _, H = rates(hq)
        nb = 0.5 * (nubar[k] + nubar[k + 1])
        rhs = hq + dt * (H + p.b * nb * x - p.phi * x**2)
        hq = solve_banded((1, 1), ab, rhs, check_finite=False)
        nu[k], _ = rates(hq)
    return nu, hq


def _forward_fp(p: MFGParams, grid: fp.Grid, nt: int, nu: np.ndarray):
    dt = p.T / nt

    def mu(x, t):
        u = min(max(t / dt, 0.0), nt - 1e-12)
        n = int(u)
        w = u - n
        return np.interp(x, grid.centers, (1 - w) * nu[n] + w * nu[n + 1])

    p0 = fp.gaussian_cell_average(grid, p.q0_mean, p.q0_sd)
    res = fp.solve(mu, lambda x, t: np.full_like(x, p.s), p0, grid, p.T, nt, scheme="chang_cooper", bc="reflecting",
                   theta=0.5, rannacher=2, save_every=1)
    return res


def solve_mfg(p: MFGParams, nq: int = 200, nt: int = 400, omega: float = 0.7, tol: float = 1e-9, maxit: int = 200,
              qmin: float = -1.5, qmax: float = 3.5) -> dict:
    """Damped fixed-point iteration on nubar(t); returns the converged equilibrium and the iteration history."""
    grid = fp.Grid(qmin, qmax, nq)
    nubar = np.zeros(nt + 1)
    hist = []
    for _ in range(maxit):
        with np.errstate(all="ignore"):
            nu, _ = _hjb_backward(p, grid, nt, nubar)
        if not np.all(np.isfinite(nu)) or np.abs(nu).max() > 1e8:  # undamped iteration can diverge: report, do not hide
            hist.append(float("inf"))
            return {"converged": False, "diverged": True, "iterations": len(hist), "history": np.array(hist)}
        res = _forward_fp(p, grid, nt, nu)
        m = res.p * res.h
        mass = m.sum(axis=1)
        qbar = (m * res.x[None, :]).sum(axis=1) / mass
        nub_new = (m * nu).sum(axis=1) / mass
        diff = float(np.max(np.abs(nub_new - nubar)))
        hist.append(diff)
        nubar = (1 - omega) * nubar + omega * nub_new
        if diff < tol:
            break
    return {
        "t": res.t, "x": res.x, "p": res.p, "nu": nu, "qbar": qbar, "nubar": nubar, "nubar_map": nub_new,
        "history": np.array(hist), "converged": bool(hist[-1] < tol), "diverged": False, "iterations": len(hist),
        "max_mass_drift": res.max_mass_drift, "min_density": res.min_density,
    }


def trader_objective(p: MFGParams, t: np.ndarray, q_path: np.ndarray, nubar: np.ndarray) -> float:
    """Deterministic objective of a trader following inventory path q(t) against crowd rate nubar(t) (noise-free part of J)."""
    nu = np.gradient(q_path, t)
    f = -p.a * nu**2 + p.b * nubar * q_path - p.phi * q_path**2
    return float(np.trapezoid(f, t) - p.zeta * q_path[-1] ** 2)
