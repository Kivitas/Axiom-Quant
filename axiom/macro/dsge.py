"""Small New-Keynesian DSGE model: solution (QZ and closed form), state space, IRFs, Kalman likelihood, Bayesian setup.

Model (log-linearised around a zero-inflation steady state, QUARTERLY percent units)
-------------------------------------------------------------------------------
    IS curve   x_t  = E_t x_{t+1} - (1/sigma) (i_t - E_t pi_{t+1}) + d_t          d_t = rho_d d_{t-1} + sd_d e^d_t
    NKPC       pi_t = beta E_t pi_{t+1} + kappa x_t + s_t                         s_t = rho_s s_{t-1} + sd_s e^s_t
    Policy     i_t  = rho_i i_{t-1} + (1 - rho_i)(phi_pi pi_t + phi_x x_t) + m_t  m_t = rho_m m_{t-1} + sd_m e^m_t

x = output gap (percent), pi = inflation, i = nominal rate (both quarterly, percent deviations from steady state).
d = demand (preference / natural-rate) shock, s = cost-push shock, m = monetary policy shock, e ~ iid N(0,1).
beta is calibrated (0.99); it is not separately identified from the steady-state real rate.

Solution methods
----------------
1. ``gensys`` / ``solve_qz``: Sims (2002) generalised-Schur (QZ) solution of  G0 y_t = G1 y_{t-1} + Psi e_t + Pi eta_t
   for y = (x, pi, i, d, s, m, E_t x_{t+1}, E_t pi_{t+1}); existence and uniqueness flags ``eu`` = Blanchard-Kahn
   counting (number of unstable generalised eigenvalues = number of expectational errors = 2).
2. ``policy``: closed-form method of undetermined coefficients.  Every solution has x_t = a_x i_{t-1} + c_x . z_t, etc.,
   where the persistence lambda of i_t in i_{t-1} is the unique stable root of the cubic
       F(lambda) = (lambda - rho_i) D(lambda) + (1 - rho_i) lambda (phi_pi kappa + phi_x (1 - beta lambda)),
       D(lambda) = sigma (1 - lambda)(1 - beta lambda) - kappa lambda,
   and the shock coefficients solve small linear systems.  Determinacy <=> exactly one root of F inside the unit
   circle (checked against QZ in the tests).  This version is written in jax so the likelihood is differentiable:
   the root is located with an eigenvalue call (gradient stopped) followed by one Newton step, which gives the exact
   implicit-function derivative d lambda / d theta = -F_theta / F_lambda.
3. No-persistence special case (rho_i = rho_d = rho_s = rho_m = 0): x = (sigma d - phi_pi s - m)/(sigma + phi_x + kappa phi_pi),
   pi = kappa x + s, i = phi_pi pi + phi_x x + m  (``static_solution``).

State space (for the likelihood): alpha_t = (i_{t-1}, d_t, s_t, m_t, x_{t-1}), alpha_{t+1} = T alpha_t + R e_{t+1},
observables y_t = (GDP growth, annualised inflation, annualised policy rate):
    dy_t = gamma + x_t - x_{t-1},   pi_t^obs = pi_a + 4 pi_t,   i_t^obs = pi_a + r_a + 4 i_t.
Three shocks drive three observables, so there is no stochastic singularity and no measurement error is added.

Limits: log-linearisation (no ZLB, no state-dependence), a 3-equation toy (no capital, no labour market, no
wage/price indexation, no trend shocks), exactly-identified-looking structure with only 3 shocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg as sla

if TYPE_CHECKING:
    from axiom.bayes.hmc import Target

jax = None
jnp = None
jstats = None


def _require_jax():
    """Lazily import jax, jax.numpy, and jax.scipy.stats on first use."""
    global jax, jnp, jstats
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp
        from jax.scipy import stats as _jstats

        _jax.config.update("jax_enable_x64", True)
        jax, jnp, jstats = _jax, _jnp, _jstats
    return jax, jnp, jstats

BETA = 0.99
NAMES = [
    "sigma", "kappa", "phi_pi", "phi_x", "rho_i", "rho_d", "rho_s", "rho_m",
    "sd_d", "sd_s", "sd_m", "gamma", "pi_a", "r_a",
]  # fmt: skip
STRUCT = NAMES[:11]
VARS = ["x", "pi", "i"]
SHOCKS = ["demand", "cost-push", "monetary"]
NP = len(NAMES)


# ---------------------------------------------------------------------------------------- analytic helpers
def taylor_principle_holds(kappa: float, phi_pi: float, phi_x: float, beta: float = BETA) -> bool:
    """Analytic determinacy condition for the simple rule (Woodford 2003): kappa (phi_pi - 1) + (1 - beta) phi_x > 0."""
    return bool(kappa * (phi_pi - 1.0) + (1.0 - beta) * phi_x > 0.0)


def static_solution(sigma, kappa, phi_pi, phi_x, sd_d=1.0, sd_s=1.0, sd_m=1.0) -> np.ndarray:
    """Closed form for rho_i = rho_d = rho_s = rho_m = 0: matrix C[var, shock] of responses to unit-sd shocks."""
    den = sigma + phi_x + kappa * phi_pi
    cx = np.array([sigma / den * sd_d, -phi_pi / den * sd_s, -1.0 / den * sd_m])
    cp = np.array([kappa * cx[0], kappa * cx[1] + sd_s, kappa * cx[2]])
    ci = phi_pi * cp + phi_x * cx + np.array([0.0, 0.0, sd_m])
    return np.vstack([cx, cp, ci])


# ---------------------------------------------------------------------------------------- QZ (Sims gensys)
def gensys(g0, g1, psi, pi, div: float = 1.0 + 1e-8, tol: float = 1e-8):
    """Sims (2002) gensys without constant.  Returns (G1, impact, eu, eig) with eu = [existence, uniqueness]."""
    n = g0.shape[0]
    stable = lambda a, b: np.abs(b) < div * np.abs(a)  # noqa: E731  Sims root = beta/alpha
    AA, BB, alpha, beta, Q, Z = sla.ordqz(g0, g1, sort=stable, output="complex")
    nstab = int(np.sum(np.abs(beta) < div * np.abs(alpha)))
    nun = n - nstab
    q = Q.conj().T
    q1, q2 = q[:nstab], q[nstab:]
    eta1, eta2 = q1 @ pi, q2 @ pi
    eig = np.where(np.abs(alpha) > 0, beta / np.where(alpha == 0, 1, alpha), np.inf)

    def svd_r(M):
        if M.size == 0:
            return np.zeros((M.shape[0], 0)), np.zeros(0), np.zeros((M.shape[1], 0))
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        k = s > tol * max(1.0, s.max())
        return U[:, k], s[k], Vh.conj().T[:, k]

    ue, de, ve = svd_r(eta2)
    ue1, de1, ve1 = svd_r(eta1)
    resid = np.linalg.norm(q2 @ psi - ue @ ue.conj().T @ (q2 @ psi)) if nun > 0 else 0.0
    exist = resid < tol * max(1.0, float(np.linalg.norm(q2 @ psi))) if nun > 0 else True
    unique = bool(ve1.shape[1] == 0 or np.linalg.norm(ve1 - ve @ ve.conj().T @ ve1) < tol * n)
    eu = [int(exist), int(unique)]
    if nun > 0 and de.size > 0:
        mid = ue @ np.diag(1.0 / de) @ ve.conj().T @ ve1 @ np.diag(de1) @ ue1.conj().T
        tmat = np.hstack([np.eye(nstab), -mid.conj().T])
    else:
        tmat = np.hstack([np.eye(nstab), np.zeros((nstab, nun))])
    G0 = np.vstack([tmat @ AA, np.hstack([np.zeros((nun, nstab)), np.eye(nun)])])
    G1m = np.vstack([tmat @ BB, np.zeros((nun, n))])
    G0I = np.linalg.inv(G0)
    G1s = G0I @ G1m
    impact = G0I @ np.vstack([tmat @ q @ psi, np.zeros((nun, psi.shape[1]))])
    G1o = np.real(Z @ G1s @ Z.conj().T)
    imp = np.real(Z @ impact)
    return G1o, imp, eu, eig


def sims_matrices(sigma, kappa, phi_pi, phi_x, rho_i, rho_d, rho_s, rho_m, sd_d, sd_s, sd_m, beta=BETA):
    """Matrices (G0, G1, Psi, Pi) of the canonical form; y = (x, pi, i, d, s, m, Ex, Epi)."""
    g0 = np.zeros((8, 8))
    g1 = np.zeros((8, 8))
    psi = np.zeros((8, 3))
    pi = np.zeros((8, 2))
    # IS: x - Ex + (i - Epi)/sigma - d = 0
    g0[0, [0, 6, 2, 7, 3]] = [1.0, -1.0, 1.0 / sigma, -1.0 / sigma, -1.0]
    # NKPC: pi - beta Epi - kappa x - s = 0
    g0[1, [1, 7, 0, 4]] = [1.0, -beta, -kappa, -1.0]
    # Rule: i - (1-rho_i)(phi_pi pi + phi_x x) - m = rho_i i_{t-1}
    g0[2, [2, 1, 0, 5]] = [1.0, -(1 - rho_i) * phi_pi, -(1 - rho_i) * phi_x, -1.0]
    g1[2, 2] = rho_i
    for r, (col, rho, sd, k) in enumerate([(3, rho_d, sd_d, 0), (4, rho_s, sd_s, 1), (5, rho_m, sd_m, 2)], start=3):
        g0[r, col] = 1.0
        g1[r, col] = rho
        psi[r, k] = sd
    # expectation definitions: x_t = Ex_{t-1} + eta_x ; pi_t = Epi_{t-1} + eta_pi
    g0[6, 0] = 1.0
    g1[6, 6] = 1.0
    pi[6, 0] = 1.0
    g0[7, 1] = 1.0
    g1[7, 7] = 1.0
    pi[7, 1] = 1.0
    return g0, g1, psi, pi


def solve_qz(theta: np.ndarray | dict, beta: float = BETA) -> dict:
    """QZ solution y_t = G1 y_{t-1} + impact e_t (valid when eu == [1, 1]); y = (x, pi, i, d, s, m, Ex, Epi)."""
    th = _as_vec(theta)
    g0, g1, psi, pi = sims_matrices(*th[:11], beta=beta)
    G1, imp, eu, eig = gensys(g0, g1, psi, pi)
    return dict(G1=G1, impact=imp, eu=eu, eig=eig, matrices=(g0, g1, psi, pi))


def model_residuals(theta, sol: dict, n: int = 200, seed: int = 0, beta: float = BETA) -> float:
    """Max abs residual of the three behavioural equations along a simulated path of the QZ solution."""
    th = _as_vec(theta)
    sigma, kappa, phi_pi, phi_x, rho_i = th[0], th[1], th[2], th[3], th[4]
    G1, imp = sol["G1"], sol["impact"]
    rng = np.random.default_rng(seed)
    y = np.zeros(8)
    worst = 0.0
    for _ in range(n):
        yprev = y
        y = G1 @ yprev + imp @ rng.standard_normal(3)
        x, p, i, d, s, m = y[:6]
        Ex, Ep = (G1 @ y)[[0, 1]]  # E_t y_{t+1} = G1 y_t because E e_{t+1} = 0
        r1 = x - (Ex - (i - Ep) / sigma + d)
        r2 = p - (beta * Ep + kappa * x + s)
        r3 = i - (rho_i * yprev[2] + (1 - rho_i) * (phi_pi * p + phi_x * x) + m)
        worst = max(worst, abs(r1), abs(r2), abs(r3))
    return float(worst)


# ---------------------------------------------------------------------------------------- closed form (jax)
def _as_vec(theta) -> np.ndarray:
    return np.asarray(theta, float)


def lambda_cubic(sigma, kappa, phi_pi, phi_x, rho_i, beta=BETA):
    """Coefficients (c3, c2, c1, c0) of the cubic F(lambda)."""
    c3 = sigma * beta
    c2 = -(sigma * (1 + beta) + kappa) - rho_i * sigma * beta - (1 - rho_i) * phi_x * beta
    c1 = sigma + rho_i * (sigma * (1 + beta) + kappa) + (1 - rho_i) * (phi_pi * kappa + phi_x)
    c0 = -rho_i * sigma
    return c3, c2, c1, c0


def _stable_root_np(sigma, kappa, phi_pi, phi_x, rho_i, beta=BETA) -> tuple[float, int, bool]:
    """Pure-NumPy (lambda, n_stable_roots, valid) using np.roots (works without jax)."""
    c3, c2, c1, c0 = lambda_cubic(sigma, kappa, phi_pi, phi_x, rho_i, beta)
    roots = np.roots([c3, c2, c1, c0])
    inside = np.abs(roots) < 1.0
    n_stable = int(np.sum(inside))
    valid = n_stable == 1
    lam = float(np.sum(roots[inside].real)) if valid else 0.0
    return lam, n_stable, valid


def stable_root(sigma, kappa, phi_pi, phi_x, rho_i, beta=BETA):
    """(lambda, n_stable_roots, valid) with lambda the unique stable root (0 if not determinate)."""
    _jax, _jnp, _ = _require_jax()
    c3, c2, c1, c0 = lambda_cubic(sigma, kappa, phi_pi, phi_x, rho_i, beta)
    comp = _jnp.array([[-c2 / c3, -c1 / c3, -c0 / c3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    roots = _jnp.linalg.eigvals(_jax.lax.stop_gradient(comp))  # gradient is restored by the Newton step below
    inside = _jnp.abs(roots) < 1.0
    n_stable = _jnp.sum(inside)
    valid = n_stable == 1
    lam0 = _jax.lax.stop_gradient(_jnp.sum(_jnp.where(inside, roots.real, 0.0)))
    lam0 = _jnp.where(valid, lam0, 0.0)
    F = c3 * lam0**3 + c2 * lam0**2 + c1 * lam0 + c0
    dF = 3 * c3 * lam0**2 + 2 * c2 * lam0 + c1
    lam = lam0 - F / _jnp.where(valid, dF, 1.0)  # one Newton step: exact implicit-function derivative
    return _jnp.where(valid, lam, 0.0), n_stable, valid


def policy(sigma, kappa, phi_pi, phi_x, rho_i, rho_d, rho_s, rho_m, sd_d, sd_s, sd_m, beta=BETA):
    """Closed-form policy functions.  Returns dict with lam, ax, ap, C (3x3 [var, shock], per unit-sd shock), valid."""
    _, _jnp, _ = _require_jax()
    lam, n_stable, valid = stable_root(sigma, kappa, phi_pi, phi_x, rho_i, beta)
    D = sigma * (1 - lam) * (1 - beta * lam) - lam * kappa
    ax = -lam * (1 - beta * lam) / D
    ap = -kappa * lam / D
    rhos = _jnp.array([rho_d, rho_s, rho_m])
    sds = _jnp.array([sd_d, sd_s, sd_m])
    k = 1 - rho_i
    cols = []
    for j in range(3):
        rho = rhos[j]
        A = _jnp.array(
            [
                [1 - rho, -rho / sigma, -ax + (1 - ap) / sigma],
                [-kappa, 1 - beta * rho, -beta * ap],
                [-k * phi_x, -k * phi_pi, 1.0],
            ]
        )
        e = _jnp.zeros(3).at[j].set(1.0)
        cols.append(_jnp.linalg.solve(A, e) * sds[j])
    C = _jnp.stack(cols, axis=1)  # rows: x, pi, i ; columns: d, s, m (impact per ONE sd)
    return dict(lam=lam, ax=ax, ap=ap, C=C, valid=valid, n_stable=n_stable, rhos=rhos, sds=sds)


def state_space(theta, beta=BETA):
    """(T, R, Zlev, valid): alpha_{t+1} = T alpha_t + R e_{t+1}; levels (x, pi, i)_t = Zlev alpha_t.

    alpha_t = (i_{t-1}, d_t, s_t, m_t, x_{t-1}); R already contains the shock sds (e ~ N(0, I)).
    """
    _, _jnp, _ = _require_jax()
    sigma, kappa, phi_pi, phi_x, rho_i, rho_d, rho_s, rho_m, sd_d, sd_s, sd_m = (theta[k] for k in range(11))
    pol = policy(sigma, kappa, phi_pi, phi_x, rho_i, rho_d, rho_s, rho_m, 1.0, 1.0, 1.0, beta)
    # coefficients on the *state* z_t (not on the innovation): unit-sd columns were solved with sd=1
    Cz = pol["C"]
    lam, ax, ap = pol["lam"], pol["ax"], pol["ap"]
    Zlev = _jnp.zeros((3, 5))
    Zlev = Zlev.at[:, 0].set(_jnp.array([ax, ap, lam]))
    Zlev = Zlev.at[:, 1:4].set(Cz)
    T = _jnp.zeros((5, 5))
    T = T.at[0].set(Zlev[2])
    T = T.at[1, 1].set(rho_d).at[2, 2].set(rho_s).at[3, 3].set(rho_m)
    T = T.at[4].set(Zlev[0])
    R = _jnp.zeros((5, 3))
    R = R.at[1, 0].set(sd_d).at[2, 1].set(sd_s).at[3, 2].set(sd_m)
    return T, R, Zlev, pol["valid"]


def obs_matrices(theta):
    """(Zobs, dobs): y_t = dobs + Zobs alpha_t for y = (dy, pi_ann, i_ann)."""
    _, _jnp, _ = _require_jax()
    T, R, Zlev, valid = state_space(theta)
    Z = _jnp.stack([Zlev[0] - _jnp.zeros(5).at[4].set(1.0), 4.0 * Zlev[1], 4.0 * Zlev[2]])
    gamma, pi_a, r_a = theta[11], theta[12], theta[13]
    d = _jnp.array([gamma, pi_a, pi_a + r_a])
    return T, R, Z, d, valid


def lyapunov(T, S):
    _, _jnp, _ = _require_jax()
    n = T.shape[0]
    P = _jnp.linalg.solve(_jnp.eye(n * n) - _jnp.kron(T, T), S.reshape(-1)).reshape(n, n)
    return 0.5 * (P + P.T)


def _inv_logdet(F):
    """Inverse and log|det| of a symmetric positive-definite matrix; explicit cofactors for k <= 3 (fast under autodiff).

    Uses a double-where guard on ``det > 0`` so reverse-mode gradients through singular/non-PD regions remain finite.
    """
    _, _jnp, _ = _require_jax()
    k = F.shape[0]
    if k == 1:
        det = F[0, 0]
        ok = _jnp.isfinite(det) & (det > 0.0)
        safe_det = _jnp.where(ok, det, 1.0)
        return _jnp.array([[1.0 / safe_det]]), _jnp.log(safe_det), ok
    if k == 2:
        a, b, c, d_ = F[0, 0], F[0, 1], F[1, 0], F[1, 1]
        det = a * d_ - b * c
        ok = _jnp.isfinite(det) & (det > 0.0)
        safe_det = _jnp.where(ok, det, 1.0)
        return _jnp.array([[d_, -b], [-c, a]]) / safe_det, _jnp.log(safe_det), ok
    if k == 3:
        a, b, c = F[0, 0], F[0, 1], F[0, 2]
        d_, e, f = F[1, 0], F[1, 1], F[1, 2]
        g, h, i = F[2, 0], F[2, 1], F[2, 2]
        A, B, C = e * i - f * h, -(d_ * i - f * g), d_ * h - e * g
        det = a * A + b * B + c * C
        ok = _jnp.isfinite(det) & (det > 0.0)
        safe_det = _jnp.where(ok, det, 1.0)
        adj = _jnp.array(
            [
                [A, -(b * i - c * h), b * f - c * e],
                [B, a * i - c * g, -(a * f - c * d_)],
                [C, -(a * h - b * g), a * e - b * d_],
            ]
        )
        return adj / safe_det, _jnp.log(safe_det), ok
    sign, logdet = _jnp.linalg.slogdet(F)
    ok = (sign > 0) & _jnp.isfinite(logdet)
    safe_F = _jnp.where(ok, F, _jnp.eye(k))
    _, safe_logdet = _jnp.linalg.slogdet(safe_F)
    return _jnp.linalg.inv(safe_F), safe_logdet, ok


def _kalman_loglik_checked(T, R, Z, d, y, mask=None):
    _jax, _jnp, _ = _require_jax()
    N, k = y.shape
    if mask is None:
        mask = _jnp.ones_like(y)
    y = _jnp.where(mask > 0, y, 0.0)
    S = R @ R.T
    P0 = lyapunov(T, S)
    a0 = _jnp.zeros(T.shape[0])

    def step(carry, inp):
        a, P, ll, ok = carry
        yt, mt = inp
        Zm = Z * mt[:, None]
        v = mt * (yt - d - Z @ a)
        F = Zm @ P @ Zm.T + _jnp.diag(1.0 - mt)
        Fi, logdet, det_ok = _inv_logdet(F)
        Fi_v = Fi @ v
        ll = ll - 0.5 * (logdet + v @ Fi_v + _jnp.sum(mt) * _jnp.log(2 * _jnp.pi))
        K = P @ Zm.T
        af = a + K @ Fi_v
        Pf = P - K @ Fi @ K.T
        Pf = 0.5 * (Pf + Pf.T)
        return (T @ af, T @ Pf @ T.T + S, ll, ok & det_ok), None

    (_, _, ll, ok), _ = _jax.lax.scan(step, (a0, P0, 0.0, _jnp.array(True)), (y, mask))
    return ll, ok


def kalman_loglik(T, R, Z, d, y, mask=None):
    """Gaussian log-likelihood of y (N x k) for alpha_{t+1} = T alpha_t + R e, y_t = d + Z alpha_t (no meas. error).

    ``mask`` (N x k of 0/1) marks observed entries; missing entries are skipped exactly (not filled): the
    corresponding rows of Z are zeroed and the innovation variance set to 1 so they add 0 to the determinant and the
    quadratic form.  Initial state ~ N(0, P0) with P0 the stationary covariance.
    """
    _, _jnp, _ = _require_jax()
    ll, ok = _kalman_loglik_checked(T, R, Z, d, y, mask)
    return _jnp.where(ok, ll, _jnp.nan)


def loglik(theta, y, mask=None):
    """DSGE log-likelihood; -inf-like penalty (-1e10) if the parameters are indeterminate/explosive."""
    _, _jnp, _ = _require_jax()
    T, R, Z, d, valid = obs_matrices(theta)
    T_safe = _jnp.where(valid, T, _jnp.zeros_like(T))
    ll, ok = _kalman_loglik_checked(T_safe, R, Z, d, y, mask)
    good = valid & ok & _jnp.isfinite(ll)
    return _jnp.where(good, ll, -1e10)


# ---------------------------------------------------------------------------------------- IRFs, variance decomposition
def irf(theta, horizon: int = 21, unit: bool = False):
    """Impulse responses (horizon, 3 vars [x, pi_ann, i_ann], 3 shocks).  One-sd shocks unless ``unit``.

    x in percent, pi and i annualised percentage points (4 x quarterly).
    Returns NaN array if the parameters are indeterminate.
    """
    _jax, _jnp, _ = _require_jax()
    T, R, Zlev, valid = state_space(theta)
    T_safe = _jnp.where(valid, T, _jnp.zeros_like(T))
    if unit:
        sd = _jnp.array([theta[8], theta[9], theta[10]])
        safe_sd = _jnp.where(sd > 0.0, sd, 1.0)
        R = _jnp.where(sd[None, :] > 0.0, R / safe_sd[None, :], 0.0)
    scale = _jnp.array([1.0, 4.0, 4.0])[:, None]

    def body(Tp, _):
        return T_safe @ Tp, (Zlev @ Tp) * scale

    _, out = _jax.lax.scan(body, R, None, length=horizon)  # out: (H, 3, 3)
    return _jnp.where(valid, out, _jnp.nan)


def unconditional_variance(theta):
    """Variance of (x, pi_ann, i_ann) levels by shock: array (3 vars, 3 shocks); total = row sums.

    Returns NaN array if the parameters are indeterminate.
    """
    _, _jnp, _ = _require_jax()
    T, R, Zlev, valid = state_space(theta)
    T_safe = _jnp.where(valid, T, _jnp.zeros_like(T))
    out = []
    for j in range(3):
        Rj = _jnp.zeros_like(R).at[:, j].set(R[:, j])
        P = lyapunov(T_safe, Rj @ Rj.T)
        zz = Zlev @ P @ Zlev.T
        out.append(_jnp.diag(zz) * _jnp.array([1.0, 16.0, 16.0]))
    return _jnp.where(valid, _jnp.stack(out, axis=1), _jnp.nan)


def fevd(theta, horizons=(1, 4, 8, 20, 40)):
    """Forecast-error variance shares at given horizons: dict h -> (3 vars, 3 shocks), rows sum to 1.

    Returns NaN arrays if the parameters are indeterminate.
    """
    _, _jnp, _ = _require_jax()
    H = max(horizons)
    ir = np.asarray(irf(_jnp.asarray(theta), H))  # (H, var, shock)
    if not np.all(np.isfinite(ir)):
        return {h: np.full((3, 3), np.nan) for h in horizons}
    out = {}
    for h in horizons:
        v = np.sum(ir[:h] ** 2, axis=0)
        out[h] = v / v.sum(axis=1, keepdims=True)
    return out


# ---------------------------------------------------------------------------------------- simulation
def simulate(theta, n: int, rng: np.random.Generator, burn: int = 0):
    """Simulate observables y (n x 3) from the stationary model (state drawn from N(0, P0))."""
    _, _jnp, _ = _require_jax()
    T, R, Z, d, valid = (np.asarray(v) for v in obs_matrices(_jnp.asarray(theta)))
    if not bool(valid):
        raise ValueError("parameters are not determinate")
    S = R @ R.T
    P0 = np.asarray(lyapunov(_jnp.asarray(T), _jnp.asarray(S)))
    w, V = np.linalg.eigh(P0)
    a = V @ (np.sqrt(np.clip(w, 0, None)) * rng.standard_normal(len(w)))
    ys = np.empty((n, 3))
    for t in range(n + burn):
        if t >= burn:
            ys[t - burn] = d + Z @ a
        a = T @ a + R @ rng.standard_normal(3)
    return ys


_BATCH_CACHE: dict = {}


def _get_batch(name: str):
    if name not in _BATCH_CACHE:
        _jax, _, _ = _require_jax()
        if name == "irf_batch":
            _BATCH_CACHE[name] = _jax.jit(_jax.vmap(irf, in_axes=(0, None)), static_argnums=1)
        elif name == "state_space_batch":
            _BATCH_CACHE[name] = _jax.jit(_jax.vmap(obs_matrices))
    return _BATCH_CACHE[name]


def __getattr__(name: str):
    if name in ("irf_batch", "state_space_batch"):
        return _get_batch(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def simulate_batch(thetas: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate one dataset (n x 3) per parameter vector (S x 14); returns (S, n, 3). Indeterminate rows give NaN."""
    _jax, _jnp, _ = _require_jax()
    ssb = _get_batch("state_space_batch")
    T, R, Z, d, valid = (np.asarray(v) for v in ssb(_jnp.asarray(thetas)))
    S = R @ np.swapaxes(R, 1, 2)
    P0 = np.asarray(_jax.vmap(lyapunov)(_jnp.asarray(T), _jnp.asarray(S)))
    w, V = np.linalg.eigh(P0)
    a = np.einsum("sij,sj->si", V, np.sqrt(np.clip(w, 0, None)) * rng.standard_normal(w.shape))
    out = np.empty((len(thetas), n, 3))
    for t in range(n):
        out[:, t] = d + np.einsum("sij,sj->si", Z, a)
        a = np.einsum("sij,sj->si", T, a) + np.einsum("sij,sj->si", R, rng.standard_normal((len(thetas), 3)))
    out[~valid] = np.nan
    return out


# ---------------------------------------------------------------------------------------- priors and posterior
@dataclass(frozen=True)
class Prior:
    name: str
    kind: str  # "gamma" | "beta" | "normal"
    mean: float
    sd: float
    transform: str  # "pos" | "unit" | "shift1" | "real"
    why: str = ""

    def params(self):
        m, s = self.mean, self.sd
        if self.kind == "gamma":
            return (m / s) ** 2, s**2 / m  # shape, scale
        if self.kind == "beta":
            if not (0.0 < m < 1.0) or s <= 0.0 or s**2 >= m * (1.0 - m):
                raise ValueError("beta prior requires 0 < mean < 1, sd > 0, and sd^2 < mean * (1 - mean)")
            nu = m * (1 - m) / s**2 - 1
            return m * nu, (1 - m) * nu
        return m, s

    def logpdf(self, x):
        _, _, _jstats = _require_jax()
        a, b = self.params()
        if self.kind == "gamma":
            return _jstats.gamma.logpdf(x, a, scale=b)
        if self.kind == "beta":
            return _jstats.beta.logpdf(x, a, b)
        return _jstats.norm.logpdf(x, a, b)

    def sample(self, rng: np.random.Generator, size=None):
        a, b = self.params()
        if self.kind == "gamma":
            return rng.gamma(a, b, size)
        if self.kind == "beta":
            return rng.beta(a, b, size)
        return rng.normal(a, b, size)


PRIORS: tuple[Prior, ...] = (
    Prior("sigma", "gamma", 1.5, 0.75, "pos", "inverse intertemporal elasticity; common macro range 1-3 (UNVERIFIED), wide Gamma"),
    Prior("kappa", "gamma", 0.15, 0.10, "pos", "Phillips-curve slope in quarterly units; small positive, mass on 0.03-0.4"),
    Prior("phi_pi", "gamma", 0.5, 0.25, "shift1", "phi_pi = 1 + Gamma: the prior imposes the Taylor principle (determinacy), mean 1.5"),
    Prior("phi_x", "gamma", 0.125, 0.10, "pos", "quarterly gap response; 0.125 = 0.5/4 (Taylor's 0.5 in annual terms)"),
    Prior("rho_i", "beta", 0.70, 0.15, "unit", "interest-rate smoothing: persistent policy rates are the empirical norm"),
    Prior("rho_d", "beta", 0.50, 0.20, "unit", "agnostic persistence of demand shock"),
    Prior("rho_s", "beta", 0.50, 0.20, "unit", "agnostic persistence of cost-push shock"),
    Prior("rho_m", "beta", 0.50, 0.20, "unit", "agnostic persistence of policy shock"),
    Prior("sd_d", "gamma", 0.50, 0.30, "pos", "demand shock sd (percent of output gap)"),
    Prior("sd_s", "gamma", 0.15, 0.10, "pos", "cost-push shock sd (quarterly inflation, percent)"),
    Prior("sd_m", "gamma", 0.15, 0.10, "pos", "policy shock sd (quarterly rate, percent)"),
    Prior("gamma", "normal", 0.5, 0.25, "real", "mean quarterly real GDP growth (percent): about 2% a year"),
    Prior("pi_a", "normal", 2.5, 1.5, "real", "mean annual inflation (percent), wide"),
    Prior("r_a", "normal", 2.0, 1.5, "real", "mean annual real policy rate (percent), wide"),
)


def to_theta(u, priors: tuple[Prior, ...] = PRIORS):
    """Unconstrained u -> constrained theta (jax) and the log-Jacobian of the map."""
    _jax, _jnp, _ = _require_jax()
    th, lj = [], 0.0
    for k, pr in enumerate(priors):
        x = u[k]
        if pr.transform == "pos":
            th.append(_jnp.exp(x))
            lj = lj + x
        elif pr.transform == "shift1":
            th.append(1.0 + _jnp.exp(x))
            lj = lj + x
        elif pr.transform == "unit":
            s = _jax.nn.sigmoid(x)
            th.append(s)
            lj = lj + _jax.nn.log_sigmoid(x) + _jax.nn.log_sigmoid(-x)
        else:
            th.append(x)
    return _jnp.stack(th), lj


def to_unconstrained(theta, priors: tuple[Prior, ...] = PRIORS) -> np.ndarray:
    u = []
    for k, pr in enumerate(priors):
        x = float(theta[k])
        if pr.transform == "pos":
            if x <= 0.0:
                raise ValueError(f"{pr.name} must be > 0, got {x}")
            u.append(np.log(x))
        elif pr.transform == "shift1":
            if x <= 1.0:
                raise ValueError(f"{pr.name} must be > 1, got {x}")
            u.append(np.log(x - 1.0))
        elif pr.transform == "unit":
            if not (0.0 < x < 1.0):
                raise ValueError(f"{pr.name} must be in (0, 1), got {x}")
            u.append(np.log(x / (1 - x)))
        else:
            u.append(x)
    return np.array(u)


def log_prior(theta, priors: tuple[Prior, ...] = PRIORS):
    lp = 0.0
    for k, pr in enumerate(priors):
        x = theta[k] - 1.0 if pr.transform == "shift1" else theta[k]
        lp = lp + pr.logpdf(x)
    return lp


def make_logpost(priors: tuple[Prior, ...] = PRIORS):
    """Return logp(u, y, mask) = loglik + log prior + log Jacobian (unconstrained space)."""

    def logp(u, y, mask):
        _, _jnp, _ = _require_jax()
        theta, lj = to_theta(u, priors)
        ll = loglik(theta, y, mask)
        lpost = ll + log_prior(theta, priors) + lj
        good = _jnp.isfinite(lpost) & (ll > -1e9)
        return _jnp.where(good, lpost, -1e10)

    return logp


_TARGETS: dict = {}


def posterior_target(y: np.ndarray, mask: np.ndarray | None = None, priors: tuple[Prior, ...] = PRIORS) -> Target:
    """HMC/NUTS target in unconstrained space with jax autodiff gradients through the closed-form solve and Kalman filter."""
    _, _jnp, _ = _require_jax()
    from axiom.bayes.hmc import Target as _Target

    mask = np.ones_like(y) if mask is None else mask
    if priors not in _TARGETS:  # one jit-compiled template per prior set; ``bind`` shares the compiled functions
        _TARGETS[priors] = _Target(make_logpost(priors), len(priors), "dsge_posterior")
    return _TARGETS[priors].bind(_jnp.asarray(y), _jnp.asarray(mask))


def sample_prior(
    rng: np.random.Generator,
    n: int,
    priors: tuple[Prior, ...] = PRIORS,
    determinate_only: bool = True,
    beta: float = BETA,
) -> np.ndarray:
    """Draw ``n`` parameter vectors from ``priors`` (constrained space), optionally keeping only determinate draws."""
    out = []
    while len(out) < n:
        th = np.array([(1.0 if p.transform == "shift1" else 0.0) + p.sample(rng) for p in priors])
        if determinate_only:
            _, _, valid = _stable_root_np(*th[[0, 1, 2, 3, 4]], beta=beta)
            if not valid:
                continue
        out.append(th)
    return np.array(out)


def theta_names() -> list[str]:
    return list(NAMES)


def map_estimate(target: Target, u0: np.ndarray, maxiter: int = 300) -> tuple[np.ndarray, float]:
    """Posterior mode by L-BFGS using jax gradients."""
    from scipy.optimize import minimize

    def f(u):
        v, g = target(u)
        return -v, -g

    r = minimize(f, u0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
    return r.x, -float(r.fun)


def loglik_hessian(theta_u: np.ndarray, y, mask=None, priors: tuple[Prior, ...] = PRIORS) -> np.ndarray:
    """Negative Hessian of the log-likelihood (no prior) in unconstrained coordinates (local identification)."""
    _jax, _jnp, _ = _require_jax()
    mask = np.ones_like(y) if mask is None else mask

    def ll(u):
        th, _ = to_theta(u, priors)
        return loglik(th, _jnp.asarray(y), _jnp.asarray(mask))

    return -np.asarray(_jax.hessian(ll)(_jnp.asarray(theta_u)))


