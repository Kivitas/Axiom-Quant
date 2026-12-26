"""Almgren-Chriss optimal execution, nonlinear temporary impact, Obizhaeva-Wang transient impact, tabular DP.

ALL results built on this module are SIMULATED (synthetic). Nothing here is calibrated to, or says anything about,
real market impact; parameter values are illustrative.

Discrete model (Almgren & Chriss 2001 setting). Liquidate X shares over [0, T] in N intervals of length tau = T/N.
Holdings x_0 = X, x_N = 0, trades n_k = x_{k-1} - x_k (k = 1..N). Price (arithmetic, absolute):

    S_k       = S_{k-1} + sigma sqrt(tau) xi_k - gamma n_k                       (linear permanent impact g(v)=gamma v)
    S~_k      = S_{k-1} - eps sign(n_k) - h(n_k / tau),   h(v) = eta v          (temporary impact + fixed cost)
    shortfall = X S_0 - sum_k n_k S~_k

Exact algebra (sum_k n_k sum_{j<k} n_j = (X^2 - sum n_k^2)/2) gives

    E[IS]   = gamma X^2 / 2 + eps sum|n_k| + (eta_t / tau) sum n_k^2 ,   eta_t = eta - gamma tau / 2
    Var[IS] = sigma^2 tau sum_{j=1}^{N} x_j^2 .

Minimising E + lambda Var: first-order condition x_{j-1} - 2 x_j + x_{j+1} = tau^2 kappa_t^2 x_j with
kappa_t^2 = lambda sigma^2 / eta_t, i.e. cosh(kappa tau) = 1 + tau^2 kappa_t^2 / 2 and
x_j = X sinh(kappa (T - t_j)) / sinh(kappa T)  (the EXACT discrete kappa; requires eta_t > 0).
Continuous limit: kappa^2 = lambda sigma^2 / eta, E = gamma X^2/2 + eps X + eta X^2 kappa^2 (T/2 + sinh(2 kappa T)/(4 kappa)) /
sinh^2(kappa T),  Var = sigma^2 X^2 (sinh(2 kappa T)/(4 kappa) - T/2) / sinh^2(kappa T).
Limits: lambda -> 0 gives TWAP (x linear, kappa -> 0); lambda -> inf gives immediate liquidation.

Nonlinear temporary impact h(v) = eta |v|^beta sgn(v): no closed form; the discrete objective
J = gamma (X^2 - sum n^2)/2 + eps X + eta tau^{-beta} sum |n|^{1+beta} + lambda sigma^2 tau sum x^2 is minimised by L-BFGS-B
with an analytic gradient (strictly convex for beta >= 1; for beta = 0.5 convex when gamma is small, which we check
through the Hessian of the returned optimum rather than assume).

Obizhaeva-Wang-style transient impact (risk neutral, discrete). Trades xi_i at times t_i = i T / N (i = 0..N), impact state
decays at rate rho and jumps by b xi_i; execution cost b xi_i^2 / 2 + xi_i D_i^-, so total cost = (b/2) xi' G xi with
G_ij = exp(-rho |t_i - t_j|), positive definite. Minimising under sum xi = X gives xi* proportional to G^{-1} 1. Because G is
the Kac-Murdock-Szego matrix, G^{-1} is tridiagonal and G^{-1} 1 = ((1-r)/(1+r)) (interior), 1/(1+r) (two ends) with
r = exp(-rho T / N): xi_end = X / (2 + (N-1)(1-r)), xi_interior = (1-r) xi_end; the continuum limit is the OW
structure (blocks X/(rho T + 2) at both ends, constant rate rho X/(rho T + 2) in between). We VERIFY this numerically.

Limits: linear-quadratic structure, deterministic (open-loop) strategies, no real calibration, no price constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate, optimize


@dataclass(frozen=True)
class ACParams:
    X: float  # shares to sell
    T: float  # horizon
    N: int  # intervals
    sigma: float  # price vol per sqrt(time)
    gamma: float  # permanent impact per share
    eta: float  # temporary impact per (share / time)
    eps: float = 0.0  # fixed cost per share (half spread)
    lam: float = 0.0  # risk aversion
    S0: float = 50.0

    def __post_init__(self):
        if not (self.X > 0 and self.T > 0 and self.N >= 2 and self.sigma >= 0 and self.eta > 0):
            raise ValueError("need X>0, T>0, N>=2, sigma>=0, eta>0")
        if self.gamma < 0 or self.eps < 0 or self.lam < 0:
            raise ValueError("gamma, eps, lam must be >= 0")
        if self.eta - 0.5 * self.gamma * self.T / self.N <= 0:
            raise ValueError("need eta - gamma*tau/2 > 0 (otherwise the discrete problem is not convex)")

    @property
    def tau(self) -> float:
        return self.T / self.N

    @property
    def eta_t(self) -> float:
        return self.eta - 0.5 * self.gamma * self.tau

    @property
    def t(self) -> np.ndarray:
        return np.linspace(0.0, self.T, self.N + 1)


def _sinh_ratio(kappa: float, s: np.ndarray, T: float) -> np.ndarray:
    """sinh(kappa (T - s)) / sinh(kappa T), overflow safe; linear (TWAP) as kappa -> 0."""
    if kappa * T < 1e-9:
        return 1.0 - s / T
    return (np.exp(-kappa * s) - np.exp(-kappa * (2 * T - s))) / (1.0 - np.exp(-2 * kappa * T))


def discrete_kappa(p: ACParams) -> float:
    """Exact discrete decay rate: cosh(kappa tau) = 1 + tau^2 lam sigma^2 / (2 eta_t)."""
    kt2 = p.lam * p.sigma**2 / p.eta_t
    return float(np.arccosh(1.0 + 0.5 * p.tau**2 * kt2) / p.tau)


def continuous_kappa(p: ACParams) -> float:
    return float(np.sqrt(p.lam * p.sigma**2 / p.eta))


def discrete_trajectory(p: ACParams) -> np.ndarray:
    """Closed-form optimal holdings x_0..x_N of the discrete problem."""
    return p.X * _sinh_ratio(discrete_kappa(p), p.t, p.T)


def continuous_trajectory(t: np.ndarray, X: float, T: float, kappa: float) -> np.ndarray:
    return X * _sinh_ratio(kappa, np.asarray(t, float), T)


def cost_variance(p: ACParams, x: np.ndarray, beta: float = 1.0, eta_beta: float | None = None) -> tuple[float, float]:
    """(E[IS], Var[IS]) of the holdings path x for temporary impact eta|v|^beta (beta=1: eta v) by direct summation."""
    x = np.asarray(x, float)
    n = x[:-1] - x[1:]
    tau = p.tau
    if beta == 1.0:
        temp = p.eta_t / tau * np.sum(n**2)
        perm = 0.5 * p.gamma * p.X**2
    else:
        eb = p.eta * (p.X / p.T) ** (1 - beta) if eta_beta is None else eta_beta
        temp = eb * tau ** (-beta) * np.sum(np.abs(n) ** (1 + beta)) - 0.5 * p.gamma * np.sum(n**2)
        perm = 0.5 * p.gamma * p.X**2
    return float(perm + p.eps * np.sum(np.abs(n)) + temp), float(p.sigma**2 * tau * np.sum(x[1:] ** 2))


def cost_variance_closed_discrete(p: ACParams) -> tuple[float, float]:
    """Closed forms of Almgren-Chriss (2001) for the exact-kappa optimal path."""
    k, tau, T, X, N = discrete_kappa(p), p.tau, p.T, p.X, p.N
    u, v = k * T, k * tau
    if p.lam == 0.0 or u < 1e-4:  # the closed form loses eps/u^2 to cancellation, the limit only O(u^2)
        E = 0.5 * p.gamma * X**2 + p.eps * X + p.eta_t * X**2 / T
        V = p.sigma**2 * X**2 * T * (N - 1) * (2 * N - 1) / (6.0 * N**2)
        return float(E), float(V)
    d = -np.expm1(-2.0 * u)
    dv = -np.expm1(-2.0 * v)
    e2u = np.exp(-2.0 * u)
    e2v = np.exp(-2.0 * v)
    e_num = (tau * (1.0 + e2u) / d + 2.0 * T * (np.exp(v - 2.0 * u) - np.exp(-v - 2.0 * u)) / (d * d))
    E = 0.5 * p.gamma * X**2 + p.eps * X + p.eta_t * X**2 * np.tanh(0.5 * v) * e_num / (tau * tau)
    V = p.sigma**2 * X**2 * (tau * (e2v + e2u) / (d * dv) - 2.0 * T * e2u / (d * d))
    return float(E), float(V)


def cost_variance_closed_continuous(X: float, T: float, sigma: float, gamma: float, eta: float, eps: float, kappa: float):
    """Continuous-time closed forms for x(t) = X sinh(kappa (T-t))/sinh(kappa T)."""
    u = kappa * T
    if u < 1e-4:  # as above
        return 0.5 * gamma * X**2 + eps * X + eta * X**2 / T, sigma**2 * X**2 * T / 3.0
    d = -np.expm1(-2.0 * u)
    e2u = np.exp(-2.0 * u)
    q_over_s2 = (1.0 + e2u) / (2.0 * kappa * d)
    t_over_s2 = 2.0 * T * e2u / (d * d)
    return (
        float(0.5 * gamma * X**2 + eps * X + eta * X**2 * kappa**2 * (q_over_s2 + t_over_s2)),
        float(sigma**2 * X**2 * (q_over_s2 - t_over_s2)),
    )


def continuous_cost_variance_quad(X, T, sigma, gamma, eta, eps, kappa):
    """Independent numerical quadrature of the continuous-time cost and variance (checks the closed forms)."""
    v = lambda t: X * kappa * np.cosh(kappa * (T - t)) / np.sinh(kappa * T)  # noqa: E731
    x = lambda t: X * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)  # noqa: E731
    E = 0.5 * gamma * X**2 + eps * X + eta * integrate.quad(lambda t: v(t) ** 2, 0, T, epsabs=1e-12, epsrel=1e-12)[0]
    V = sigma**2 * integrate.quad(lambda t: x(t) ** 2, 0, T, epsabs=1e-12, epsrel=1e-12)[0]
    return float(E), float(V)


def frontier(p: ACParams, lams: np.ndarray) -> dict:
    """Efficient frontier (E, Var) over risk aversions, from the closed-form trajectories (summed exactly)."""
    E, V, kap = [], [], []
    for lam in lams:
        q = replace(p, lam=float(lam))
        e, v = cost_variance(q, discrete_trajectory(q))
        E.append(e), V.append(v), kap.append(discrete_kappa(q))
    return {"lam": np.asarray(lams), "E": np.array(E), "V": np.array(V), "kappa": np.array(kap)}


def simulate_shortfall(p: ACParams, x: np.ndarray, n_paths: int, rng: np.random.Generator, h=None) -> np.ndarray:
    """Monte Carlo implementation shortfall by simulating the PRICE PROCESS step by step (independent of the algebra above)."""
    tau, S = p.tau, np.full(n_paths, p.S0)
    cash = np.zeros(n_paths)
    for k in range(1, p.N + 1):
        nk = x[k - 1] - x[k]
        v = nk / tau
        temp = p.eta * v if h is None else h(v)
        cash += nk * (S - p.eps * np.sign(nk) - temp)
        S = S + p.sigma * np.sqrt(tau) * rng.standard_normal(n_paths) - p.gamma * nk
    return p.X * p.S0 - cash


def objective_grad(p: ACParams, xi: np.ndarray, beta: float, eta_beta: float):
    """J and dJ/d(interior holdings) for x = (X, xi, 0), scale-free parametrisation (xi in shares)."""
    tau = p.tau
    x = np.concatenate(([p.X], xi, [0.0]))
    n = x[:-1] - x[1:]
    an = np.abs(n)
    J = (
        0.5 * p.gamma * (p.X**2 - np.sum(n**2))
        + p.eps * p.X
        + eta_beta * tau ** (-beta) * np.sum(an ** (1 + beta))
        + p.lam * p.sigma**2 * tau * np.sum(xi**2)
    )
    dn = -p.gamma * n + (1 + beta) * eta_beta * tau ** (-beta) * an**beta * np.sign(n)
    g = dn[1:] - dn[:-1] + 2 * p.lam * p.sigma**2 * tau * xi
    return float(J), g


def optimise_discrete(p: ACParams, beta: float = 1.0, eta_beta: float | None = None, x0: np.ndarray | None = None):
    """Direct numerical optimisation (trust-region Newton, analytic gradient/Hessian) of the discrete objective E + lam Var.

    ``eta_beta`` defaults to eta (X/T)^(1-beta): the same cost per share as the linear model at the TWAP rate.
    """
    eb = p.eta * (p.X / p.T) ** (1 - beta) if eta_beta is None else eta_beta
    s = p.X
    start = (p.X * (1 - p.t / p.T) if x0 is None else np.asarray(x0))[1:-1]
    sc = s * s * p.eta / p.T  # objective scale

    def f(z):
        return objective_grad(p, z * s, beta, eb)[0] / sc

    def g(z):
        return objective_grad(p, z * s, beta, eb)[1] * s / sc

    def hess(z):
        n = np.abs(np.concatenate(([p.X], z * s, [0.0]))[:-1] - np.concatenate(([p.X], z * s, [0.0]))[1:])
        floor = 1e-12 * p.X if beta < 1.0 else 1e-300
        d = -p.gamma + (1 + beta) * beta * eb * p.tau ** (-beta) * np.maximum(n, floor) ** (beta - 1)
        H = np.diag(d[:-1] + d[1:] + 2 * p.lam * p.sigma**2 * p.tau) - np.diag(d[1:-1], 1) - np.diag(d[1:-1], -1)
        return H * s * s / sc

    r = optimize.minimize(f, start / s, jac=g, hess=hess, method="trust-exact", options={"maxiter": 500, "gtol": 1e-13})
    return np.concatenate(([p.X], r.x * s, [0.0])), r


def foc_residual(p: ACParams, x: np.ndarray) -> float:
    """max_j |dJ/dx_j| / scale for the LINEAR problem using the gradient built from (gamma, eta) separately (beta=1)."""
    _, g = objective_grad(p, np.asarray(x, float)[1:-1], 1.0, p.eta)
    scale = 2 * p.eta_t / p.tau * p.X
    return float(np.max(np.abs(g)) / scale)


def ac_hessian_min_eig(p: ACParams, beta: float, eta_beta: float, x: np.ndarray, h: float = 1e-4) -> float:
    """Smallest eigenvalue of a finite-difference Hessian of the discrete objective at x (convexity check, scaled)."""
    m = len(x) - 2
    z0 = np.asarray(x, float)[1:-1]
    H = np.zeros((m, m))
    step = h * p.X
    for i in range(m):
        e = np.zeros(m)
        e[i] = step
        H[:, i] = (objective_grad(p, z0 + e, beta, eta_beta)[1] - objective_grad(p, z0 - e, beta, eta_beta)[1]) / (2 * step)
    return float(np.linalg.eigvalsh(0.5 * (H + H.T)).min() * p.X**2 / (p.eta * p.X**2 / p.T))


# ----------------------------------------------------------------------------- Obizhaeva-Wang (risk neutral)
def ow_gram(N: int, rho: float, T: float) -> np.ndarray:
    t = np.linspace(0, T, N + 1)
    return np.exp(-rho * np.abs(t[:, None] - t[None, :]))


def ow_closed_form(X: float, N: int, rho: float, T: float) -> np.ndarray:
    """xi*_i for i = 0..N: blocks at both ends, constant interior (exact for the discrete exponential-kernel problem)."""
    if N < 1:
        raise ValueError("N must be >= 1")
    r = np.exp(-rho * T / N)
    end = X / (2 + (N - 1) * (1 - r))
    xi = np.full(N + 1, (1 - r) * end)
    xi[0] = xi[-1] = end
    return xi


def ow_cost(xi: np.ndarray, b: float, rho: float, T: float) -> float:
    return float(0.5 * b * xi @ ow_gram(len(xi) - 1, rho, T) @ xi)


def ow_direct(X: float, N: int, rho: float, T: float, b: float = 1.0):
    """Direct numerical minimisation (SLSQP, constraint sum xi = X), started from TWAP; independent of the closed form."""
    G = ow_gram(N, rho, T)
    f = lambda z: 0.5 * b * z @ G @ z  # noqa: E731
    jac = lambda z: b * G @ z  # noqa: E731
    r = optimize.minimize(
        f, np.full(N + 1, X / (N + 1)), jac=jac, method="SLSQP",
        constraints=[{"type": "eq", "fun": lambda z: z.sum() - X, "jac": lambda z: np.ones_like(z)}],
        options={"maxiter": 500, "ftol": 1e-16},
    )
    return r.x, r


# ----------------------------------------------------------------------------- tabular dynamic programming
def dp_discrete(p: ACParams, m: int) -> dict:
    """Tabular DP on an m-point holdings grid for the additive cost sum [eta_t/tau n_k^2 + lam sigma^2 tau x_k^2].

    W_{N-1}(x) = eta_t x^2 / tau (final trade to zero); W_{k-1}(x) = min_y [eta_t (x-y)^2/tau + lam sigma^2 tau y^2 + W_k(y)].
    Returns the value W_0(X) and the greedy forward path. (Excludes the constant gamma X^2/2 + eps X terms.)
    """
    grid = np.linspace(0.0, p.X, m)
    c = p.eta_t / p.tau
    r = p.lam * p.sigma**2 * p.tau
    W = c * grid**2
    pol = []
    D = c * (grid[:, None] - grid[None, :]) ** 2 + r * grid[None, :] ** 2  # [x, y]
    for _ in range(p.N - 1):
        tot = D + W[None, :]
        pol.append(np.argmin(tot, axis=1))
        W = tot.min(axis=1)
    path = [p.X]
    i = m - 1
    for pi in reversed(pol):
        i = int(pi[i])
        path.append(grid[i])
    path.append(0.0)
    return {"value": float(W[-1]), "path": np.array(path), "grid": grid}
