"""Multi-asset Black-Scholes / heat equation on a tensor grid: dense full-grid solver vs tensor-train (TT) solver.  CLASSICAL numpy.

Model (synthetic): d lognormal assets, dS_i = r S_i dt + sigma_i S_i dW_i, corr(dW_i, dW_j) = rho_ij.  With x_i = ln S_i and covariance rate
C_ij = sigma_i sigma_j rho_ij, the price of a European claim with payoff f(S_T) is  e^{-rT} E[ f(exp(x0 + mu T + sqrt(T) L z)) ],  mu_i = r - sigma_i^2/2.
In the drift-free *moving frame* the PDE is a pure (correlated) heat equation

    v_t = 1/2 sum_{ij} C_ij d_i d_j v,      v(0, x) = f(exp(x + mu T)),     price = e^{-rT} v(T, x0).

Discretisation: x_i on a uniform grid of n (odd) points on [-L, L] with L = width * sigma_max sqrt(T); second-order central differences
(d_i d_i: 3-point stencil, d_i d_j (i != j): product of two central first differences), zero second difference at the boundary rows
(linear extrapolation; the boundary is several standard deviations away, so its influence is negligible but NOT zero; measured).
Time: classical RK4 with dt below the explicit stability bound (a Gershgorin-type bound on the symbol is used, see ``stable_steps``).

TT solver: the state v is a TT; each derivative term is a sum of Kronecker products acting on at most two cores, so applying the operator keeps
the ranks of each term unchanged; terms are summed with rounding (relative Frobenius tolerance ``eps``).  The cost per step is polynomial in
d and the ranks; whether the RANKS stay small is a property of the payoff and the correlation, not of the method (see the benchmark).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from axiom.mc.qmc import sobol_owen
from axiom.quantum import tnet as T

# ------------------------------------------------------------------------------------------------ 1-D stencils (act on any ndarray axis)


def _d1(v: np.ndarray, axis: int, h: float) -> np.ndarray:
    """Central first difference, one-sided 2nd-order at the two end points."""
    v = np.moveaxis(v, axis, 0)
    out = np.empty_like(v)
    out[1:-1] = (v[2:] - v[:-2]) / (2 * h)
    out[0] = (-3 * v[0] + 4 * v[1] - v[2]) / (2 * h)
    out[-1] = (3 * v[-1] - 4 * v[-2] + v[-3]) / (2 * h)
    return np.moveaxis(out, 0, axis)


def _d2(v: np.ndarray, axis: int, h: float) -> np.ndarray:
    """Central second difference; zero at the two end points (linear extrapolation)."""
    v = np.moveaxis(v, axis, 0)
    out = np.zeros_like(v)
    out[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / (h * h)
    return np.moveaxis(out, 0, axis)


@dataclass
class Problem:
    """European basket-type claim on d correlated lognormal assets (all spot = 1, i.e. x0 = 0)."""

    d: int
    sigma: np.ndarray  # (d,)
    corr: np.ndarray  # (d, d)
    r: float = 0.03
    T: float = 1.0
    K: float = 1.0
    payoff: str = "geo_call"  # geo_call | arith_call | max_call | min_call | geo_put
    w: np.ndarray | None = None  # basket weights (default 1/d)

    def __post_init__(self):
        self.sigma = np.asarray(self.sigma, float)
        self.corr = np.asarray(self.corr, float)
        if self.d < 1 or self.sigma.shape != (self.d,) or self.corr.shape != (self.d, self.d):
            raise ValueError("inconsistent dimensions")
        if np.any(self.sigma <= 0) or self.T <= 0 or self.K <= 0:
            raise ValueError("sigma, T, K must be positive")
        if not np.allclose(self.corr, self.corr.T) or not np.allclose(np.diag(self.corr), 1.0):
            raise ValueError("corr must be symmetric with unit diagonal")
        if np.linalg.eigvalsh(self.corr).min() < -1e-12:
            raise ValueError("corr must be positive semidefinite")
        if self.w is None:
            self.w = np.full(self.d, 1.0 / self.d)
        self.w = np.asarray(self.w, float)
        if self.payoff not in ("geo_call", "arith_call", "max_call", "min_call", "geo_put"):
            raise ValueError(f"unknown payoff {self.payoff!r}")

    @property
    def C(self) -> np.ndarray:
        return np.outer(self.sigma, self.sigma) * self.corr

    @property
    def mu(self) -> np.ndarray:
        return self.r - 0.5 * self.sigma**2

    def pay(self, lnS: np.ndarray) -> np.ndarray:
        """Payoff at log-prices lnS (m, d)."""
        k = self.payoff
        if k == "geo_call":
            return np.maximum(np.exp(lnS @ self.w) - self.K, 0.0)
        if k == "geo_put":
            return np.maximum(self.K - np.exp(lnS @ self.w), 0.0)
        S = np.exp(lnS)
        if k == "arith_call":
            return np.maximum(S @ self.w - self.K, 0.0)
        if k == "max_call":
            return np.maximum(S.max(axis=1) - self.K, 0.0)
        return np.maximum(S.min(axis=1) - self.K, 0.0)  # min_call


def make_corr(d: int, rho: float) -> np.ndarray:
    """Equicorrelation matrix (PSD for rho in [-1/(d-1), 1])."""
    return (1 - rho) * np.eye(d) + rho * np.ones((d, d))


def grid(p: Problem, n: int, width: float = 6.0) -> tuple[np.ndarray, float]:
    if n % 2 == 0 or n < 5:
        raise ValueError("n must be odd and >= 5 so that x0 = 0 is a grid node")
    L = width * float(p.sigma.max()) * np.sqrt(p.T)
    x = np.linspace(-L, L, n)
    return x, x[1] - x[0]


# ------------------------------------------------------------------------------------------------ operator as a list of Kronecker terms
def operator_terms(C: np.ndarray) -> list[tuple[float, list[tuple[int, str]]]]:
    """L = sum coef * prod (axis, op):  1/2 C_ii d2_i  and  C_ij d1_i d1_j (i<j)."""
    d = C.shape[0]
    terms = [(0.5 * C[i, i], [(i, "d2")]) for i in range(d)]
    terms += [(C[i, j], [(i, "d1"), (j, "d1")]) for i in range(d) for j in range(i + 1, d) if C[i, j] != 0.0]
    return terms


def _apply_ops(arr: np.ndarray, ops: list[tuple[int, str]], h: float, shift: int) -> np.ndarray:
    out = arr
    for ax, op in ops:
        out = (_d1 if op == "d1" else _d2)(out, ax + shift, h)
    return out


def stable_steps(C: np.ndarray, h: float, Tfinal: float, safety: float = 0.9) -> int:
    """Number of RK4 steps so that dt * lambda_bound < 2.78 * safety.  Bound: |symbol| <= (2 sum C_ii + sum_{i<j} |C_ij|)/h^2."""
    lam = (2 * np.trace(C) + (np.abs(C).sum() - np.abs(np.diag(C)).sum()) / 2) / h**2
    return max(1, int(np.ceil(Tfinal * lam / (2.78 * safety))))


def initial_full(p: Problem, x: np.ndarray) -> np.ndarray:
    X = np.stack(np.meshgrid(*[x] * p.d, indexing="ij"), axis=-1).reshape(-1, p.d)
    return p.pay(X + p.mu * p.T).reshape((len(x),) * p.d)


def solve_full(v0: np.ndarray, C: np.ndarray, h: float, Tfinal: float, nsteps: int) -> np.ndarray:
    """Dense RK4 for v_t = L v."""
    terms = operator_terms(C)

    def Lop(v):
        out = np.zeros_like(v)
        for c, ops in terms:
            out += c * _apply_ops(v, ops, h, 0)
        return out

    dt = Tfinal / nsteps
    v = v0.copy()
    for _ in range(nsteps):
        k1 = Lop(v)
        k2 = Lop(v + 0.5 * dt * k1)
        k3 = Lop(v + 0.5 * dt * k2)
        k4 = Lop(v + dt * k3)
        v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return v


def tt_initial(p: Problem, x: np.ndarray, tol: float = 1e-7, max_rank: int = 60, seed: int = 0) -> tuple[T.Cores, dict]:
    """Initial condition as a TT via TT-cross (never forms the n^d array)."""
    mu_t = p.mu * p.T

    def f(idx):
        return p.pay(x[idx] + mu_t)

    return T.tt_cross(f, (len(x),) * p.d, tol=tol, max_rank=max_rank, seed=seed)


def solve_tt(cores0: T.Cores, C: np.ndarray, h: float, Tfinal: float, nsteps: int, eps: float = 1e-8, max_rank: int | None = None,
             record_every: int = 1) -> tuple[T.Cores, dict]:
    """TT RK4.  Returns (cores at T, info) with the max-rank history, per-step wall time and the largest rank seen."""
    terms = operator_terms(C)

    def Lop(g: T.Cores) -> T.Cores:
        acc = None
        for c, ops in terms:
            new = [x.copy() for x in g]
            for ax, op in ops:
                new[ax] = (_d1 if op == "d1" else _d2)(new[ax], 1, h)
            new = T.tt_scale(new, c)
            acc = new if acc is None else T.tt_round(T.tt_add(acc, new), eps, max_rank)
        return acc

    def axpy(a: float, x: T.Cores, y: T.Cores) -> T.Cores:  # y + a x
        return T.tt_round(T.tt_add(y, T.tt_scale(x, a)), eps, max_rank)

    dt = Tfinal / nsteps
    g = T.tt_round(cores0, eps, max_rank)
    hist = [int(max(T.tt_ranks(g)))] if len(g) > 1 else [1]
    t0 = time.perf_counter()
    for s in range(nsteps):
        k1 = Lop(g)
        k2 = Lop(axpy(0.5 * dt, k1, g))
        k3 = Lop(axpy(0.5 * dt, k2, g))
        k4 = Lop(axpy(dt, k3, g))
        acc = axpy(dt / 6, k1, g)
        acc = axpy(dt / 3, k2, acc)
        acc = axpy(dt / 3, k3, acc)
        g = axpy(dt / 6, k4, acc)
        if (s + 1) % record_every == 0:
            hist.append(int(max(T.tt_ranks(g))) if len(g) > 1 else 1)
    return g, {"seconds": time.perf_counter() - t0, "rank_history": hist, "max_rank_seen": int(max(hist)), "ranks_final": T.tt_ranks(g)}


def price_from_tt(cores: T.Cores, p: Problem, x: np.ndarray) -> float:
    c = len(x) // 2
    return float(np.exp(-p.r * p.T) * T.tt_eval(cores, np.full((1, p.d), c))[0])


def price_from_full(v: np.ndarray, p: Problem) -> float:
    c = v.shape[0] // 2
    return float(np.exp(-p.r * p.T) * v[(c,) * p.d])


# ------------------------------------------------------------------------------------------------ references
def geometric_call_exact(p: Problem) -> float:
    """Closed form for a geometric-basket call/put (unit spots): ln G_T ~ N(m, v) with m = w.mu T, v = w'Cw T."""
    if p.payoff not in ("geo_call", "geo_put"):
        raise ValueError("closed form only for geometric payoffs")
    m = float(p.w @ p.mu) * p.T
    v = float(p.w @ p.C @ p.w) * p.T
    sv = np.sqrt(v)
    if sv == 0.0:
        call = np.exp(-p.r * p.T) * max(np.exp(m) - p.K, 0.0)
        if p.payoff == "geo_call":
            return float(call)
        return float(call - np.exp(-p.r * p.T) * (np.exp(m) - p.K))
    d1 = (m + v - np.log(p.K)) / sv
    d2 = d1 - sv
    call = np.exp(-p.r * p.T) * (np.exp(m + 0.5 * v) * norm.cdf(d1) - p.K * norm.cdf(d2))
    if p.payoff == "geo_call":
        return float(call)
    return float(call - np.exp(-p.r * p.T) * (np.exp(m + 0.5 * v) - p.K))  # put-call parity


def qmc_price(p: Problem, m: int = 17, n_rep: int = 8, seed: int = 0) -> tuple[float, float, int]:
    """Randomised (nested-uniform scrambled Sobol) QMC price: mean and standard error over ``n_rep`` independent randomisations.
    Returns (price, stderr, total evaluations)."""
    Lc = np.linalg.cholesky(p.C + 1e-14 * np.eye(p.d))
    vals = []
    for rep in range(n_rep):
        u = sobol_owen(m, p.d, seed=seed * 1000 + rep)
        z = norm.ppf(u)
        lnS = p.mu * p.T + np.sqrt(p.T) * (z @ Lc.T)
        vals.append(np.exp(-p.r * p.T) * p.pay(lnS).mean())
    vals = np.asarray(vals)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n_rep)), int(n_rep * 2**m)


def heat_gaussian_exact(x: np.ndarray, C: np.ndarray, s0: float, t: float) -> np.ndarray:
    """Exact solution of v_t = 1/2 sum C_ij d_ij v with v0 = exp(-|x|^2/(2 s0^2)) evaluated at points x (m, d):
    v = sqrt(det S0 / det(S0 + tC)) exp(-1/2 x' (S0 + tC)^{-1} x), S0 = s0^2 I."""
    d = C.shape[0]
    S0 = s0**2 * np.eye(d)
    St = S0 + t * C
    q = np.einsum("mi,ij,mj->m", x, np.linalg.inv(St), x)
    return np.sqrt(np.linalg.det(S0) / np.linalg.det(St)) * np.exp(-0.5 * q)
