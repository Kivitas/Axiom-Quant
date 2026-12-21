"""Cardinality-constrained portfolio selection as a QUBO: exact enumeration, classical heuristics, QAOA and simulated quantum annealing.

ALL quantum parts are classical statevector / path-integral Monte Carlo SIMULATIONS; nothing is a hardware or wall-clock claim, and the
data are SIMULATED (a factor-model covariance and drawn expected returns that are known by construction).

Problem.  n assets, binary x_i (hold equal weight w = x / K or not), want exactly K held.  Objective (minimise)
    f(x) = lam * w' Sigma w - mu' w,   w = x / K,
QUBO with a quadratic penalty for the cardinality constraint:
    E(x) = x' Q x + l' x + c0,   Q symmetric with zero diagonal (diagonal terms folded into l using x_i^2 = x_i),
    E(x) = f(x) + P (sum x - K)^2.
Penalty choice (exactness argument).  Flipping one asset changes f by at most B_i = |l_i^f| + 2 sum_j |Q_ij^f| (f-part only).  For an infeasible x
with |sum x - K| = d >= 1, flipping a bit toward feasibility lowers the penalty by P (2d - 1) >= P.  Hence if P > max_i B_i every infeasible
state can be strictly improved by one flip toward feasibility, so every global minimiser of E is feasible and equals the minimiser of f
(verified by brute force in the tests).  ``penalty_mult`` scales this P; large multiples make the landscape harder for QAOA/annealers.

Bit convention: asset j is bit j of the basis-state index (index = sum_j x_j 2^j).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log, pi, tanh

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize


# ----------------------------------------------------------------------------------------------- instance
@dataclass(frozen=True)
class Portfolio:
    Sigma: np.ndarray
    mu: np.ndarray
    K: int
    lam: float
    seed: int | None = None

    @property
    def n(self) -> int:
        return int(self.mu.size)


def make_portfolio(n: int, K: int, seed: int, n_factors: int = 3, lam: float = 3.0, loading_mean: float = 0.10) -> Portfolio:
    """Simulated universe: Sigma = B B' + diag(d) (factor model, positive definite by construction), mu drawn.  Known truth, not market data."""
    if not (1 <= K < n):
        raise ValueError("need 1 <= K < n")
    rng = np.random.default_rng(seed)
    B = rng.normal(0.0, 0.12, size=(n, n_factors)) + loading_mean
    d = rng.uniform(0.02, 0.06, size=n) ** 2 * 4
    Sigma = B @ B.T + np.diag(d)
    mu = rng.uniform(0.02, 0.14, size=n)
    return Portfolio(Sigma, mu, K, lam, seed)


def objective(inst: Portfolio, x: np.ndarray) -> float:
    """f(x) for a 0/1 vector with sum x == K (equal weights)."""
    x = np.asarray(x, float)
    if int(round(x.sum())) != inst.K:
        raise ValueError("cardinality violated")
    w = x / inst.K
    return float(inst.lam * w @ inst.Sigma @ w - inst.mu @ w)


@dataclass(frozen=True)
class QUBO:
    Q: np.ndarray  # symmetric, zero diagonal
    l: np.ndarray  # noqa: E741
    c0: float
    P: float
    B_max: float
    inst: Portfolio

    @property
    def n(self) -> int:
        return int(self.l.size)

    def energy(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return np.einsum("ri,ij,rj->r", X, self.Q, X) + X @ self.l + self.c0


def to_qubo(inst: Portfolio, penalty_mult: float = 1.05) -> QUBO:
    if penalty_mult <= 0:
        raise ValueError("penalty_mult must be positive")
    n, K = inst.n, inst.K
    Qf = inst.lam / K**2 * inst.Sigma
    lf = -inst.mu / K + np.diag(Qf).copy()
    Qf = Qf - np.diag(np.diag(Qf))
    B = np.abs(lf) + 2.0 * np.abs(Qf).sum(axis=1)
    B_max = float(B.max())
    P = penalty_mult * B_max
    Q = Qf + P * (np.ones((n, n)) - np.eye(n))
    l = lf + P * (1.0 - 2.0 * K)  # noqa: E741
    return QUBO(Q, l, P * K**2, P, B_max, inst)


def _bits(k: int) -> np.ndarray:
    i = np.arange(2**k)
    return ((i[:, None] >> np.arange(k)[None, :]) & 1).astype(float)


def all_energies(q: QUBO) -> np.ndarray:
    """E over all 2^n states (index = sum x_j 2^j) by a low/high bit split; exact, n <= ~22."""
    n = q.n
    if n > 22:
        raise ValueError("n too large for enumeration")
    a = n // 2
    b = n - a
    Xl, Xh = _bits(a), _bits(b)
    El = np.einsum("ri,ij,rj->r", Xl, q.Q[:a, :a], Xl) + Xl @ q.l[:a]
    Eh = np.einsum("ri,ij,rj->r", Xh, q.Q[a:, a:], Xh) + Xh @ q.l[a:]
    cross = 2.0 * (Xh @ q.Q[a:, :a]) @ Xl.T
    return (Eh[:, None] + El[None, :] + cross + q.c0).ravel()


def popcount_table(n: int) -> np.ndarray:
    i = np.arange(2**n)
    c = np.zeros(2**n, dtype=np.int64)
    for j in range(n):
        c += (i >> j) & 1
    return c


def index_to_x(i: int, n: int) -> np.ndarray:
    return np.array([(i >> j) & 1 for j in range(n)], dtype=float)


def brute_force(q: QUBO) -> dict:
    """Exact optimum of the QUBO and of the cardinality-constrained problem (they must coincide for penalty_mult > 1)."""
    E = all_energies(q)
    pc = popcount_table(q.n)
    feas = pc == q.inst.K
    i_q = int(np.argmin(E))
    Ef = np.where(feas, E, np.inf)
    i_f = int(np.argmin(Ef))
    return {"E": E, "feasible": feas, "i_qubo": i_q, "E_qubo": float(E[i_q]), "i_feas": i_f, "E_feas": float(E[i_f]),
            "E_max": float(E.max()), "E_mean": float(E.mean()), "E_feas_max": float(E[feas].max()),
            "n_opt": int(np.sum(E <= E[i_q] + 1e-12))}


# ----------------------------------------------------------------------------------------------- classical baselines
def greedy_forward(inst: Portfolio) -> tuple[np.ndarray, float]:
    """Forward selection: add the asset minimising the equal-weight objective of the current set, until K."""
    chosen: list[int] = []
    for _ in range(inst.K):
        best, bi = np.inf, -1
        for i in range(inst.n):
            if i in chosen:
                continue
            s = chosen + [i]
            m = len(s)
            v = inst.lam * inst.Sigma[np.ix_(s, s)].sum() / m**2 - inst.mu[s].sum() / m
            if v < best:
                best, bi = v, i
        chosen.append(bi)
    x = np.zeros(inst.n)
    x[chosen] = 1.0
    return x, objective(inst, x)


def greedy_swap(inst: Portfolio, x0: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Greedy forward + best-improvement 1-swap local search until no swap helps (a strong cheap classical baseline)."""
    x = (greedy_forward(inst)[0] if x0 is None else x0.copy())
    cur = objective(inst, x)
    improved = True
    while improved:
        improved = False
        best, move = cur, None
        for i in np.flatnonzero(x == 1):
            for j in np.flatnonzero(x == 0):
                y = x.copy()
                y[i], y[j] = 0.0, 1.0
                v = objective(inst, y)
                if v < best - 1e-15:
                    best, move = v, (i, j)
        if move is not None:
            x[move[0]], x[move[1]] = 0.0, 1.0
            cur, improved = best, True
    return x, cur


def milp_exact(inst: Portfolio, time_limit: float = 60.0) -> dict:
    """Exact solution by scipy.optimize.milp (HiGHS) after McCormick linearisation of the products y_ij = x_i x_j (exact for binaries).

    minimise  lam/K^2 [ sum_i S_ii x_i + 2 sum_{i<j} S_ij y_ij ] - mu'x / K,  sum x = K,
    y_ij <= x_i, y_ij <= x_j, y_ij >= x_i + x_j - 1.  (scipy has no MIQP solver; this is the exact linear reformulation.)
    """
    n, K = inst.n, inst.K
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = len(pairs)
    c = np.zeros(n + m)
    c[:n] = inst.lam / K**2 * np.diag(inst.Sigma) - inst.mu / K
    for t, (i, j) in enumerate(pairs):
        c[n + t] = 2.0 * inst.lam / K**2 * inst.Sigma[i, j]
    A = np.zeros((3 * m + 1, n + m))
    lo = np.full(3 * m + 1, -np.inf)
    hi = np.zeros(3 * m + 1)
    for t, (i, j) in enumerate(pairs):
        A[3 * t, n + t], A[3 * t, i] = 1.0, -1.0  # y - x_i <= 0
        A[3 * t + 1, n + t], A[3 * t + 1, j] = 1.0, -1.0  # y - x_j <= 0
        A[3 * t + 2, n + t], A[3 * t + 2, i], A[3 * t + 2, j] = -1.0, 1.0, 1.0  # x_i + x_j - y <= 1
        hi[3 * t + 2] = 1.0
    A[3 * m, :n] = 1.0
    lo[3 * m], hi[3 * m] = K, K
    integrality = np.concatenate([np.ones(n), np.zeros(m)])
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    if res.x is None:
        return {"status": int(res.status), "message": str(res.message), "obj": None, "x": None}
    x = np.round(res.x[:n])
    return {"status": int(res.status), "message": str(res.message), "obj": objective(inst, x), "x": x}


# ----------------------------------------------------------------------------------------------- simulated annealing
def simulated_annealing(q: QUBO, sweeps: int, restarts: int, rng: np.random.Generator, T0: float | None = None,
                        T1: float | None = None) -> dict:
    """Single-flip Metropolis, geometric schedule T0 -> T1 (in units of B_max), ``restarts`` independent chains run in parallel.

    Cost model: flips attempted = sweeps * n per chain.  Returns the best energy VISITED per chain and the final one.
    """
    n = q.n
    base = q.B_max if q.B_max > 0.0 else 1.0
    T0 = 1.0 * base if T0 is None else T0
    T1 = 0.01 * base if T1 is None else T1
    X = (rng.random((restarts, n)) < 0.5).astype(float)
    Qx = X @ q.Q
    E = q.energy(X)
    best = E.copy()
    temps = T0 * (T1 / T0) ** (np.arange(sweeps) / max(sweeps - 1, 1)) if T0 > 0.0 else np.zeros(sweeps)
    for T in temps:
        for i in rng.permutation(n):
            d = 1.0 - 2.0 * X[:, i]
            dE = d * (q.l[i] + 2.0 * Qx[:, i])
            if T > 0.0:
                acc = (dE <= 0) | (rng.random(restarts) < np.exp(-np.clip(dE, 0, None) / T))
            else:
                acc = dE <= 0
            if acc.any():
                X[acc, i] += d[acc]
                Qx[acc] += d[acc, None] * q.Q[i][None, :]
                E[acc] += dE[acc]
                best = np.minimum(best, E)
    return {"best": best, "final": E, "flips_per_chain": sweeps * n}


def simulated_annealing_swap(q: QUBO, sweeps: int, restarts: int, rng: np.random.Generator, T0: float | None = None,
                             T1: float | None = None) -> dict:
    """Metropolis simulated annealing INSIDE the feasible set: the move swaps one held and one unheld asset (cardinality never changes).

    This is the natural strong classical annealer for a cardinality constraint (no penalty barrier).  Temperatures default to
    T0 = std of the energy change of random swaps from random feasible states, T1 = T0 / 100.  One sweep = n attempted swaps.
    """
    n, K = q.n, q.inst.K

    def start():
        keys = rng.random((restarts, n))
        X = np.zeros((restarts, n))
        np.put_along_axis(X, np.argsort(keys, axis=1)[:, :K], 1.0, axis=1)
        return X

    X = start()
    Qx = X @ q.Q
    E = q.energy(X)

    def propose(X):
        i = np.argmax(rng.random(X.shape) * X, axis=1)
        j = np.argmax(rng.random(X.shape) * (1.0 - X), axis=1)
        return i, j

    def dE_of(X, Qx, i, j):
        r = np.arange(X.shape[0])
        return 2.0 * (Qx[r, j] - Qx[r, i]) - 2.0 * q.Q[i, j] + q.l[j] - q.l[i]

    if T0 is None:
        n_probe = max(1, (32 + restarts - 1) // restarts)
        dEs = [dE_of(X, Qx, *propose(X)) for _ in range(n_probe)]
        T0 = float(np.std(np.concatenate(dEs)))
    T1 = T0 / 100.0 if T1 is None else T1
    best = E.copy()
    temps = T0 * (T1 / T0) ** (np.arange(sweeps) / max(sweeps - 1, 1)) if T0 > 0.0 else np.zeros(sweeps)
    r = np.arange(restarts)
    for T in temps:
        for _ in range(n):
            i, j = propose(X)
            dE = dE_of(X, Qx, i, j)
            if T > 0.0:
                acc = (dE <= 0) | (rng.random(restarts) < np.exp(-np.clip(dE, 0, None) / T))
            else:
                acc = dE <= 0
            ra = r[acc]
            if ra.size:
                X[ra, i[acc]] -= 1.0
                X[ra, j[acc]] += 1.0
                Qx[ra] += q.Q[j[acc]] - q.Q[i[acc]]
                E[ra] += dE[acc]
                best = np.minimum(best, E)
    return {"best": best, "final": E, "flips_per_chain": sweeps * n, "T0": T0, "T1": T1}


# ----------------------------------------------------------------------------------------------- path-integral SQA
def sqa(q: QUBO, sweeps: int, restarts: int, rng: np.random.Generator, replicas: int = 16, beta: float = 20.0,
        gamma0: float = 2.0, gamma1: float = 0.02) -> dict:
    """Path-integral (Suzuki-Trotter) simulated quantum annealing of H(s) = E/B_max - Gamma(s) sum_i sigma^x_i, linear Gamma schedule.

    P replicas on a ring with inter-replica coupling J = -(1/2) ln tanh(beta Gamma / P) (exact transfer-matrix identity for one spin).
    This is classical Monte Carlo of the quantum Ising path integral (sign-problem free), NOT a quantum device; its dynamics are not the
    real-time dynamics of an annealer.  ``best`` is the best energy among all replicas ever visited per restart.
    """
    if gamma0 <= 0.0 or gamma1 <= 0.0:
        raise ValueError("gamma0 and gamma1 must be > 0")
    if replicas < 2:
        raise ValueError("replicas must be >= 2")
    n, P = q.n, replicas
    sc = q.B_max if q.B_max > 0.0 else 1.0
    X = (rng.random((restarts, P, n)) < 0.5).astype(float)
    Qx = np.einsum("rpj,ji->rpi", X, q.Q)
    E = np.stack([q.energy(X[:, p]) for p in range(P)], axis=1)
    best = E.min(axis=1)
    for s in range(sweeps):
        G = gamma0 + (gamma1 - gamma0) * s / max(sweeps - 1, 1)
        J = -0.5 * log(tanh(beta * G / P))
        for p in range(P):
            pm, pp = (p - 1) % P, (p + 1) % P
            for i in rng.permutation(n):
                d = 1.0 - 2.0 * X[:, p, i]
                dE = d * (q.l[i] + 2.0 * Qx[:, p, i])
                sp = 2.0 * X[:, p, i] - 1.0
                nb = (2.0 * X[:, pm, i] - 1.0) + (2.0 * X[:, pp, i] - 1.0)
                dS = (beta / P) * dE / sc + 2.0 * J * sp * nb
                acc = (dS <= 0) | (rng.random(restarts) < np.exp(-np.clip(dS, 0, None)))
                if acc.any():
                    X[acc, p, i] += d[acc]
                    Qx[acc, p] += d[acc, None] * q.Q[i][None, :]
                    E[acc, p] += dE[acc]
        best = np.minimum(best, E.min(axis=1))
    return {"best": best, "final_min": E.min(axis=1), "flips_per_chain": sweeps * n * P}


# ----------------------------------------------------------------------------------------------- QAOA (statevector)
def _rx_all(psi: np.ndarray, beta: float, n: int) -> np.ndarray:
    c, s = np.cos(beta), -1j * np.sin(beta)
    for j in range(n):
        v = psi.reshape(-1, 2, 2**j)
        psi = (c * v + s * v[:, ::-1, :]).reshape(-1)
    return psi


def qaoa_state(diag: np.ndarray, n: int, gammas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    """|gamma, beta> = prod_l [ exp(-i beta_l sum X) exp(-i gamma_l C) ] |+>^n, C = diag (a vector over the 2^n basis states)."""
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(gammas, betas, strict=True):
        psi = psi * np.exp(-1j * g * diag)
        psi = _rx_all(psi, b, n)
    return psi


def _pair_indices(n: int, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(2**n)
    ba, bb = (i >> a) & 1, (i >> b) & 1
    i01 = i[(ba == 0) & (bb == 1)]
    return i01, i01 ^ ((1 << a) | (1 << b))


def dicke_state(n: int, K: int) -> np.ndarray:
    pc = popcount_table(n)
    psi = (pc == K).astype(complex)
    return psi / np.linalg.norm(psi)


def qaoa_xy_state(diag: np.ndarray, n: int, K: int, gammas: np.ndarray, betas: np.ndarray, pairs_cache: list) -> np.ndarray:
    """Constraint-preserving QAOA: Dicke start, phase separator exp(-i g C), ring XY mixer exp(-i b (XX+YY)/2) on even then odd bonds.

    Each XY bond acts as cos(b) I - i sin(b) X on span{|01>,|10>}, so the Hamming weight is conserved exactly (no penalty needed).
    """
    psi = dicke_state(n, K)
    for g, b in zip(gammas, betas, strict=True):
        psi = psi * np.exp(-1j * g * diag)
        c, s = np.cos(b), -1j * np.sin(b)
        for i01, i10 in pairs_cache:
            u, v = psi[i01], psi[i10]
            psi[i01], psi[i10] = c * u + s * v, c * v + s * u
    return psi


def ring_pairs(n: int) -> list:
    if n < 2:
        raise ValueError("ring_pairs requires n >= 2")
    bonds = [(j, (j + 1) % n) for j in range(0, n - 1, 2)] + [(j, (j + 1) % n) for j in range(1, n - 1, 2)]
    if n > 2:
        bonds.append((n - 1, 0))
    return [_pair_indices(n, a, b) for a, b in bonds]


@dataclass
class QAOAResult:
    p: int
    energy: float
    ar: float
    p_opt: float
    p_feas: float
    gammas: np.ndarray
    betas: np.ndarray
    evals: int
    restart_energies: list
    restart_p_opt: list
    prob: np.ndarray | None = None


def _scaled(diag: np.ndarray) -> tuple[np.ndarray, float]:
    sd = float(diag.std())
    return (diag - diag.mean()) / (sd if sd > 0 else 1.0), sd


def qaoa_optimize(diag: np.ndarray, n: int, p: int, restarts: int, rng: np.random.Generator, E_opt: float, E_worst: float,
                  opt_mask: np.ndarray, feas_mask: np.ndarray, prev: np.ndarray | None = None, maxiter: int = 200,
                  method: str = "COBYLA", xy_K: int | None = None, pairs_cache: list | None = None) -> QAOAResult:
    """Optimise <C> over 2p angles with scipy from ``restarts`` random starts (+ one INTERP-style start from the p-1 optimum when ``prev`` given).

    The cost vector is standardised (zero mean, unit std) so gamma ~ O(1).  The reported run is the one with the LOWEST ENERGY (what a user
    could select without knowing the optimum); p_opt/p_feas of that run are reported, and the per-restart spread is returned too.
    AR = (E_worst - <C>) / (E_worst - E_opt) over the energies of the problem actually optimised (E_worst = max over all states).
    """
    cs, _ = _scaled(diag)
    evals = [0]

    def state(th):
        g, b = th[:p], th[p:]
        if xy_K is None:
            return qaoa_state(cs, n, g, b)
        return qaoa_xy_state(cs, n, xy_K, g, b, pairs_cache)

    def f(th):
        evals[0] += 1
        psi = state(th)
        return float(np.real(np.sum(np.abs(psi) ** 2 * diag)))

    starts = [np.concatenate([rng.uniform(0.0, 1.0, p), rng.uniform(0.0, pi / 2, p)]) for _ in range(restarts)]
    if prev is not None:  # INTERP (Zhou et al.): linear interpolation of the (p-1)-layer optimum to p layers
        pg, pb = prev[: p - 1], prev[p - 1:]
        t = np.linspace(0, 1, p)
        starts.append(np.concatenate([np.interp(t, np.linspace(0, 1, p - 1), pg), np.interp(t, np.linspace(0, 1, p - 1), pb)])
                      if p > 2 else np.concatenate([np.full(p, pg[0]), np.full(p, pb[0])]))
    best, best_th, ens, pops = np.inf, None, [], []
    for th0 in starts:
        if method == "COBYLA":
            r = minimize(f, th0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
        else:
            r = minimize(f, th0, method=method, options={"maxiter": maxiter})
        ens.append(float(r.fun))
        psi = state(r.x)
        pops.append(float(np.sum(np.abs(psi[opt_mask]) ** 2)))
        if r.fun < best:
            best, best_th = float(r.fun), r.x
    psi = state(best_th)
    prob = np.abs(psi) ** 2
    denom = E_worst - E_opt
    ar = 1.0 if denom == 0.0 else (E_worst - best) / denom
    return QAOAResult(p, best, ar, float(prob[opt_mask].sum()), float(prob[feas_mask].sum()),
                      best_th[:p], best_th[p:], evals[0], ens, pops, prob)


def qaoa_best_sampled(diag: np.ndarray, n: int, th: np.ndarray, p: int, shots: int, rng: np.random.Generator,
                      feas_mask: np.ndarray) -> float:
    """Best FEASIBLE energy among ``shots`` samples from the optimised QAOA state (inf if no shot is feasible)."""
    cs, _ = _scaled(diag)
    prob = np.abs(qaoa_state(cs, n, th[:p], th[p:])) ** 2
    prob /= prob.sum()
    idx = rng.choice(prob.size, size=shots, p=prob)
    ok = feas_mask[idx]
    return float(diag[idx[ok]].min()) if ok.any() else float("inf")


def gradient_variance(diag: np.ndarray, n: int, p: int, samples: int, rng: np.random.Generator, eps: float = 1e-4) -> float:
    """Var over uniformly random angles of d<C>/d gamma_1 (central difference), cost standardised.  A barren-plateau diagnostic."""
    cs, _ = _scaled(diag)
    gs = np.empty(samples)
    for s in range(samples):
        th = np.concatenate([rng.uniform(0, 2 * pi, p), rng.uniform(0, pi, p)])

        def e(t):
            return float(np.real(np.sum(np.abs(qaoa_state(cs, n, t[:p], t[p:])) ** 2 * cs)))

        tp, tm = th.copy(), th.copy()
        tp[0] += eps
        tm[0] -= eps
        gs[s] = (e(tp) - e(tm)) / (2 * eps)
    return float(gs.var(ddof=1))
