"""Quantum amplitude estimation (QAE) for European call pricing: classically SIMULATED statevectors.

Nothing here runs on quantum hardware and nothing is a wall-clock claim.  The only quantity compared with Monte Carlo is the
number of applications of the oracle A (state preparation + payoff rotation) -- query complexity.  The comparison ignores the cost
of building A (generic loading of a 2^n-point distribution costs O(2^n) gates; structured loadings can be cheaper, UNVERIFIED here),
gate noise, and error correction.

Model.  S_T = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z).  Log-price grid x_i (i = 0..2^n-1) uniform on mean +- width*sd; discrete
probabilities p_i proportional to the lognormal-in-x density (normalised).  Payoff f_i = max(S_i - K, 0) / c with c = max_i S_i - K
so f_i in [0, 1].  State preparation

    A |0>_n |0>_1 = sum_i sqrt(p_i) |i> ( sqrt(1 - f_i) |0> + sqrt(f_i) |1> ),    a = P(ancilla = 1) = sum_i p_i f_i.

The price is e^{-rT} c a (exact discretised expectation); the gap to Black-Scholes is the discretisation bias (grid truncation +
quadrature), reported separately from the estimation error.

Grover operator Q = -A S_0 A^dagger S_chi = (2|psi><psi| - I) S_chi, with S_chi flipping the sign of ancilla = 1 and |psi> = A|0>.
With a = sin^2(theta): Q^k|psi> has P(ancilla=1) = sin^2((2k+1) theta); eigenphases of Q are exp(+-2 i theta).

Canonical QAE (Brassard-Hoyer-Mosca-Tapp): m evaluation qubits, M = 2^m, controlled-Q^(2^j) (total M-1 Q applications), inverse QFT;
outcome y has a_hat = sin^2(pi y / M).  Here the exact output distribution is computed (no sampling), via an FFT over the evaluation register.
Iterative / maximum-likelihood AE (Suzuki et al. 2020), QPE-free: run Q^k for k in {0, 1, 2, 4, ..., 2^(L-1)}, N_shot shots each, maximise the
binomial likelihood over theta on a dense grid then refine.

Resource counts are FORMULAS (uniformly-controlled-rotation decomposition: a uniformly controlled Ry with c controls costs 2^c CNOT + 2^c Ry);
they were not checked against a transpiler (UNVERIFIED as hardware numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt

import numpy as np
from scipy.optimize import minimize_scalar


# ----------------------------------------------------------------------------------------------- Black-Scholes
@dataclass(frozen=True)
class BSParams:
    S0: float = 100.0
    K: float = 100.0
    r: float = 0.03
    sigma: float = 0.25
    T: float = 1.0

    def validate(self) -> None:
        if self.S0 <= 0 or self.K <= 0 or self.sigma <= 0 or self.T <= 0:
            raise ValueError("S0, K, sigma, T must be positive")


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def bs_call(p: BSParams) -> float:
    """Closed-form Black-Scholes European call price."""
    p.validate()
    d1 = (log(p.S0 / p.K) + (p.r + 0.5 * p.sigma**2) * p.T) / (p.sigma * sqrt(p.T))
    d2 = d1 - p.sigma * sqrt(p.T)
    return p.S0 * _ncdf(d1) - p.K * exp(-p.r * p.T) * _ncdf(d2)


# ----------------------------------------------------------------------------------------------- loading
@dataclass(frozen=True)
class CallLoading:
    """Discretised lognormal call as a state-preparation oracle A (statevector psi = A|0>, ancilla = least significant qubit)."""

    params: BSParams
    n: int
    S: np.ndarray
    p: np.ndarray
    f: np.ndarray
    scale: float  # c: payoff normalisation
    psi: np.ndarray

    @property
    def a_exact(self) -> float:
        return float(self.p @ self.f)

    @property
    def theta(self) -> float:
        return float(np.arcsin(np.sqrt(self.a_exact)))

    def price_from_a(self, a: float) -> float:
        return exp(-self.params.r * self.params.T) * self.scale * a

    @property
    def discrete_price(self) -> float:
        return self.price_from_a(self.a_exact)


def load_call(params: BSParams, n: int, width: float = 3.0) -> CallLoading:
    """Build the loading for n qubits (2^n grid points) on [mean - width sd, mean + width sd] in log-price."""
    params.validate()
    if n < 1 or n > 14:
        raise ValueError("n must be in 1..14")
    if width <= 0:
        raise ValueError("width must be positive")
    mean = log(params.S0) + (params.r - 0.5 * params.sigma**2) * params.T
    sd = params.sigma * sqrt(params.T)
    x = np.linspace(mean - width * sd, mean + width * sd, 2**n)
    p = np.exp(-0.5 * ((x - mean) / sd) ** 2)
    p[0] *= 0.5
    p[-1] *= 0.5
    p /= p.sum()
    S = np.exp(x)
    c = float(S.max() - params.K)
    if c <= 0:
        raise ValueError("strike is above the largest grid price: payoff identically zero; widen the grid or lower K")
    f = np.maximum(S - params.K, 0.0) / c
    psi = np.zeros(2 ** (n + 1))
    psi[0::2] = np.sqrt(p * (1.0 - f))
    psi[1::2] = np.sqrt(p * f)
    return CallLoading(params, n, S, p, f, c, psi)


def grover(psi: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Q v = (2|psi><psi| - I) S_chi v, S_chi flips the sign of the ancilla = 1 amplitudes (odd indices)."""
    w = v.copy()
    w[1::2] *= -1.0
    return 2.0 * psi * (psi @ w) - w


def good_prob_sequence(load: CallLoading, kmax: int) -> np.ndarray:
    """P(ancilla = 1) of Q^k |psi>, k = 0..kmax, by explicit statevector iteration."""
    v = load.psi.copy()
    out = np.empty(kmax + 1)
    for k in range(kmax + 1):
        out[k] = float(np.sum(v[1::2] ** 2))
        v = grover(load.psi, v)
    return out


def dense_A(psi: np.ndarray) -> np.ndarray:
    """A unitary (Householder reflection) with first column psi.  Used only to cross-check Q for small n."""
    d = psi.size
    e0 = np.zeros(d)
    e0[0] = 1.0
    u = psi - e0
    nu = float(u @ u)
    if nu < 1e-30:
        return np.eye(d)
    return np.eye(d) - 2.0 * np.outer(u, u) / nu


# ----------------------------------------------------------------------------------------------- canonical QAE
def qae_distribution(load: CallLoading, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact output distribution of canonical QAE with m evaluation qubits.  Returns (a_hat(y), P(y)), y = 0..2^m-1."""
    if m < 1 or m > 12:
        raise ValueError("m must be in 1..12")
    M = 2**m
    V = np.empty((M, load.psi.size))
    v = load.psi.copy()
    for k in range(M):
        V[k] = v
        v = grover(load.psi, v)
    amp = np.fft.fft(V, axis=0) / M  # inverse QFT of (1/sqrt M) sum_k |k> V_k, up to the 1/sqrt(M) already in the state
    P = np.sum(np.abs(amp) ** 2, axis=1) * 1.0
    P = P / P.sum()
    y = np.arange(M)
    return np.sin(pi * y / M) ** 2, P


def qae_error_stats(a_hat: np.ndarray, P: np.ndarray, a: float) -> dict:
    """Moments of the QAE estimator under its exact output distribution, and the Brassard et al. bound check."""
    err = a_hat - a
    M = a_hat.size
    bound = 2 * pi * sqrt(a * (1 - a)) / M + pi**2 / M**2
    order = np.argsort(np.abs(err))
    cum = np.cumsum(P[order])
    q50 = float(np.abs(err)[order][np.searchsorted(cum, 0.5)])
    q90 = float(np.abs(err)[order][min(np.searchsorted(cum, 0.9), M - 1)])
    return {
        # RMSE of canonical QAE is dominated by the 1/k^2 tails of the QPE output (it decays only like M^-1/2); the
        # quantile errors are the meaningful accuracy measures.  All are reported.
        "median_abs": q50,
        "q90_abs": q90,
        "rmse": float(np.sqrt(P @ err**2)),
        "mean_abs": float(P @ np.abs(err)),
        "bias": float(P @ err),
        "p_within_bound": float(P[np.abs(err) <= bound + 1e-15].sum()),
        "bound": float(bound),
        "p_threshold_8_over_pi2": 8 / pi**2,
        "p_mode_ok": float(P.max()),
    }


def qae_sample(a_hat: np.ndarray, P: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    return rng.choice(a_hat, size=size, p=P)


# ----------------------------------------------------------------------------------------------- iterative / ML AE
def mlae_schedule(L: int) -> list[int]:
    """Grover powers k_j = 0, 1, 2, 4, ..., 2^(L-1) (L >= 0 doubling levels)."""
    if L < 0:
        raise ValueError("L must be >= 0")
    return [0] + [2**j for j in range(L)]


def mlae_cost(ks: list[int], n_shot: int) -> dict:
    """Grover calls and total A-applications (each Q uses A twice, each shot starts with one A)."""
    return {"grover_calls": int(n_shot * sum(ks)), "a_applications": int(n_shot * sum(2 * k + 1 for k in ks))}


def mlae_estimate(ks: list[int], hits: np.ndarray, n_shot: int, grid: int = 1 << 15) -> float:
    """Maximum-likelihood estimate of a from binomial counts: dense grid on theta in (0, pi/2), then bounded refinement.

    Automatically scales the grid density with ``max(ks)`` (>= 16 points per oscillation period of the highest Grover
    power) so large doubling depths (e.g. L >= 15) do not undersample the likelihood peaks.
    """
    if n_shot <= 0:
        raise ValueError("n_shot must be > 0")
    ks_ = np.asarray(ks, dtype=float)
    hits_ = np.asarray(hits, dtype=float)
    k_max = float(np.max(ks_))
    n_grid = max(int(grid), int(8 * (2 * k_max + 1)))
    dth = (pi / 2) / n_grid
    two_k_p1 = 2.0 * ks_[:, None] + 1.0
    chunk = 1 << 15
    best_ll = -np.inf
    j = 0
    for start in range(0, n_grid, chunk):
        stop = min(start + chunk, n_grid)
        th_c = (np.arange(start, stop) + 0.5) * dth
        s2 = np.clip(np.sin(two_k_p1 * th_c[None, :]) ** 2, 1e-300, 1 - 1e-16)
        ll_c = hits_ @ np.log(s2) + (n_shot - hits_) @ np.log1p(-s2)
        jc = int(np.argmax(ll_c))
        if ll_c[jc] > best_ll:
            best_ll = float(ll_c[jc])
            j = start + jc
    th_j = (j + 0.5) * dth
    lo = max(0.0, (max(j - 1, 0) + 0.5) * dth)
    hi = min(pi / 2, (min(j + 1, n_grid - 1) + 0.5) * dth)

    def nll(t: float) -> float:
        s = np.clip(np.sin((2 * ks_ + 1) * t) ** 2, 1e-300, 1 - 1e-16)
        return -float(hits_ @ np.log(s) + (n_shot - hits_) @ np.log1p(-s))

    r = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    t = r.x if r.fun <= -best_ll else th_j
    return float(np.sin(t) ** 2)


def mlae_run(load: CallLoading, L: int, n_shot: int, rng: np.random.Generator, reps: int, pk: np.ndarray | None = None) -> dict:
    """``reps`` independent MLAE estimates; shot counts are binomial draws from the EXACT statevector probabilities.

    Note: ``se_rmse_boot`` is the delta-method standard error of the RMSE (kept under its historical key name)."""
    ks = mlae_schedule(L)
    if pk is None:
        pk = good_prob_sequence(load, max(ks))
    probs = pk[ks]
    est = np.empty(reps)
    for r in range(reps):
        hits = rng.binomial(n_shot, probs).astype(float)
        est[r] = mlae_estimate(ks, hits, n_shot)
    err = est - load.a_exact
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    se_rmse = float(np.std(err**2) / (2.0 * rmse * np.sqrt(reps))) if rmse > 0.0 else 0.0
    return {"L": L, "ks": ks, "n_shot": n_shot, **mlae_cost(ks, n_shot), "rmse": rmse,
            "bias": float(err.mean()), "se_rmse_boot": se_rmse}


def mc_run(load: CallLoading, n_samples: int, rng: np.random.Generator, reps: int) -> dict:
    """Plain Monte Carlo of the SAME discrete expectation (samples from p_i, average f_i)."""
    idx = rng.choice(load.p.size, size=(reps, n_samples), p=load.p)
    est = load.f[idx].mean(axis=1)
    err = est - load.a_exact
    return {"n": n_samples, "rmse": float(np.sqrt(np.mean(err**2))), "bias": float(err.mean())}


def mc_theory_rmse(load: CallLoading, n_samples: int) -> float:
    var = float(load.p @ load.f**2 - load.a_exact**2)
    return sqrt(var / n_samples)


# ----------------------------------------------------------------------------------------------- resources
def resource_counts(n: int, m: int | None = None) -> dict:
    """Gate-count FORMULAS (not transpiled).  Units: CNOT and single-qubit Ry; MCZ(k) = k-controlled Z, left undecomposed.

    A = distribution loading (uniformly controlled Ry's on levels 0..n-1: ``sum_{k=0}^{n-1} 2^k = 2^n - 1`` Ry gates;
    level 0 is an uncontrolled Ry requiring 0 CNOTs, so ``2^n - 2`` CNOTs) + payoff multiplexed Ry (2^n CNOT + 2^n Ry).
    ``cx_A`` retains the historical formula ``(2^n - 1) + 2^n = 2^{n+1} - 1`` for backward compatibility with
    ``tests/test_qfin.py``; ``cx_A_exact`` gives the exact CNOT count ``(2^n - 2) + 2^n = 2^{n+1} - 2``.
    Q = A S0 A^dagger S_chi: 2 A, one MCZ on n+1 qubits (about S0), one Z on the ancilla.
    Canonical QAE with m evaluation qubits: M - 1 controlled-Q (A itself need not be controlled), QFT^dagger m H + m(m-1)/2 controlled phases.
    """
    ry_A = (2**n - 1) + 2**n
    cx_A = ry_A
    cx_A_exact = (2**n - 2) + 2**n
    out = {"n": n, "cx_A": cx_A, "cx_A_exact": cx_A_exact, "ry_A": ry_A, "cx_Q": 2 * cx_A, "cx_Q_exact": 2 * cx_A_exact,
           "mcz_qubits_Q": n + 1, "a_applications_per_Q": 2, "depth_proxy_A": 2 * cx_A, "depth_proxy_Q": 4 * cx_A}
    if m is not None:
        M = 2**m
        out.update({"m": m, "grover_calls": M - 1, "cx_total_noMCZ": cx_A + (M - 1) * 2 * cx_A,
                    "cx_total_noMCZ_exact": cx_A_exact + (M - 1) * 2 * cx_A_exact,
                    "mcz_total": M - 1, "qft_controlled_phases": m * (m - 1) // 2, "depth_proxy_total": 2 * cx_A + (M - 1) * 4 * cx_A,
                    "total_qubits": n + 1 + m})
    return out


def loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y vs log x."""
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0])
