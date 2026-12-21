"""Phase 7 / gaugeqft: gauge-theory (holonomy) view of triangular arbitrage and a Feynman-diagram expansion of a toy
nonlinear transient-impact model.  EVERYTHING market-related here is an ANALOGY; nothing is a claim about markets.

PART A  Holonomy of the log exchange-rate connection (Ilinski-style language, discrete version)
------------------------------------------------------------------------------------------------
n currencies.  ``S[a, b]`` = number of units of b per unit of a.  Connection (edge variable) ``A[a, b] = log S[a, b]``.
Reciprocity ``S[a,b] S[b,a] = 1`` means ``A`` is antisymmetric.  Plaquette (triangle) holonomy::

    H(a, b, c) = A[a,b] + A[b,c] + A[c,a] = log(S_ab S_bc S_ca)          (cyclic, orientation a->b->c->a)

* "Pure gauge" (no arbitrage, one numeraire price per currency P_a): ``A[a,b] = phi_a - phi_b`` with ``phi = log P``;
  then ``H = 0`` EXACTLY (telescoping), and ``H`` is invariant under any re-gauging ``phi -> phi + chi``.
* Curvature: ``H != 0``.  On the complete graph the edge field splits uniquely (least squares) into a gradient part
  ``phi_a - phi_b`` with ``phi_a = (1/n) sum_b A[a,b]`` and a curl part ``C`` with ``sum_b C[a,b] = 0``;
  ``sum_{a<b<c} H^2 = n * sum_{a<b} C^2`` (verified numerically in the tests).
* Holonomy != 0 on observed quotes is NOT an arbitrage opportunity: it is only a candidate, and disappears once
  bid/ask spreads, non-synchronous quote times and rounding are accounted for.  That is a statement about the data, see the benchmark.

PART B  Perturbative (Feynman-diagram) expansion of a toy nonlinear impact model
---------------------------------------------------------------------------------
Overdamped stochastic process (analogy: a transient price impact / inventory deviation ``x`` driven by order-flow noise,
mean-reverting at rate ``m`` with a cubic nonlinearity ``lam``)::

    dx = (h - m x - lam x^3) dt + sqrt(2 D) dW,      V(x) = m x^2/2 + lam x^4/4 - h x,     p_stat(x) ~ exp(-V/D).

``m = 1/tau`` is the "mass", ``D`` plays the role of hbar (noise strength), ``lam`` of the coupling, ``h`` of a constant external
source (a metaorder-like drift).  ``lam = 0`` is the Ornstein-Uhlenbeck (linear propagator) model with propagator
``G0 = D/m`` (equal time).  Two expansions, both checked against numerically exact (quadrature / spectral) truth:

(B1) COUPLING expansion (h = 0) in ``g = lam G0 / m``:  <x^2>/G0 = 1 - 3 g + 24 g^2 - 297 g^3 + 4896 g^4 ...  Diagrams:
     tree = bare propagator (the 1); O(g) = one-loop tadpole (symmetry factor 3); O(g^2) = double-tadpole (chain), nested tadpole and
     the two-loop sunset; counts are enumerated by brute-force Wick contraction.  The series has ZERO radius of convergence (Dyson):
     the coefficients grow factorially, truncated sums are best at an optimal order and then diverge.  Pade resummation is tested.
(B2) LOOP (= small noise D) expansion with source ``h``: <x> = x* + D x1 + O(D^2) with tree ``x*`` the root of ``m x + lam x^3 = h``
     (sum of all tree diagrams, nonperturbative in lam h^2) and one-loop ``x1 = - V'''(x*) / (2 V''(x*)^2)``.  The expansion
     breaks down when ``V''(x*) -> 0`` (bifurcation / m < 0, symmetry breaking).
(B3) DYNAMIC first order: ``C(t) = <x(0) x(t)> = G0 e^{-m t} [1 - 3 g (1 + m t)] + O(g^2)`` (the tadpole is a mass shift
     ``m -> m + 3 lam G0``), checked against the exact spectral decomposition of the Fokker-Planck operator.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import factorial

import numpy as np
from scipy.linalg import eigh_tridiagonal

# =====================================================================================================================
# PART A: holonomy
# =====================================================================================================================


def triangles(n: int) -> np.ndarray:
    """All unordered triples a<b<c, shape (K, 3), K = C(n, 3)."""
    if n < 3:
        raise ValueError("need at least 3 currencies")
    return np.array(list(combinations(range(n), 3)), dtype=int)


def pure_gauge_log_rates(phi: np.ndarray) -> np.ndarray:
    """Log-rate connection from log numeraire prices ``phi`` (shape (n,) or (T, n)): A[a,b] = phi_a - phi_b (units of b per a)."""
    phi = np.asarray(phi, dtype=float)
    return phi[..., :, None] - phi[..., None, :]


def check_antisymmetric(A: np.ndarray, atol: float = 1e-12) -> None:
    A = np.asarray(A)
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be (..., n, n)")
    if not np.allclose(A, -np.swapaxes(A, -1, -2), atol=atol, equal_nan=True):
        raise ValueError("connection is not antisymmetric (reciprocity S_ab S_ba = 1 violated)")


def holonomy(A: np.ndarray, tri: np.ndarray | None = None) -> np.ndarray:
    """H(a,b,c) = A[a,b] + A[b,c] + A[c,a] for each triangle (a,b,c) in ``tri``; shape (..., K)."""
    A = np.asarray(A, dtype=float)
    tri = triangles(A.shape[-1]) if tri is None else np.asarray(tri)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return A[..., a, b] + A[..., b, c] + A[..., c, a]


def inject_curvature(A: np.ndarray, tri: tuple[int, int, int], kappa: float) -> np.ndarray:
    """Add ``kappa`` to edge (c -> a) (and -kappa to (a -> c), keeping reciprocity).  H(a,b,c) increases by exactly kappa.

    Other triangles containing the edge {a, c} change by +-kappa according to orientation (see :func:`predicted_holonomy_shift`)."""
    a, b, c = tri
    if len({a, b, c}) != 3:
        raise ValueError("triangle needs 3 distinct nodes")
    B = np.array(A, dtype=float, copy=True)
    B[..., c, a] += kappa
    B[..., a, c] -= kappa
    return B


def predicted_holonomy_shift(n: int, tri: tuple[int, int, int], kappa: float) -> np.ndarray:
    """Exact holonomy of the injected-curvature field over ALL triangles (a<b<c) when the base field is pure gauge."""
    a, _, c = tri
    out = []
    for x, y, z in triangles(n):
        # edge (c->a) appears in the cycle x->y->z->x with sign +1, as (a->c) with sign -1
        edges = {(x, y), (y, z), (z, x)}
        out.append(kappa if (c, a) in edges else (-kappa if (a, c) in edges else 0.0))
    return np.array(out)


def hodge_split(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares split on the complete graph: (potential phi_a = mean_b A[a,b], curl part C = A - (phi_a - phi_b))."""
    A = np.asarray(A, dtype=float)
    check_antisymmetric(A)
    phi = A.mean(axis=-1)
    C = A - (phi[..., :, None] - phi[..., None, :])
    return phi, C


def holonomy_noise_std(sigma_edge: float) -> float:
    """If each of the 3 independent edge quotes carries iid additive log-noise of std sigma, std(H) = sqrt(3) sigma."""
    return float(np.sqrt(3.0) * sigma_edge)


def rounding_std(values: np.ndarray, decimals: int) -> np.ndarray:
    """Std of the log-rate rounding error for a quote rounded to ``decimals`` places (uniform error of width 10^-decimals):
    sd(log) = 10^-decimals / sqrt(12) / value."""
    return 10.0 ** (-decimals) / np.sqrt(12.0) / np.asarray(values, dtype=float)


# =====================================================================================================================
# PART B: toy nonlinear impact model, exact truth and perturbation theory
# =====================================================================================================================


def _dfact(n: int) -> int:
    """(n)!! for odd n (also (-1)!! = 1)."""
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def gauss_moment(p: int) -> int:
    """E[y^p] for y ~ N(0,1) (exact integer): (p-1)!! for even p, 0 for odd p."""
    return 0 if p % 2 else _dfact(p - 1)


def series_moment(j2: int, K: int) -> list[Fraction]:
    """EXACT rational coefficients c_0..c_K of <y^{j2}> = sum_k c_k g^k, weight exp(-y^2/2 - g y^4/4), j2 even.

    Numerator N = sum_k (-1/4)^k/k! M_{j2+4k} g^k, normaliser Z = sum_k (-1/4)^k/k! M_{4k} g^k, series division N/Z."""
    if j2 % 2:
        raise ValueError("j2 must be even (odd moments vanish at h = 0)")
    num = [Fraction((-1) ** k, 4**k * factorial(k)) * gauss_moment(j2 + 4 * k) for k in range(K + 1)]
    den = [Fraction((-1) ** k, 4**k * factorial(k)) * gauss_moment(4 * k) for k in range(K + 1)]
    out: list[Fraction] = []
    for k in range(K + 1):
        s = num[k] - sum((out[i] * den[k - i] for i in range(k)), Fraction(0))
        out.append(s / den[0])
    return out


def exact_moment(g: float, j2: int, n_grid: int = 40001) -> float:
    """<y^{j2}> under exp(-y^2/2 - g y^4/4), by trapezoid quadrature (spectrally accurate for this analytic, rapidly decaying integrand)."""
    if g < 0:
        raise ValueError("g must be >= 0 for a convergent quartic integral")
    L = 12.0
    y = np.linspace(-L, L, n_grid)
    w = np.exp(-(y**2) / 2 - g * y**4 / 4)
    return float(np.sum(w * y**j2) / np.sum(w))


def partial_sum(coef: list[Fraction], g: float, order: int) -> float:
    return float(sum(float(coef[k]) * g**k for k in range(order + 1)))


def pade(coef: list[Fraction], L: int, M: int) -> tuple[list[Fraction], list[Fraction]]:
    """[L/M] Pade approximant (exact rational arithmetic): returns (numerator p_0..p_L, denominator q_0..q_M with q_0=1)."""
    if L + M >= len(coef):
        raise ValueError("need coefficients up to order L+M")
    # solve sum_{j=1..M} q_j c_{L+i-j} = -c_{L+i}, i = 1..M
    Mx = [[coef[L + i - j] if L + i - j >= 0 else Fraction(0) for j in range(1, M + 1)] for i in range(1, M + 1)]
    rhs = [-coef[L + i] for i in range(1, M + 1)]
    n = M
    for col in range(n):  # exact Gaussian elimination
        piv = next((r for r in range(col, n) if Mx[r][col] != 0), None)
        if piv is None:
            raise ValueError(f"degenerate [{L}/{M}] Pade system (singular matrix at column {col})")
        Mx[col], Mx[piv] = Mx[piv], Mx[col]
        rhs[col], rhs[piv] = rhs[piv], rhs[col]
        for r in range(n):
            if r != col and Mx[r][col] != 0:
                f = Mx[r][col] / Mx[col][col]
                Mx[r] = [a - f * b for a, b in zip(Mx[r], Mx[col])]
                rhs[r] -= f * rhs[col]
    q = [Fraction(1)] + [rhs[i] / Mx[i][i] for i in range(n)]
    p = [sum((q[j] * coef[i - j] for j in range(0, min(i, M) + 1)), Fraction(0)) for i in range(L + 1)]
    return p, q


def pade_eval(p: list[Fraction], q: list[Fraction], g: float) -> float:
    return float(sum(float(a) * g**i for i, a in enumerate(p)) / sum(float(b) * g**i for i, b in enumerate(q)))


def wick_diagrams_order2() -> dict:
    """Brute-force Wick enumeration of the O(g^2) correction to <y^2>: legs a,b (external) and 4 legs at each of two vertices.

    Keeps pairings whose graph on {a, b, v1, v2} is connected (disconnected vacuum bubbles cancel against the normaliser).
    Contribution to the coefficient of g^2 is count / (2! * 4^2).  Classified by (#lines v1-v2, self-loops per vertex)."""
    legs = [("a", 0), ("b", 0)] + [("v1", i) for i in range(4)] + [("v2", i) for i in range(4)]

    def pairings(lst):
        if not lst:
            yield []
            return
        first = lst[0]
        for i in range(1, len(lst)):
            rest = lst[1:i] + lst[i + 1 :]
            for p in pairings(rest):
                yield [(first, lst[i])] + p

    def connected(pr):
        par = {"a": "a", "b": "b", "v1": "v1", "v2": "v2"}

        def f(x):
            while par[x] != x:
                x = par[x]
            return x

        for (x, _), (y, _) in pr:
            par[f(x)] = f(y)
        return len({f(v) for v in par}) == 1

    classes: dict[str, int] = {}
    total = 0
    for pr in pairings(legs):
        if not connected(pr):
            continue
        total += 1
        n12 = sum(1 for (x, _), (y, _) in pr if {x, y} == {"v1", "v2"})
        loops = tuple(sorted(sum(1 for (x, _), (y, _) in pr if x == y == v) for v in ("v1", "v2")))
        if n12 == 3:
            name = "sunset (2 loops, 1PI)"
        elif n12 == 1 and loops == (1, 1):
            name = "chain: two tadpoles in series on the line"
        elif n12 == 2 and loops == (0, 1):
            name = "nested: tadpole on the loop of a tadpole"
        else:
            name = f"other(n12={n12},loops={loops})"
        classes[name] = classes.get(name, 0) + 1
    scale = Fraction(1, 2 * 16)
    return {"n_connected_pairings": total, "classes": classes, "coefficient": float(scale * total),
            "class_contrib": {k: float(scale * v) for k, v in classes.items()}}


# ---- (B2) loop expansion with a source ---------------------------------------------------------------------------


def tree_solution(m: float, lam: float, h: float) -> float:
    """Classical (tree) solution: real root of m x + lam x^3 = h that globally minimises V(x) = m x^2/2 + lam x^4/4 - h x."""
    if lam < 0:
        raise ValueError("lam must be >= 0 for a confining potential")
    if lam == 0.0:
        if m <= 0.0:
            raise ValueError("no stable classical solution for lam == 0 and m <= 0")
        return float(h / m)
    r = np.roots([lam, 0.0, m, -h])
    r = np.sort(r[np.abs(r.imag) < 1e-9].real)
    mins = [x for x in r if m + 3 * lam * x * x > 0]
    if not mins:
        raise ValueError("no stable classical solution")
    return float(min(mins, key=lambda x: 0.5 * m * x * x + 0.25 * lam * x**4 - h * x))


def one_loop_shift(m: float, lam: float, h: float) -> float:
    """Coefficient x1 of D in <x> = x* + D x1 + O(D^2): x1 = - V'''(x*) / (2 V''(x*)^2), V''' = 6 lam x*, V'' = m + 3 lam x*^2."""
    xs = tree_solution(m, lam, h)
    return float(-6.0 * lam * xs / (2.0 * (m + 3 * lam * xs * xs) ** 2))


def exact_mean(m: float, lam: float, h: float, D: float, n_grid: int = 200001) -> float:
    """<x> under p ~ exp(-V/D) by trapezoid quadrature on a log-weight stabilised grid."""
    scale = max(np.sqrt(D / max(abs(m), 1e-3)), 1.0) * 6 + abs(h / m if m > 0 else 0) + (D / max(lam, 1e-12)) ** 0.25 * 4
    x = np.linspace(-scale - 3, scale + 3, n_grid)
    lw = -(m * x**2 / 2 + lam * x**4 / 4 - h * x) / D
    w = np.exp(lw - lw.max())
    return float(np.sum(w * x) / np.sum(w))


# ---- (B3) dynamics -----------------------------------------------------------------------------------------------


def autocorr_exact(m: float, lam: float, D: float, ts: np.ndarray, n_grid: int = 4001, n_eig: int = 30) -> np.ndarray:
    """Exact stationary autocovariance C(t) = <x(0) x(t)> (h = 0) from the spectrum of the Fokker-Planck operator.

    With psi0 ~ exp(-V/2D), H = -D d^2 + V'^2/(4D) - V''/2 is symmetric with H psi0 = 0 and C(t) = sum_n <psi0|x|psi_n>^2 exp(-e_n t)."""
    if m <= 0.0:
        raise ValueError("m must be > 0 in autocorr_exact")
    Lbox = 8.0 * np.sqrt(D / m) + (4.0 * D / max(lam, 1e-12)) ** 0.25 * 3 if lam > 0 else 10.0 * np.sqrt(D / m)
    Lbox = min(Lbox, 14.0 * np.sqrt(D / m) + 6)
    x = np.linspace(-Lbox, Lbox, n_grid)
    dx = x[1] - x[0]
    Vp = m * x + lam * x**3
    Vpp = m + 3 * lam * x**2
    W = Vp**2 / (4 * D) - Vpp / 2
    diag = 2 * D / dx**2 + W
    off = -D / dx**2 * np.ones(n_grid - 1)
    e, psi = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_eig - 1))
    psi = psi / np.sqrt(dx)  # sum psi^2 dx = 1
    c = (psi * x[:, None] * psi[:, [0]]).sum(axis=0) * dx
    ts = np.asarray(ts, dtype=float)
    return (c[None, :] ** 2 * np.exp(-np.outer(ts, e))).sum(axis=1)


def autocorr_first_order(m: float, lam: float, D: float, ts: np.ndarray) -> np.ndarray:
    """First order in lam: C(t) = G0 e^{-m t} [1 - 3 g (1 + m t)],  G0 = D/m, g = lam G0/m."""
    G0, g = D / m, lam * D / m**2
    ts = np.asarray(ts, dtype=float)
    return G0 * np.exp(-m * ts) * (1 - 3 * g * (1 + m * ts))


def simulate_sde(m: float, lam: float, h: float, D: float, T: float, dt: float, n_paths: int, seed: int,
                 x0: float = 0.0, record_every: int = 1, tamed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Euler-Maruyama paths of dx = (h - m x - lam x^3) dt + sqrt(2D) dW (vectorised over paths).  Returns (times, X[n_rec, n_paths]).

    Euler bias is O(dt); keep dt small relative to 1/(m + 3 lam <x^2>).  When ``tamed=True``, uses the tamed Euler-Maruyama
    drift ``drift / (1 + dt * |drift|)`` (Hutzenthaler-Jentzen-Kloeden) to prevent cubic-drift blow-up."""
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    x = np.full(n_paths, x0, dtype=float)
    rec_t, rec_x = [0.0], [x.copy()]
    sq = np.sqrt(2 * D * dt)
    for i in range(1, n + 1):
        drift = h - m * x - lam * x**3
        if tamed:
            drift = drift / (1.0 + dt * np.abs(drift))
        x = x + drift * dt + sq * rng.standard_normal(n_paths)
        if i % record_every == 0:
            rec_t.append(i * dt)
            rec_x.append(x.copy())
    return np.array(rec_t), np.array(rec_x)
