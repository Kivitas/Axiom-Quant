"""Path signatures of piecewise-linear paths in R^d, truncated at depth N (from scratch, numpy only).

Math
----
For a path x:[0,1]->R^d of bounded variation the signature is the sequence of iterated integrals
``S(x)^{i1..ik} = int_{0<t1<...<tk<1} dx^{i1}_{t1} ... dx^{ik}_{tk}`` collected in the tensor algebra
``T((R^d)) = R + R^d + (R^d)^{(x)2} + ...``. We store levels 1..N (level 0 is 1) as arrays of shape ``(..., d**k)``
(row-major word index, first letter most significant).

* A linear segment with increment ``a`` has signature ``exp(a) = sum_k a^{(x)k}/k!``.
* Chen's identity: ``S(x * y) = S(x) (x) S(y)`` (truncated tensor product). The signature of a piecewise-linear
  path is the ordered product of segment exponentials; we evaluate it by a pairwise (tree) reduction that is
  vectorised over both paths and segments.
* The log-signature is the truncated tensor logarithm ``log S = sum_{n>=1} (-1)^{n+1} (S-1)^n / n``; it is a Lie
  element, so it can be expressed in ``Witt(d,k)`` coordinates per level (Lyndon-bracket basis, :func:`lyndon_basis`).
* The signature kernel is ``K(x,y) = <S(x), S(y)>`` (truncated inner product, level 0 included). The untruncated kernel
  solves the Goursat PDE ``d^2 K / ds dt = <x'_s, y'_t> K``; :func:`sig_kernel_pde` uses the second-order finite
  difference scheme of Salvi et al. (2021) for piecewise-linear paths.

Assumptions / limits: paths are *piecewise linear interpolations of the observations*; the signature is therefore the
signature of that interpolation, which depends on the interpolation convention (hence the lead-lag and time
augmentations). Feature dimension grows as ``d + d^2 + ... + d^N`` so depth/dimension must stay small.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import factorial

import numpy as np

# --------------------------------------------------------------------------- dimensions


def sig_dim(d: int, depth: int) -> int:
    """Number of signature coordinates in levels 1..depth: sum_{k=1..N} d^k."""
    if d < 1 or depth < 1:
        raise ValueError("need d>=1 and depth>=1")
    return sum(d**k for k in range(1, depth + 1))


def _mobius(n: int) -> int:
    res, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            res = -res
        p += 1
    return -res if m > 1 else res


def witt_dim(d: int, k: int) -> int:
    """Number of Lyndon words of length k over d letters (dimension of level k of the free Lie algebra)."""
    return sum(_mobius(k // e) * d**e for e in range(1, k + 1) if k % e == 0) // k


def logsig_dim(d: int, depth: int) -> int:
    return sum(witt_dim(d, k) for k in range(1, depth + 1))


# --------------------------------------------------------------------------- tensor algebra (levels 1..N)


def _outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[..., :, None] * b[..., None, :]).reshape(*np.broadcast_shapes(a.shape[:-1], b.shape[:-1]), -1)


def tensor_exp(x: np.ndarray, depth: int) -> list[np.ndarray]:
    """exp(x) = sum_k x^{(x)k}/k! for x of shape (..., d); returns levels 1..depth."""
    levels = [np.asarray(x, dtype=float)]
    for k in range(2, depth + 1):
        levels.append(_outer(levels[-1], levels[0]) / k)
    return levels


def tensor_mul(A: list[np.ndarray], B: list[np.ndarray]) -> list[np.ndarray]:
    """Truncated tensor product (1+A)(x)(1+B) - 1 for elements with zero level 0; leading dims broadcast."""
    N = len(A)
    out = []
    for k in range(1, N + 1):
        t = A[k - 1] + B[k - 1]
        for i in range(1, k):
            t = t + _outer(A[i - 1], B[k - i - 1])
        out.append(t)
    return out


def tensor_log(S: list[np.ndarray]) -> list[np.ndarray]:
    """Truncated tensor logarithm of 1+S: sum_{n=1..N} (-1)^{n+1} S^n / n (S has zero level 0)."""
    N = len(S)
    out = [s.copy() for s in S]
    P = S
    for n in range(2, N + 1):
        # P <- P (x) S without the identity terms
        newP = []
        for k in range(1, N + 1):
            t = np.zeros_like(S[k - 1])
            for i in range(1, k):
                t = t + _outer(P[i - 1], S[k - i - 1])
            newP.append(t)
        P = newP
        sign = 1.0 if n % 2 == 1 else -1.0
        out = [o + sign * p / n for o, p in zip(out, P)]
    return out


def tensor_exp_full(L: list[np.ndarray]) -> list[np.ndarray]:
    """exp of a general element L (zero level 0): sum_n L^n/n!, truncated (inverse of :func:`tensor_log`)."""
    N = len(L)
    out = [x.copy() for x in L]
    P = L
    for n in range(2, N + 1):
        newP = []
        for k in range(1, N + 1):
            t = np.zeros_like(L[k - 1])
            for i in range(1, k):
                t = t + _outer(P[i - 1], L[k - i - 1])
            newP.append(t)
        P = newP
        out = [o + p / factorial(n) for o, p in zip(out, P)]
    return out


# --------------------------------------------------------------------------- path transforms


def time_augment(paths: np.ndarray, t0: float = 0.0, t1: float = 1.0) -> np.ndarray:
    """Append a monotone time channel (uniform on [t0,t1]); makes the signature sensitive to speed/parametrisation."""
    p = np.asarray(paths, dtype=float)
    t = np.broadcast_to(np.linspace(t0, t1, p.shape[-2])[:, None], (*p.shape[:-1], 1))
    return np.concatenate([p, t], axis=-1)


def lead_lag(paths: np.ndarray) -> np.ndarray:
    """Lead-lag transform: (x_0,x_0),(x_1,x_0),(x_1,x_1),(x_2,x_1),...

    Accepts 2-D ``(L, d)`` (returns ``(2L-1, 2d)``) or 3-D ``(B, L, d)`` (returns ``(B, 2L-1, 2d)``).

    The antisymmetric level-2 part of the result contains the realised quadratic variation (sum of dx^2), so the
    signature of the lead-lag path sees volatility, which the signature of the raw path does not (it is Chen-trivial).
    """
    p = np.asarray(paths, dtype=float)
    if p.ndim == 2:
        L, d = p.shape
        if L < 1:
            raise ValueError("path length L must be >= 1")
        out = np.empty((2 * L - 1, 2 * d))
        out[0::2, :d] = p
        out[0::2, d:] = p
        out[1::2, :d] = p[1:]
        out[1::2, d:] = p[:-1]
        return out
    if p.ndim != 3:
        raise ValueError(f"lead_lag expects 2-D (L, d) or 3-D (B, L, d) input, got shape {p.shape}")
    B, L, d = p.shape
    if L < 1:
        raise ValueError("path length L must be >= 1")
    out = np.empty((B, 2 * L - 1, 2 * d))
    out[:, 0::2, :d] = p
    out[:, 0::2, d:] = p
    out[:, 1::2, :d] = p[:, 1:]
    out[:, 1::2, d:] = p[:, :-1]
    return out


def add_basepoint(paths: np.ndarray) -> np.ndarray:
    """Prepend the origin so that the signature also sees the starting level (otherwise it is translation invariant)."""
    p = np.asarray(paths, dtype=float)
    return np.concatenate([np.zeros_like(p[:, :1]), p], axis=1)


def cumulative_path(returns: np.ndarray) -> np.ndarray:
    """(B,L,d) increments -> path with a leading zero, (B,L+1,d)."""
    r = np.asarray(returns, dtype=float)
    return np.concatenate([np.zeros_like(r[:, :1]), np.cumsum(r, axis=1)], axis=1)


# --------------------------------------------------------------------------- signature


def _reduce_chen(levels: list[np.ndarray]) -> list[np.ndarray]:
    """Pairwise Chen reduction along axis 1 (segments) of arrays shaped (B, M, d^k)."""
    while levels[0].shape[1] > 1:
        M = levels[0].shape[1]
        h = M // 2
        left = [lv[:, 0 : 2 * h : 2] for lv in levels]
        right = [lv[:, 1 : 2 * h : 2] for lv in levels]
        merged = tensor_mul(left, right)
        if M % 2:
            merged = [np.concatenate([m, lv[:, -1:]], axis=1) for m, lv in zip(merged, levels)]
        levels = merged
    return [lv[:, 0] for lv in levels]


def signature_levels(paths: np.ndarray, depth: int, chunk_elems: int = 2 * 10**7) -> list[np.ndarray]:
    """Signature levels 1..depth of piecewise-linear paths (B, L, d); returns list of (B, d^k) arrays."""
    p = np.asarray(paths, dtype=float)
    if p.ndim == 2:
        p = p[None]
    if p.ndim != 3 or p.shape[1] < 2:
        raise ValueError("paths must have shape (B, L>=2, d)")
    if not np.all(np.isfinite(p)):
        raise ValueError("paths contain non-finite values")
    if depth < 1:
        raise ValueError("depth must be >= 1")
    B, L, d = p.shape
    per_path = (L - 1) * sig_dim(d, depth)
    cs = max(1, int(chunk_elems // per_path))
    outs: list[list[np.ndarray]] = []
    for s in range(0, B, cs):
        inc = np.diff(p[s : s + cs], axis=1)
        outs.append(_reduce_chen(tensor_exp(inc, depth)))
    return [np.concatenate([o[k] for o in outs], axis=0) for k in range(depth)]


def signature(paths: np.ndarray, depth: int, flatten: bool = True):
    """Signature of piecewise-linear paths. ``flatten=True`` returns (B, sig_dim) (levels 1..depth concatenated)."""
    lv = signature_levels(paths, depth)
    return np.concatenate(lv, axis=1) if flatten else lv


def logsignature_levels(paths: np.ndarray, depth: int) -> list[np.ndarray]:
    """Tensor-logarithm of the signature, levels 1..depth, in the expanded tensor basis."""
    return tensor_log(signature_levels(paths, depth))


def split_levels(flat: np.ndarray, d: int, depth: int) -> list[np.ndarray]:
    out, s = [], 0
    for k in range(1, depth + 1):
        out.append(flat[..., s : s + d**k])
        s += d**k
    return out


def level_norms(levels: list[np.ndarray]) -> np.ndarray:
    """Euclidean norm of each level, (B, N)."""
    return np.stack([np.linalg.norm(lv, axis=-1) for lv in levels], axis=-1)


def path_length(paths: np.ndarray) -> np.ndarray:
    """Euclidean length of the piecewise-linear paths, (B,)."""
    return np.linalg.norm(np.diff(np.asarray(paths, float), axis=1), axis=-1).sum(axis=1)


# --------------------------------------------------------------------------- Lyndon basis for the log-signature


def lyndon_words(d: int, N: int) -> list[tuple[int, ...]]:
    """All Lyndon words of length <= N over {0..d-1} (Duval), sorted by (length, lexicographic)."""
    out = []
    w = [-1]
    while w:
        w[-1] += 1
        out.append(tuple(w))
        m = len(w)
        while len(w) < N:
            w.append(w[len(w) - m])
        while w and w[-1] == d - 1:
            w.pop()
    return sorted(out, key=lambda t: (len(t), t))


@lru_cache(maxsize=None)
def lyndon_basis(d: int, N: int) -> list[np.ndarray]:
    """Per level k, a matrix (d^k, Witt(d,k)) whose columns are the standard bracketings of Lyndon words expanded
    in the tensor algebra (a basis of level k of the free Lie algebra)."""
    words = lyndon_words(d, N)
    lyn = set(words)
    cache: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}

    def expand(w):
        if w in cache:
            return cache[w]
        if len(w) == 1:
            cache[w] = {w: 1.0}
            return cache[w]
        # standard factorisation: w = u v with v the LONGEST proper Lyndon suffix
        for i in range(1, len(w)):
            if w[i:] in lyn:
                u, v = w[:i], w[i:]
                break
        res: dict[tuple[int, ...], float] = {}
        for a, ca in expand(u).items():
            for b, cb in expand(v).items():
                res[a + b] = res.get(a + b, 0.0) + ca * cb
                res[b + a] = res.get(b + a, 0.0) - ca * cb
        cache[w] = res
        return res

    mats = []
    for k in range(1, N + 1):
        ws = [w for w in words if len(w) == k]
        M = np.zeros((d**k, len(ws)))
        for j, w in enumerate(ws):
            for ww, c in expand(w).items():
                idx = 0
                for a in ww:
                    idx = idx * d + a
                M[idx, j] += c
        mats.append(M)
    return mats


def logsignature(paths: np.ndarray, depth: int, basis: str = "lyndon") -> np.ndarray:
    """Flattened log-signature (B, F). ``basis='lyndon'``: Witt(d,k) coordinates per level (dimension
    :func:`logsig_dim`), ``basis='expanded'``: full tensor coordinates (dimension :func:`sig_dim`)."""
    p = np.asarray(paths, float)
    if p.ndim == 2:
        p = p[None]
    lv = logsignature_levels(p, depth)
    if basis == "expanded":
        return np.concatenate(lv, axis=1)
    if basis != "lyndon":
        raise ValueError("basis must be 'lyndon' or 'expanded'")
    d = p.shape[-1]
    mats = lyndon_basis(d, depth)
    cols = []
    for lvk, M in zip(lv, mats):
        coef, *_ = np.linalg.lstsq(M, lvk.T, rcond=None)
        cols.append(coef.T)
    return np.concatenate(cols, axis=1)


# --------------------------------------------------------------------------- kernels, expected signature


def sig_kernel_truncated(x: np.ndarray, y: np.ndarray, depth: int) -> np.ndarray:
    """K_N(x,y) = 1 + sum_{k=1..N} <S_k(x), S_k(y)> for batches x (A,L,d), y (B,M,d); returns (A,B)."""
    sx, sy = signature(x, depth), signature(y, depth)
    return 1.0 + sx @ sy.T


def sig_kernel_pde(x: np.ndarray, y: np.ndarray, order_refine: int = 1) -> float:
    """Goursat-PDE signature kernel K(x,y) of two single piecewise-linear paths x (L,d), y (M,d).

    Solves ``d^2K/dsdt = <x'_s,y'_t> K``, K(0,.)=K(.,0)=1, with the second-order scheme
    ``K[i+1,j+1] = (K[i+1,j]+K[i,j+1])(1+M/2+M^2/12) - K[i,j](1-M^2/12)``, ``M=<dx_i,dy_j>/r^2`` on a grid refined by
    ``r=order_refine`` sub-cells per linear piece (exact PDE for linear pieces is recovered as r->inf).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = np.diff(x, axis=0), np.diff(y, axis=0)
    G = dx @ dy.T
    r = int(order_refine)
    if r < 1:
        raise ValueError("order_refine must be >= 1")
    if r > 1:
        G = np.kron(G, np.ones((r, r))) / (r * r)
    n, m = G.shape
    K = np.ones((n + 1, m + 1))
    for i in range(n):
        for j in range(m):
            g = G[i, j]
            K[i + 1, j + 1] = (K[i + 1, j] + K[i, j + 1]) * (1 + 0.5 * g + g * g / 12.0) - K[i, j] * (1 - g * g / 12.0)
    return float(K[-1, -1])


def expected_signature(paths: np.ndarray, depth: int) -> np.ndarray:
    """Empirical expected signature E[S(X)] (levels 1..depth), shape (sig_dim,)."""
    return signature(paths, depth).mean(axis=0)


# --------------------------------------------------------------------------- shuffle product (for validation)


def shuffle(u: tuple[int, ...], v: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Multiset of words in the shuffle product u sh v (with multiplicity)."""
    if not u:
        return [v]
    if not v:
        return [u]
    return [(u[0],) + w for w in shuffle(u[1:], v)] + [(v[0],) + w for w in shuffle(u, v[1:])]


def word_index(w: tuple[int, ...], d: int) -> tuple[int, int]:
    """(level, index within level) of a word."""
    idx = 0
    for a in w:
        idx = idx * d + a
    return len(w), idx


def coefficient(levels: list[np.ndarray], w: tuple[int, ...], d: int) -> np.ndarray:
    k, i = word_index(w, d)
    return levels[k - 1][..., i]


def all_words(d: int, k: int) -> list[tuple[int, ...]]:
    return list(product(range(d), repeat=k))
