"""Tensor-train (TT / matrix-product-state) toolbox in plain numpy.  CLASSICAL simulation; no quantum hardware or advantage is implied.

Representation: a TT of a d-way array A[i1..id] is a list of cores G_k of shape (r_{k-1}, n_k, r_k), r_0 = r_d = 1,
    A[i1..id] = G_1[:, i1, :] G_2[:, i2, :] ... G_d[:, id, :].
Storage is sum_k r_{k-1} n_k r_k instead of prod_k n_k: it is a win ONLY when the bond dimensions r_k stay small, i.e. when the array has
low "entanglement" across every bipartition (i1..ik | ik+1..id).  Nothing here changes the fact that a generic array has full rank.

Provided
  * tt_svd         TT-SVD (Oseledets 2011).  Truncating every unfolding at singular-value tail delta = eps ||A||/sqrt(d-1) gives
                   ||A - T||_F <= eps ||A||_F (quasi-optimality theorem); the discarded-weight bound is returned and checked in the tests.
  * tt_round / tt_add / tt_dot / tt_norm / tt_eval / tt_full : TT arithmetic with recompression.
  * qtt_from_vector : quantised TT (a vector of length 2^L viewed as an L-way 2x2x..x2 tensor).
  * maxvol / tt_cross : TT-cross (skeleton / adaptive cross approximation with maximum-volume pivots): builds a TT from O(d n r^2)
                   function evaluations without ever forming the d-way array.  It is a HEURISTIC (no a-priori guarantee): it can miss
                   structure that its pivots never sample; the error estimate is on random test points and is itself only a statistic.
  * tt_integrate  : contraction of a TT with 1-D quadrature weights.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.linalg as sla

Cores = list[np.ndarray]


# ------------------------------------------------------------------------------------------------ basic accessors
def tt_ranks(cores: Cores) -> list[int]:
    """Internal bond dimensions r_1..r_{d-1}."""
    return [int(c.shape[2]) for c in cores[:-1]]


def tt_shape(cores: Cores) -> tuple[int, ...]:
    return tuple(int(c.shape[1]) for c in cores)


def tt_nparams(cores: Cores) -> int:
    return int(sum(c.size for c in cores))


def tt_full(cores: Cores) -> np.ndarray:
    """Contract to the dense array (only for small d, n)."""
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=(out.ndim - 1, 0))
    return out.reshape(tt_shape(cores))


def tt_eval(cores: Cores, idx: np.ndarray) -> np.ndarray:
    """Entries at integer multi-indices ``idx`` of shape (m, d) -> (m,)."""
    idx = np.asarray(idx)
    v = cores[0][0][idx[:, 0]]  # (m, r1)
    for k in range(1, len(cores)):
        g = cores[k][:, idx[:, k], :]  # (r, m, r')
        v = np.einsum("mr,rms->ms", v, g)
    return v[:, 0]


def tt_scale(cores: Cores, a: float) -> Cores:
    out = [c.copy() for c in cores]
    out[0] = out[0] * a
    return out


def tt_add(a: Cores, b: Cores) -> Cores:
    """Exact sum (ranks add); follow with tt_round."""
    d = len(a)
    if d == 1:
        return [a[0] + b[0]]
    out = []
    for k in range(d):
        ca, cb = a[k], b[k]
        if k == 0:
            out.append(np.concatenate([ca, cb], axis=2))
        elif k == d - 1:
            out.append(np.concatenate([ca, cb], axis=0))
        else:
            z = np.zeros((ca.shape[0] + cb.shape[0], ca.shape[1], ca.shape[2] + cb.shape[2]))
            z[: ca.shape[0], :, : ca.shape[2]] = ca
            z[ca.shape[0] :, :, ca.shape[2] :] = cb
            out.append(z)
    return out


def tt_dot(a: Cores, b: Cores) -> float:
    """Frobenius inner product <a, b> without forming the arrays."""
    m = np.ones((1, 1))
    for ca, cb in zip(a, b):
        m = np.einsum("ab,anc,bnd->cd", m, ca, cb, optimize=True)
    return float(m[0, 0])


def tt_norm(cores: Cores) -> float:
    return float(np.sqrt(max(tt_dot(cores, cores), 0.0)))


def tt_round(cores: Cores, eps: float = 1e-10, max_rank: int | None = None) -> Cores:
    """Recompress: right-to-left QR orthogonalisation then left-to-right truncated SVD; relative Frobenius error <= eps."""
    d = len(cores)
    g = [c.copy() for c in cores]
    for k in range(d - 1, 0, -1):
        r0, n, r1 = g[k].shape
        q, r = np.linalg.qr(g[k].reshape(r0, n * r1).T)
        g[k] = q.T.reshape(-1, n, r1)
        g[k - 1] = np.tensordot(g[k - 1], r.T, axes=(2, 0))
    nrm = np.linalg.norm(g[0])
    delta = eps * nrm / np.sqrt(max(d - 1, 1))
    for k in range(d - 1):
        r0, n, r1 = g[k].shape
        u, s, vt = np.linalg.svd(g[k].reshape(r0 * n, r1), full_matrices=False)
        r = _rank_for(s, delta, max_rank)
        g[k] = u[:, :r].reshape(r0, n, r)
        g[k + 1] = np.tensordot(s[:r, None] * vt[:r], g[k + 1], axes=(1, 0))
    return g


def _rank_for(s: np.ndarray, delta: float, max_rank: int | None) -> int:
    """Smallest r with sqrt(sum_{j>=r} s_j^2) <= delta (and r <= max_rank), at least 1."""
    if s.size == 0 or s[0] == 0.0:
        return 1
    scale = float(s[0])
    tail = scale * np.sqrt(np.cumsum(((s / scale) ** 2)[::-1])[::-1])  # tail[j] = ||s[j:]||
    ok = np.nonzero(tail <= delta)[0]
    r = int(ok[0]) if ok.size else len(s)
    r = max(r, 1)
    if max_rank is not None:
        r = min(r, int(max_rank))
    return r


# ------------------------------------------------------------------------------------------------ TT-SVD
def tt_svd(a: np.ndarray, eps: float = 0.0, max_rank: int | None = None) -> tuple[Cores, dict]:
    """TT-SVD of a dense array.

    Returns (cores, info) with info['spectra'] (list over the d-1 bonds of the singular values of the unfolding that was actually
    decomposed; for bond 1 this is the exact spectrum of the unfolding (i1 | rest), later ones are of the already-truncated remainder),
    info['discarded'] (sum of squared discarded singular values over all bonds) and info['err_bound'] = sqrt(discarded)/||a||.
    Theorem (Oseledets 2011): ||a - T||_F^2 <= discarded.
    """
    a = np.asarray(a, dtype=float)
    d = a.ndim
    nrm = float(np.linalg.norm(a))
    delta = eps * nrm / np.sqrt(max(d - 1, 1)) if eps > 0 else 0.0
    cores: Cores = []
    spectra, disc = [], 0.0
    c = a
    r0 = 1
    for k in range(d - 1):
        n = a.shape[k]
        c = c.reshape(r0 * n, -1)
        u, s, vt = np.linalg.svd(c, full_matrices=False)
        spectra.append(s.copy())
        r = _rank_for(s, delta, max_rank)
        disc += float(np.sum(s[r:] ** 2))
        cores.append(u[:, :r].reshape(r0, n, r))
        c = s[:r, None] * vt[:r]
        r0 = r
    cores.append(c.reshape(r0, a.shape[-1], 1))
    return cores, {"spectra": spectra, "discarded": disc, "err_bound": float(np.sqrt(disc) / nrm) if nrm > 0 else 0.0}


def qtt_from_vector(v: np.ndarray, eps: float = 1e-10, max_rank: int | None = None) -> tuple[Cores, dict]:
    """Quantised TT of a vector of length 2^L (index bits, most significant first)."""
    if len(v) == 0:
        raise ValueError("vector must be non-empty")
    n = int(np.log2(len(v)))
    if 2**n != len(v):
        raise ValueError("length must be a power of two")
    return tt_svd(np.asarray(v, float).reshape((2,) * n), eps=eps, max_rank=max_rank)


# ------------------------------------------------------------------------------------------------ maxvol and TT-cross
def maxvol(a: np.ndarray, tol: float = 1.05, max_iter: int = 200) -> np.ndarray:
    """Row indices (length r) of an (approximately) maximum-volume r x r submatrix of the tall matrix a (m x r).

    Pivoted-QR initialisation, then single-row swaps until every entry of a a[idx]^{-1} is <= tol in magnitude.
    """
    m, r = a.shape
    if m <= r:
        return np.arange(m)
    _, _, piv = sla.qr(a.T, pivoting=True, mode="economic")
    idx = np.array(piv[:r])
    try:
        b = np.linalg.solve(a[idx].T, a.T).T  # a @ inv(a[idx])
    except np.linalg.LinAlgError:
        b = np.linalg.lstsq(a[idx].T, a.T, rcond=None)[0].T
    for _ in range(max_iter):
        i, j = np.unravel_index(np.argmax(np.abs(b)), b.shape)
        if abs(b[i, j]) <= tol:
            break
        col, row = b[:, j].copy(), b[i, :].copy()
        if row[j] == 0.0:
            break
        b -= np.outer(col, row) / row[j]
        b[:, j] = col / row[j]
        idx[j] = i
    return idx


def tt_cross(
    f: Callable[[np.ndarray], np.ndarray],
    shape: tuple[int, ...],
    tol: float = 1e-6,
    max_rank: int = 40,
    rank_schedule: tuple[int, ...] | None = None,
    sweeps_per_stage: int = 2,
    n_test: int = 400,
    probs: list[np.ndarray] | None = None,
    seed: int = 0,
    round_eps: float | None = None,
    callback: Callable[[Cores], dict] | None = None,
    patience: int = 2,
) -> tuple[Cores, dict]:
    """TT-cross approximation of the d-way array F[i] = f(i) from black-box evaluations f(idx: (m,d) int) -> (m,).

    Algorithm (left-to-right / right-to-left sweeps with nested index sets, maximum-volume row selection, interpolation cores).  For a stage
    with target rank r the right index sets are enriched with random tuples up to r, then ``sweeps_per_stage`` LR+RL sweeps are run.
    Stops when the relative RMS error on ``n_test`` random test entries (drawn from the marginals ``probs`` if given, else uniform) is
    below ``tol`` for ``patience`` consecutive stages (a single lucky stage can pass while a whole slice is still missing: measured, see the
    benchmark) or ``max_rank`` is reached; ``callback(cores)`` (optional) may add fields to each stage's history entry.  info holds the per-stage history (cumulative evaluations, ranks, test error).
    HEURISTIC: the test error is a statistic, not a bound.
    """
    d = len(shape)
    rng = np.random.default_rng(seed)
    cap = max(min(int(np.prod(shape[: k + 1])), int(np.prod(shape[k + 1 :]))) for k in range(d - 1)) if d > 1 else 1
    max_rank = min(max_rank, cap)  # a bond can never need more than min(prod left dims, prod right dims)
    sched = rank_schedule or tuple(sorted({min(max_rank, r) for r in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128) if r <= max_rank} | {max_rank}))
    nev = [0]

    def sample(k, left, right):
        a, b, n = left.shape[0], right.shape[0], shape[k]
        idx = np.empty((a, n, b, d), dtype=np.int64)
        if k > 0:
            idx[..., :k] = left[:, None, None, :]
        idx[..., k] = np.arange(n)[None, :, None]
        if k < d - 1:
            idx[..., k + 1 :] = right[None, None, :, :]
        nev[0] += a * n * b
        return np.asarray(f(idx.reshape(-1, d)), dtype=float).reshape(a, n, b)

    def rand_tuples(k, m):  # tuples over dims k+1..d-1
        return np.stack([rng.integers(0, shape[j], size=m) for j in range(k + 1, d)], axis=1) if k < d - 1 else np.zeros((m, 0), np.int64)

    # test points
    if probs is None:
        test = np.stack([rng.integers(0, n, size=n_test) for n in shape], axis=1)
    else:
        test = np.stack([rng.choice(n, size=n_test, p=p / p.sum()) for n, p in zip(shape, probs)], axis=1)
    ftest = np.asarray(f(test), dtype=float)
    nev[0] += n_test
    fscale = float(np.sqrt(np.mean(ftest**2))) or 1.0

    R = [rand_tuples(k, 1) for k in range(d - 1)]
    history = []
    cores: Cores = []
    err = np.inf
    good = 0
    for r in sched:
        for k in range(d - 1):  # enrich right sets with random tuples up to size r (duplicates allowed; QR/maxvol cope)
            if R[k].shape[0] < r:
                R[k] = np.concatenate([R[k], rand_tuples(k, r - R[k].shape[0])], axis=0)
        for _ in range(sweeps_per_stage):
            # left-to-right: build interpolation cores and left index sets
            left = np.zeros((1, 0), dtype=np.int64)
            lefts = []
            cores = []
            for k in range(d - 1):
                F = sample(k, left, R[k])
                a, n, b = F.shape
                q, _ = np.linalg.qr(F.reshape(a * n, b))
                ix = maxvol(q)
                q_sub = q[ix]
                try:
                    cond = np.linalg.cond(q_sub)
                    if not np.isfinite(cond) or cond > 1e12:
                        q_inv = np.linalg.pinv(q_sub)
                    else:
                        q_inv = np.linalg.inv(q_sub)
                except np.linalg.LinAlgError:
                    q_inv = np.linalg.pinv(q_sub)
                core = q @ q_inv
                cores.append(core.reshape(a, n, -1))
                left = np.concatenate([left[ix // n], (ix % n)[:, None]], axis=1)
                lefts.append(left)
            F = sample(d - 1, left, np.zeros((1, 0), dtype=np.int64))
            cores.append(F)
            # right-to-left: refresh right index sets using the left sets just found
            right = np.zeros((1, 0), dtype=np.int64)
            for k in range(d - 1, 0, -1):
                Lk = lefts[k - 1]
                F = sample(k, Lk, right)
                a, n, b = F.shape
                q, _ = np.linalg.qr(F.reshape(a, n * b).T)
                ix = maxvol(q)
                right = np.concatenate([(ix // b)[:, None], right[ix % b]], axis=1)
                R[k - 1] = right
        approx = tt_eval(cores, test)
        err = float(np.sqrt(np.mean((approx - ftest) ** 2)) / fscale)
        history.append({"rank_target": int(r), "evals": int(nev[0]), "max_rank": int(max(tt_ranks(cores))) if d > 1 else 1, "test_err": err,
                        **(callback(cores) if callback else {})})
        good = good + 1 if err < tol else 0
        if good >= patience:
            break
    cores = tt_round(cores, round_eps if round_eps is not None else tol * 0.1)
    return cores, {"history": history, "evals": int(nev[0]), "test_err": err, "ranks": tt_ranks(cores)}


def tt_integrate(cores: Cores, weights: list[np.ndarray]) -> float:
    """sum_i F[i] prod_k w_k[i_k] for a TT F (e.g. product quadrature)."""
    v = np.ones((1,))
    for c, w in zip(cores, weights):
        v = np.einsum("r,rns,n->s", v, c, w)
    return float(v[0])
