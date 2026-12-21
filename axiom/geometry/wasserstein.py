"""Optimal transport and Wasserstein geometry, implemented from scratch in numpy/scipy.

Contents
--------
1. :func:`wasserstein_1d`  exact W_p between 1-D measures (empirical, equal or unequal weights) through quantile functions.
   For p >= 1:  W_p^p(mu, nu) = int_0^1 |F_mu^{-1}(u) - F_nu^{-1}(u)|^p du.  For atomic measures both quantile
   functions are piecewise constant, so the integral is an exact finite sum over the merged breakpoints.
   Closed forms used for validation: W2^2(N(m1,s1^2), N(m2,s2^2)) = (m1-m2)^2 + (s1-s2)^2 and, for any location-scale
   family, W_p(X, aX+b) = |a-1|-dependent expressions (see tests).
2. :func:`sinkhorn_log`, :func:`sinkhorn_divergence`  entropic OT
       OT_eps(a,b) = min_{P in U(a,b)} <P,C> + eps KL(P | a (x) b)
   solved by Sinkhorn-Knopp iterations on the dual potentials in the LOG DOMAIN (log-sum-exp), which is stable for tiny
   eps where the classical kernel iteration under/overflows (:func:`sinkhorn_naive` is kept only to show that).
   With plan P_ij = a_i b_j exp((f_i + g_j - C_ij)/eps): f_i = -eps LSE_j[(g_j - C_ij)/eps + log b_j] and symmetric for g.
   The regularised value is  OT_eps = <a,f> + <b,g>  at convergence.  The Sinkhorn divergence
   S_eps(a,b) = OT_eps(a,b) - (OT_eps(a,a) + OT_eps(b,b))/2  removes the entropic bias (S_eps(a,a) = 0).
3. :func:`sliced_wasserstein`  average over random directions of the exact 1-D W_p^p of the projections.
   For isotropic Gaussians N(m1, s1^2 I_d), N(m2, s2^2 I_d):  SW2^2 = |m1-m2|^2/d + (s1-s2)^2  (full W2^2 =
   |m1-m2|^2 + d (s1-s2)^2), so SW is a *different* (smaller, dimension-discounted) distance, not an estimator of W.
4. :func:`barycenter_1d` (exact quantile averaging) and :func:`barycenter_bregman` (fixed-support entropic barycenter by
   iterative Bregman projections, log domain, Benamou et al. 2015).  Gaussian barycenter: N(sum l_k m_k, (sum l_k s_k)^2).
5. Change detection helpers (:func:`rolling_w1`, :func:`block_permutation_null`, :func:`cusum`).  Every statistic at time t
   uses observations up to and including t only (no look-ahead).

Assumptions / limits: empirical W_p between finite windows is biased upward (about n^{-1/2} in 1-D under H0) and the
permutation null assumes exchangeability of the two windows, which fails under volatility clustering (use block
permutations and check the realised false-alarm rate).  Sinkhorn costs O(n m) per iteration and needs O(1/eps) iterations at
small eps; entropic OT is biased by O(eps) towards the independent coupling.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import logsumexp

# ----------------------------------------------------------------------------------------------- 1-D exact OT


def _prep_measure(x, w):
    x = np.asarray(x, float).ravel()
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("samples must be non-empty and finite")
    if w is None:
        w = np.full(x.size, 1.0 / x.size)
    else:
        w = np.asarray(w, float).ravel()
        if w.shape != x.shape or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative, positive total, same length as samples")
        w = w / w.sum()
    return x, w


def wasserstein_1d(x, y, p: float = 1.0, a=None, b=None) -> float:
    """Exact W_p between the atomic measures sum a_i delta_{x_i} and sum b_j delta_{y_j} on the real line."""
    if p < 1:
        raise ValueError("p must be >= 1")
    x, a = _prep_measure(x, a)
    y, b = _prep_measure(y, b)
    ox, oy = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
    xs, ys = x[ox], y[oy]
    ca, cb = np.cumsum(a[ox]), np.cumsum(b[oy])
    ca[-1] = cb[-1] = 1.0
    u = np.union1d(ca, cb)
    du = np.diff(np.concatenate(([0.0], u)))
    keep = du > 1e-15
    mid = (u - 0.5 * du)[keep]
    ix = np.minimum(np.searchsorted(ca, mid, side="left"), xs.size - 1)
    iy = np.minimum(np.searchsorted(cb, mid, side="left"), ys.size - 1)
    val = float(np.sum(du[keep] * np.abs(xs[ix] - ys[iy]) ** p))
    return val ** (1.0 / p)


class MergePlan:
    """Pre-computed merge of the quantile breakpoints of two equal-weight samples of sizes n1, n2.

    Lets us evaluate W_p for many (sorted) sample pairs of the same sizes by one fancy-indexing + matrix product.
    """

    def __init__(self, n1: int, n2: int):
        c1, c2 = np.arange(1, n1 + 1) / n1, np.arange(1, n2 + 1) / n2
        u = np.union1d(np.round(c1, 12), np.round(c2, 12))
        du = np.diff(np.concatenate(([0.0], u)))
        keep = du > 1e-12
        mid = (u - 0.5 * du)[keep]
        self.w = du[keep]
        self.i1 = np.minimum(np.searchsorted(c1, mid, side="left"), n1 - 1)
        self.i2 = np.minimum(np.searchsorted(c2, mid, side="left"), n2 - 1)
        self.n1, self.n2 = n1, n2

    def distance(self, xs: np.ndarray, ys: np.ndarray, p: float = 1.0) -> np.ndarray:
        """W_p for rows of SORTED samples xs (..., n1), ys (..., n2)."""
        d = np.abs(xs[..., self.i1] - ys[..., self.i2])
        d = d if p == 1.0 else d**p
        return (d @ self.w) ** (1.0 / p)


# ----------------------------------------------------------------------------------------------- entropic OT


def sq_cost(x, y) -> np.ndarray:
    """Squared-Euclidean cost matrix between point clouds x (n,d) and y (m,d) (1-D inputs are treated as (n,1))."""
    x, y = np.atleast_2d(np.asarray(x, float).T).T, np.atleast_2d(np.asarray(y, float).T).T
    return np.maximum((x**2).sum(1)[:, None] + (y**2).sum(1)[None, :] - 2 * x @ y.T, 0.0)


def _sinkhorn_core(la, lb, C, eps, f, g, max_iter, tol, check_every, err_hist):
    converged, it = False, 0
    mask_a = np.isfinite(la)
    a = np.where(mask_a, np.exp(np.where(mask_a, la, 0.0)), 0.0)
    for it in range(1, max_iter + 1):
        f = -eps * logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
        # Re-center dual potentials to prevent (f + c, g - c) gauge drift / overflow
        fin = np.isfinite(f)
        if fin.any():
            shift = 0.5 * (float(np.max(f[fin])) + float(np.min(f[fin])))
            f = f - shift
            g = g + shift
        g = -eps * logsumexp((f[:, None] - C) / eps + la[:, None], axis=0)
        if it % check_every == 0:
            lse_row = logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
            row = np.zeros_like(a)
            row[mask_a] = np.exp(la[mask_a] + f[mask_a] / eps + lse_row[mask_a])
            err = float(np.abs(row - a).sum())
            err_hist.append(err)
            if err < tol:
                converged = True
                break
    return f, g, it, converged


def sinkhorn_log(a, b, C, eps: float, max_iter: int = 20000, tol: float = 1e-9, check_every: int = 5, f0=None, g0=None,
                 eps_scaling: float | None = None) -> dict:
    """Log-domain Sinkhorn-Knopp for  min_P <P,C> + eps KL(P|a(x)b)  s.t. P1=a, P^T1=b.

    Returns dict with plan, potentials f,g, ``cost`` = <P,C>, ``reg_cost`` = <a,f>+<b,g> (= OT_eps at convergence),
    ``iters`` (total), ``converged`` and ``err`` (history of the L1 row-marginal error, measured every ``check_every``
    iterations right after the g-update, when the column marginals are exact).  Converged when err < tol.
    ``eps_scaling`` in (0,1) enables epsilon-annealing (start at eps >= max(C), multiply by the factor each stage, warm start):
    much faster at small eps; the final stage is solved to ``tol`` at the requested eps.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    C = np.asarray(C, float)
    if C.shape != (a.size, b.size) or eps <= 0:
        raise ValueError("bad shapes or eps <= 0")
    if abs(a.sum() - 1) > 1e-9 or abs(b.sum() - 1) > 1e-9 or np.any(a < 0) or np.any(b < 0):
        raise ValueError("a and b must be probability vectors")
    with np.errstate(divide="ignore"):
        la, lb = np.log(a), np.log(b)
    f = np.zeros(a.size) if f0 is None else np.array(f0, float)
    g = np.zeros(b.size) if g0 is None else np.array(g0, float)
    err_hist: list[float] = []
    total = 0
    if eps_scaling is not None:
        if not 0 < eps_scaling < 1:
            raise ValueError("eps_scaling must be in (0,1)")
        c_fin = C[np.isfinite(C)]
        e = max(float(c_fin.max()) if c_fin.size else eps, eps)
        while e > eps * 1.0000001:
            f, g, it, _ = _sinkhorn_core(la, lb, C, e, f, g, 200, 1e-4, check_every, [])
            total += it
            e *= eps_scaling
    f, g, it, converged = _sinkhorn_core(la, lb, C, eps, f, g, max_iter, tol, check_every, err_hist)
    total += it
    with np.errstate(invalid="ignore"):
        logP = (f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :]
    nz = (a[:, None] > 0) & (b[None, :] > 0) & np.isfinite(C)
    P = np.where(nz, np.exp(np.where(nz, logP, -np.inf)), 0.0)
    mask_a, mask_b = a > 0, b > 0
    cost = float(np.sum(P[nz] * C[nz])) if nz.any() else 0.0
    reg_cost = float(np.dot(a[mask_a], f[mask_a]) + np.dot(b[mask_b], g[mask_b]))
    return {
        "plan": P,
        "f": f,
        "g": g,
        "cost": cost,
        "reg_cost": reg_cost,
        "iters": total,
        "converged": converged,
        "err": err_hist,
    }


def _sinkhorn_sym_core(la, a, mask_a, C, eps, f, max_iter, tol):
    converged, it, err = False, 0, np.inf
    for it in range(1, max_iter + 1):
        f = 0.5 * (f - eps * logsumexp((f[None, :] - C) / eps + la[None, :], axis=1))
        if it % 5 == 0:
            lse = logsumexp((f[None, :] - C) / eps + la[None, :], axis=1)
            row = np.zeros_like(a)
            row[mask_a] = np.exp(la[mask_a] + f[mask_a] / eps + lse[mask_a])
            err = float(np.abs(row - a).sum())
            if err < tol:
                converged = True
                break
    return f, it, converged, err


def sinkhorn_symmetric(a, C, eps: float, max_iter: int = 20000, tol: float = 1e-9,
                       eps_scaling: float | None = None) -> dict:
    """Self-transport OT_eps(a,a) (symmetric C) with the averaged update f <- (f + T f)/2, which converges fast where the
    plain alternating iteration is very slow for a == b."""
    a = np.asarray(a, float)
    C = np.asarray(C, float)
    mask_a = a > 0
    with np.errstate(divide="ignore"):
        la = np.log(a)
    f = np.zeros(a.size)
    total = 0
    if eps_scaling is not None:
        if not 0 < eps_scaling < 1:
            raise ValueError("eps_scaling must be in (0,1)")
        c_fin = C[np.isfinite(C)]
        e = max(float(c_fin.max()) if c_fin.size else eps, eps)
        while e > eps * 1.0000001:
            f, it, _, _ = _sinkhorn_sym_core(la, a, mask_a, C, e, f, 200, 1e-4)
            total += it
            e *= eps_scaling
    f, it, converged, err = _sinkhorn_sym_core(la, a, mask_a, C, eps, f, max_iter, tol)
    total += it
    with np.errstate(invalid="ignore"):
        logP = (f[:, None] + f[None, :] - C) / eps + la[:, None] + la[None, :]
    nz = (a[:, None] > 0) & (a[None, :] > 0) & np.isfinite(C)
    P = np.where(nz, np.exp(np.where(nz, logP, -np.inf)), 0.0)
    cost = float(np.sum(P[nz] * C[nz])) if nz.any() else 0.0
    reg_cost = float(2.0 * np.dot(a[mask_a], f[mask_a]))
    return {"plan": P, "f": f, "reg_cost": reg_cost, "cost": cost, "iters": total,
            "converged": converged, "err": err}


def sinkhorn_naive(a, b, C, eps: float, iters: int = 2000) -> np.ndarray:
    """Textbook kernel Sinkhorn (u,v scaling of K=exp(-C/eps)). Underflows for small eps: kept only to demonstrate that."""
    K = np.exp(-np.asarray(C, float) / eps)
    v = np.ones(len(b))
    with np.errstate(all="ignore"):
        for _ in range(iters):
            u = a / (K @ v)
            v = b / (K.T @ u)
        return u[:, None] * K * v[None, :]


def sinkhorn_divergence(x, y, eps: float, a=None, b=None, max_iter: int = 20000, tol: float = 1e-9,
                        eps_scaling: float | None = 0.5) -> dict:
    """Debiased S_eps(a,b) = OT_eps(a,b) - (OT_eps(a,a) + OT_eps(b,b))/2 for squared-Euclidean cost on point clouds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = np.full(len(x), 1.0 / len(x)) if a is None else np.asarray(a, float)
    b = np.full(len(y), 1.0 / len(y)) if b is None else np.asarray(b, float)
    xy = sinkhorn_log(a, b, sq_cost(x, y), eps, max_iter, tol, eps_scaling=eps_scaling)
    xx = sinkhorn_symmetric(a, sq_cost(x, x), eps, max_iter, tol, eps_scaling=eps_scaling)
    yy = sinkhorn_symmetric(b, sq_cost(y, y), eps, max_iter, tol, eps_scaling=eps_scaling)
    div = xy["reg_cost"] - 0.5 * (xx["reg_cost"] + yy["reg_cost"])
    return {"divergence": float(div), "ot_eps": xy["reg_cost"], "plan": xy["plan"], "cost": xy["cost"],
            "converged": bool(xy["converged"] and xx["converged"] and yy["converged"]), "iters": xy["iters"]}


# ----------------------------------------------------------------------------------------------- sliced W


def random_directions(d: int, n_proj: int, rng: np.random.Generator) -> np.ndarray:
    th = rng.standard_normal((n_proj, d))
    return th / np.linalg.norm(th, axis=1, keepdims=True)


def sliced_wasserstein(X, Y, n_proj: int = 100, p: float = 2.0, rng=None, directions=None, return_all: bool = False):
    """Sliced W_p: (mean over directions theta of W_p^p(theta#X, theta#Y))^(1/p), equal-weight samples (n,d), (m,d)."""
    X, Y = np.atleast_2d(np.asarray(X, float)), np.atleast_2d(np.asarray(Y, float))
    if X.ndim != 2 or X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must be (n,d) and (m,d)")
    if directions is None:
        directions = random_directions(X.shape[1], n_proj, rng if rng is not None else np.random.default_rng(0))
    px, py = np.sort(X @ directions.T, axis=0).T, np.sort(Y @ directions.T, axis=0).T  # (L, n), (L, m)
    wp = MergePlan(X.shape[0], Y.shape[0]).distance(px, py, p) ** p
    out = float(np.mean(wp) ** (1.0 / p))
    return (out, wp) if return_all else out


# ----------------------------------------------------------------------------------------------- barycenters


def quantile_function(x, u):
    """Left-continuous empirical quantile function of equal-weight sample x at levels u in (0,1]."""
    xs = np.sort(np.asarray(x, float))
    idx = np.minimum(np.ceil(np.asarray(u) * xs.size - 1e-12).astype(int) - 1, xs.size - 1)
    return xs[np.maximum(idx, 0)]


def barycenter_1d(samples, weights=None, m: int = 2000) -> np.ndarray:
    """Exact W2 barycenter of 1-D empirical measures: average of the quantile functions, returned as m equal-mass atoms."""
    K = len(samples)
    lam = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float) / np.sum(weights)
    u = (np.arange(m) + 0.5) / m
    return sum(l * quantile_function(s, u) for l, s in zip(lam, samples))


def barycenter_bregman(A, x, eps: float, weights=None, max_iter: int = 5000, tol: float = 1e-10) -> dict:
    """Fixed-support entropic W2 barycenter of histograms A (n,K) on grid x (n,) by iterative Bregman projections (log domain).

    Uses O(n^2) memory per iteration (looping over K) with log-probability re-centering to avoid gauge drift/overflow.
    Returns dict with barycenter histogram ``b``, ``iters``, ``converged``, and convergence history ``err`` of max|log b change|.
    """
    A = np.asarray(A, float)
    n, K = A.shape
    lam = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float) / np.sum(weights)
    L = -((np.asarray(x, float)[:, None] - np.asarray(x, float)[None, :]) ** 2) / eps  # log kernel (symmetric)
    with np.errstate(divide="ignore"):
        logA = np.log(A)
    lv = np.zeros((n, K))
    ktu = np.empty((n, K))
    lb_old, hist = None, []
    converged = False
    _it = 0
    for _it in range(1, max_iter + 1):
        for k in range(K):
            lu_k = logA[:, k] - logsumexp(L + lv[None, :, k], axis=1)  # log(a_k / (K v_k))
            ktu[:, k] = logsumexp(L + lu_k[:, None], axis=0)  # log(K^T u_k)
        lb_raw = ktu @ lam
        # Re-center lb to normalized log-probability so lv stays gauge-bounded across iterations
        lb = lb_raw - logsumexp(lb_raw)
        lv = lb[:, None] - ktu
        if lb_old is not None:
            fin = np.isfinite(lb) | np.isfinite(lb_old)
            err = float(np.max(np.abs(lb[fin] - lb_old[fin]))) if fin.any() else 0.0
            hist.append(err)
            if err < tol:
                converged = True
                break
        lb_old = lb
    b = np.exp(lb)
    return {"b": b / b.sum(), "iters": _it, "converged": converged, "err": hist}


# ----------------------------------------------------------------------------------------------- change detection


def rolling_w1(x, n_recent: int, n_ref: int, gap: int = 0, p: float = 1.0) -> np.ndarray:
    """W_p between the last ``n_recent`` observations and the ``n_ref`` observations just before them (minus ``gap``).

    Value at index t uses x[t-n_recent+1..t] and x[t-n_recent-gap-n_ref+1 .. t-n_recent-gap] only: no look-ahead.
    NaN for t too early. Windows containing NaN give NaN.
    """
    x = np.asarray(x, float)
    T, need = x.size, n_recent + gap + n_ref
    out = np.full(T, np.nan)
    if T < need:
        return out
    rec = sliding_window_view(x, n_recent)  # row k ends at k+n_recent-1
    ref = sliding_window_view(x, n_ref)
    t = np.arange(need - 1, T)
    R, F = rec[t - n_recent + 1], ref[t - n_recent - gap - n_ref + 1]
    ok = ~(np.isnan(R).any(1) | np.isnan(F).any(1))
    w = np.full(t.size, np.nan)
    if ok.any():
        w[ok] = MergePlan(n_recent, n_ref).distance(np.sort(R[ok], 1), np.sort(F[ok], 1), p)
    out[t] = w
    return out


def block_permutation_null(recent, ref, B: int = 200, block: int = 1, p: float = 1.0, rng=None) -> np.ndarray:
    """Null distribution of W_p(recent, ref) from permuting the pooled (ref, recent) series in blocks of length ``block``.

    block=1 is the exchangeable (iid) permutation test; block>1 shuffles contiguous blocks (keeps short-range dependence,
    still not valid under a genuine level change of volatility between the windows, which is the alternative).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    z = np.concatenate([np.asarray(ref, float), np.asarray(recent, float)])
    n1, n2 = len(recent), len(ref)
    n = z.size
    if block <= 1:
        idx = np.argsort(rng.random((B, n)), axis=1)
    else:
        nb = int(np.ceil(n / block))
        order = np.argsort(rng.random((B, nb)), axis=1)  # block order
        base = (order[:, :, None] * block + np.arange(block)[None, None, :]).reshape(B, nb * block)
        # drop indices past the end (the short last block) while keeping the remaining order
        idx = np.array([r[r < n] for r in base])
    zz = z[idx]
    plan = MergePlan(n1, n2)
    return plan.distance(np.sort(zz[:, :n1], 1), np.sort(zz[:, n1:], 1), p)


def sliced_permutation_null(recent, ref, directions, B: int = 200, block: int = 1, p: float = 1.0, rng=None) -> np.ndarray:
    """Null of the sliced W_p (mean over ``directions`` of W_p) under JOINT permutation of the pooled (ref, recent) rows.

    Rows (multivariate observations) are permuted together, so the dependence between projections is preserved
    (permuting each projection separately would understate the null spread). ``block`` > 1 permutes contiguous blocks.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    Z = np.vstack([np.atleast_2d(ref), np.atleast_2d(recent)])
    n1, n2, n = len(recent), len(ref), len(Z)
    if block <= 1:
        idx = np.argsort(rng.random((B, n)), axis=1)
    else:
        nb = int(np.ceil(n / block))
        order = np.argsort(rng.random((B, nb)), axis=1)
        base = (order[:, :, None] * block + np.arange(block)[None, None, :]).reshape(B, nb * block)
        idx = np.array([r[r < n] for r in base])
    P = (Z @ np.asarray(directions).T)[idx]  # (B, n, L)
    P = np.moveaxis(P, 1, 2)  # (B, L, n)
    plan = MergePlan(n1, n2)
    d = plan.distance(np.sort(P[..., :n1], -1), np.sort(P[..., n1:], -1), p)  # (B, L)
    return d.mean(1)


def cusum(z, k: float = 0.5, h: float = np.inf):
    """One-sided CUSUM S_t = max(0, S_{t-1} + z_t - k); returns (S, first index with S > h or -1)."""
    z = np.asarray(z, float)
    S = np.zeros(z.size)
    s = 0.0
    first = -1
    for i, v in enumerate(z):
        s = max(0.0, s + (0.0 if np.isnan(v) else v) - k)
        S[i] = s
        if first < 0 and s > h:
            first = i
    return S, first


def pit_mixture_w1(q_levels, q_values, y, n_atoms: int = 99) -> float:
    """W1 between the equal-weight mixture of K predictive laws (each given by quantiles ``q_values[k]`` at ``q_levels``)
    and the empirical law of the K realised outcomes ``y``.

    Each predictive quantile function is interpolated linearly between the given levels and extended outside
    [q_levels[0], q_levels[-1]] with the local slope (a crude, stated tail assumption); then sampled at ``n_atoms``
    mid-point levels. Unequal sizes (K*n_atoms vs K) are handled exactly by :func:`wasserstein_1d`.
    """
    q_values, y = np.asarray(q_values, float), np.asarray(y, float)
    lv = np.asarray(q_levels, float)
    u = (np.arange(n_atoms) + 0.5) / n_atoms
    atoms = []
    for q in q_values:
        s_lo, s_hi = (q[1] - q[0]) / (lv[1] - lv[0]), (q[-1] - q[-2]) / (lv[-1] - lv[-2])
        v = np.interp(u, lv, q)
        v = np.where(u < lv[0], q[0] + s_lo * (u - lv[0]), v)
        v = np.where(u > lv[-1], q[-1] + s_hi * (u - lv[-1]), v)
        atoms.append(v)
    return wasserstein_1d(np.concatenate(atoms), y)
