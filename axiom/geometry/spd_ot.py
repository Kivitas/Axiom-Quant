"""Riemannian geometry on the SPD manifold S_{++}^n and extended optimal transport.

Contents
--------
1. SPD manifold metrics (``metric`` in ``{"airm", "log_euclid", "bw"}``):
   * ``spd_distance``, ``spd_exp``, ``spd_log``, ``spd_geodesic``, ``spd_parallel_transport``
   * ``spd_frechet_mean`` (Karcher for AIRM, closed-form for Log-Euclidean, Alvarez-Esteban for BW)
   * ``spd_curvature`` and ``spd_sectional_curvature``
2. Extended Optimal Transport:
   * ``sinkhorn_unbalanced`` (Chizat et al. 2018 log-domain KL-relaxed OT)
   * ``emd_exact`` (HiGHS LP returning ``(cost, plan, f, g)`` with strong duality & complementary slackness)
   * ``gromov_wasserstein`` (entropic GW with O(n^2 m + n m^2) factored gradient)

Pure NumPy/SciPy implementation.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize, sparse
from scipy.special import logsumexp

from axiom.geometry.wasserstein import sinkhorn_log

METRICS = ("airm", "log_euclid", "bw")


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS} (got {metric!r})")


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def _spd_eigh(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Ps = _sym(np.asarray(P, dtype=float))
    if Ps.ndim != 2 or Ps.shape[0] != Ps.shape[1]:
        raise ValueError(f"expected square matrix, got shape {Ps.shape}")
    w, V = np.linalg.eigh(Ps)
    if np.any(w <= 0.0):
        raise ValueError(f"matrix must be strictly positive definite (min eig={w.min():.3e})")
    return w, V


def _spd_func(P: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    w, V = _spd_eigh(P)
    return _sym((V * fn(w)) @ V.T)


def _spd_sqrt(P: np.ndarray) -> np.ndarray:
    return _spd_func(P, np.sqrt)


def _spd_inv_sqrt(P: np.ndarray) -> np.ndarray:
    return _spd_func(P, lambda w: 1.0 / np.sqrt(w))


def _sym_exp(S: np.ndarray) -> np.ndarray:
    Ss = _sym(np.asarray(S, dtype=float))
    w, V = np.linalg.eigh(Ss)
    return _sym((V * np.exp(w)) @ V.T)


def _sym_log(P: np.ndarray) -> np.ndarray:
    return _spd_func(P, np.log)


def _dlog(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Exact Frechet derivative D log_P(V) using Loewner matrix in the eigenbasis of P."""
    w, Q = _spd_eigh(P)
    Vt = Q.T @ _sym(V) @ Q
    diff_w = w[:, None] - w[None, :]
    log_w = np.log(w)
    diff_log = log_w[:, None] - log_w[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        loewner = np.where(np.abs(diff_w) > 1e-12 * np.maximum(w[:, None], w[None, :]), diff_log / diff_w, 1.0 / w[:, None])
    return _sym(Q @ (loewner * Vt) @ Q.T)


def _dexp(S: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Exact Frechet derivative D exp_S(H) using Loewner matrix in the eigenbasis of symmetric S."""
    w, Q = np.linalg.eigh(_sym(S))
    Ht = Q.T @ _sym(H) @ Q
    diff_w = w[:, None] - w[None, :]
    exp_w = np.exp(w)
    diff_exp = exp_w[:, None] - exp_w[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        loewner = np.where(np.abs(diff_w) > 1e-12, diff_exp / diff_w, exp_w[:, None])
    return _sym(Q @ (loewner * Ht) @ Q.T)


def _bw_transport_map(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Optimal linear transport map T = P^{-1/2} (P^{1/2} Q P^{1/2})^{1/2} P^{-1/2} with T P T = Q."""
    P_sqrt = _spd_sqrt(P)
    P_inv_sqrt = _spd_inv_sqrt(P)
    M = _spd_sqrt(P_sqrt @ _sym(Q) @ P_sqrt)
    return _sym(P_inv_sqrt @ M @ P_inv_sqrt)


def _lyap(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Solve P L + L P = V for symmetric/skew V using the eigenbasis of SPD P (exact, fast)."""
    w, Q = _spd_eigh(P)
    Vt = Q.T @ np.asarray(V, dtype=float) @ Q
    return Q @ (Vt / (w[:, None] + w[None, :])) @ Q.T


def _bw_inner(P: np.ndarray, U: np.ndarray, V: np.ndarray) -> float:
    """Bures-Wasserstein Riemannian inner product <U, V>_P = tr(L_U P L_V) = 0.5 * tr(L_U V)."""
    LU = _lyap(P, _sym(U))
    return float(0.5 * np.sum(LU * _sym(V)))


def _airm_inner(P: np.ndarray, U: np.ndarray, V: np.ndarray) -> float:
    """AIRM inner product <U, V>_P = tr(P^{-1} U P^{-1} V)."""
    P_inv_sqrt = _spd_inv_sqrt(P)
    Ut = P_inv_sqrt @ _sym(U) @ P_inv_sqrt
    Vt = P_inv_sqrt @ _sym(V) @ P_inv_sqrt
    return float(np.sum(Ut * Vt))


def _spd_inner(P: np.ndarray, U: np.ndarray, V: np.ndarray, metric: str) -> float:
    if metric == "airm":
        return _airm_inner(P, U, V)
    if metric == "log_euclid":
        return float(np.sum(_dlog(P, U) * _dlog(P, V)))
    return _bw_inner(P, U, V)


# --------------------------------------------------------------------------- SPD manifold operations


def spd_distance(P: np.ndarray, Q: np.ndarray, metric: str = "airm") -> float:
    """Geodesic distance between SPD matrices P and Q under ``metric`` in {'airm', 'log_euclid', 'bw'}."""
    _check_metric(metric)
    if metric == "airm":
        P_inv_sqrt = _spd_inv_sqrt(P)
        M = _sym(P_inv_sqrt @ _sym(Q) @ P_inv_sqrt)
        w = np.linalg.eigvalsh(M)
        if np.any(w <= 0.0):
            raise ValueError("Q must be strictly positive definite")
        return float(np.linalg.norm(np.log(w)))
    if metric == "log_euclid":
        return float(np.linalg.norm(_sym_log(P) - _sym_log(Q), ord="fro"))
    # Bures-Wasserstein: exact W_2 between N(0, P) and N(0, Q)
    Ps = _sym(np.asarray(P, dtype=float))
    Qs = _sym(np.asarray(Q, dtype=float))
    P_sqrt = _spd_sqrt(Ps)
    M_sqrt = _spd_sqrt(P_sqrt @ Qs @ P_sqrt)
    val = float(np.trace(Ps) + np.trace(Qs) - 2.0 * np.trace(M_sqrt))
    return float(np.sqrt(max(val, 0.0)))


def spd_exp(P: np.ndarray, V: np.ndarray, metric: str = "airm") -> np.ndarray:
    """Riemannian exponential map Exp_P(V) on S_{++}^n."""
    _check_metric(metric)
    Vs = _sym(np.asarray(V, dtype=float))
    if metric == "airm":
        P_sqrt = _spd_sqrt(P)
        P_inv_sqrt = _spd_inv_sqrt(P)
        return _sym(P_sqrt @ _sym_exp(P_inv_sqrt @ Vs @ P_inv_sqrt) @ P_sqrt)
    if metric == "log_euclid":
        return _sym_exp(_sym_log(P) + _dlog(P, Vs))
    # Bures-Wasserstein: Exp_P(V) = (I + L) P (I + L) where P L + L P = V
    L = _lyap(P, Vs)
    I_plus_L = np.eye(P.shape[0]) + L
    return _sym(I_plus_L @ _sym(P) @ I_plus_L)


def spd_log(P: np.ndarray, Q: np.ndarray, metric: str = "airm") -> np.ndarray:
    """Riemannian logarithm map Log_P(Q) on S_{++}^n."""
    _check_metric(metric)
    if metric == "airm":
        P_sqrt = _spd_sqrt(P)
        P_inv_sqrt = _spd_inv_sqrt(P)
        return _sym(P_sqrt @ _sym_log(P_inv_sqrt @ _sym(Q) @ P_inv_sqrt) @ P_sqrt)
    if metric == "log_euclid":
        logP = _sym_log(P)
        logQ = _sym_log(Q)
        return _dexp(logP, logQ - logP)
    # Bures-Wasserstein: Log_P(Q) = P T + T P - 2 P
    Ps = _sym(np.asarray(P, dtype=float))
    T = _bw_transport_map(Ps, Q)
    return _sym(Ps @ T + T @ Ps - 2.0 * Ps)


def spd_geodesic(P: np.ndarray, Q: np.ndarray, t: float, metric: str = "airm") -> np.ndarray:
    """Geodesic point gamma(t) connecting P (t=0) and Q (t=1) on S_{++}^n."""
    _check_metric(metric)
    t = float(t)
    if metric == "airm":
        P_sqrt = _spd_sqrt(P)
        P_inv_sqrt = _spd_inv_sqrt(P)
        M = P_inv_sqrt @ _sym(Q) @ P_inv_sqrt
        return _sym(P_sqrt @ _spd_func(M, lambda w: w**t) @ P_sqrt)
    if metric == "log_euclid":
        return _sym_exp((1.0 - t) * _sym_log(P) + t * _sym_log(Q))
    # Bures-Wasserstein: McCann interpolation ((1-t)I + tT) P ((1-t)I + tT)
    Ps = _sym(np.asarray(P, dtype=float))
    T = _bw_transport_map(Ps, Q)
    A = (1.0 - t) * np.eye(Ps.shape[0]) + t * T
    return _sym(A @ Ps @ A)


def spd_parallel_transport(P: np.ndarray, Q: np.ndarray, V: np.ndarray, metric: str = "airm") -> np.ndarray:
    """Parallel transport of tangent vector V at P to T_Q S_{++}^n along the geodesic from P to Q.

    * AIRM: exact closed-form congruence Gamma_{P->Q}(V) = G V G^T, G = P^{1/2}(P^{-1/2}QP^{-1/2})^{1/2}P^{-1/2}.
    * Log-Euclidean: exact pullback D exp_{log Q}(D log_P(V)).
    * Bures-Wasserstein: horizontal lift along the optimal transport geodesic gamma(t) integrated via RK4
      (exact isometry up to ODE tolerance).
    """
    _check_metric(metric)
    Vs = _sym(np.asarray(V, dtype=float))
    if metric == "airm":
        P_sqrt = _spd_sqrt(P)
        P_inv_sqrt = _spd_inv_sqrt(P)
        G = P_sqrt @ _spd_sqrt(P_inv_sqrt @ _sym(Q) @ P_inv_sqrt) @ P_inv_sqrt
        return _sym(G @ Vs @ G.T)
    if metric == "log_euclid":
        return _dexp(_sym_log(Q), _dlog(P, Vs))

    # Bures-Wasserstein: parallel transport in the horizontal bundle of pi(A) = A A^T.
    # Along A(t) = ((1-t)I + tT) P^{1/2}, velocity is A'(t) = (T - I) P^{1/2}.
    # A horizontal vector H(t) = L(t) A(t) is parallel iff d/dt H(t) is vertical, i.e.,
    # A(t)^T (H'(t)) is symmetric? Wait: H'(t) = L' A + L A' is vertical iff A^T H' + (H')^T A = 0,
    # Wait: vertical space is {A Omega : Omega skew}, orthogonal to horizontal space {L A : L sym}.
    # So H' is vertical iff H' = A Omega for skew Omega, i.e., A^T H' is skew!
    # Therefore A^T H' + (H')^T A = 0 => (L' P_t + P_t L') + (L A' A^T + A A'^T L) = 0 ->
    #Wait: d/dt(A^T H) = A'^T H + A^T H' is symmetric if A^T H' is skew, so the exact ODE for L(t) is:
    # Let S_t = A(t) A(t)^T = gamma(t), B_t = (T - I) P^{1/2} A(t)^T.
    # Since H' = L' A + L A' must lie in V_A = {A Omega : Omega skew},
    # for any sym W: tr(W A^T H') = 0 => H' A^T + A H'^T = 0!
    # => L' S_t + S_t L' = -(L B_t^T + B_t L)!
    Ps = _sym(np.asarray(P, dtype=float))
    T = _bw_transport_map(Ps, Q)
    TmI = T - np.eye(Ps.shape[0])
    L = _lyap(Ps, Vs)

    def rhs(t_val: float, L_mat: np.ndarray) -> np.ndarray:
        M_t = np.eye(Ps.shape[0]) + t_val * TmI
        S_t = _sym(M_t @ Ps @ M_t)
        # B_t^T = A(t) A'(t)^T = M_t P (T - I)
        BtT = M_t @ Ps @ TmI
        return _sym(_lyap(S_t, -(L_mat @ BtT + BtT.T @ L_mat)))

    n_steps = 32
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = i * dt
        k1 = rhs(t, L)
        k2 = rhs(t + 0.5 * dt, L + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, L + 0.5 * dt * k2)
        k4 = rhs(t + dt, L + dt * k3)
        L = _sym(L + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    Qs = _sym(np.asarray(Q, dtype=float))
    return _sym(L @ Qs + Qs @ L)


def spd_frechet_mean(
    matrices: list[np.ndarray] | np.ndarray,
    weights: np.ndarray | None = None,
    metric: str = "airm",
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Weighted Frechet mean (barycenter) of SPD matrices under ``metric`` in {'airm', 'log_euclid', 'bw'}.

    * AIRM: Karcher mean fixed-point iteration P <- Exp_P(sum_i w_i Log_P(A_i)).
    * Log-Euclidean: closed-form exp(sum_i w_i log(A_i)).
    * Bures-Wasserstein: Alvarez-Esteban et al. (2016) fixed-point iteration.
    """
    _check_metric(metric)
    mats = [np.asarray(A, dtype=float) for A in matrices]
    if not mats:
        raise ValueError("matrices must be non-empty")
    m = len(mats)
    w = np.full(m, 1.0 / m) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (m,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with positive sum and match len(matrices)")
    w = w / w.sum()

    if metric == "log_euclid":
        return _sym_exp(sum(wi * _sym_log(Ai) for wi, Ai in zip(w, mats)))

    if metric == "airm":
        P = _sym_exp(sum(wi * _sym_log(Ai) for wi, Ai in zip(w, mats)))
        for _ in range(max_iter):
            P_sqrt = _spd_sqrt(P)
            P_inv_sqrt = _spd_inv_sqrt(P)
            S = sum(wi * _sym_log(P_inv_sqrt @ _sym(Ai) @ P_inv_sqrt) for wi, Ai in zip(w, mats))
            if np.linalg.norm(S, ord="fro") < tol:
                break
            P = _sym(P_sqrt @ _sym_exp(S) @ P_sqrt)
        return P

    # Bures-Wasserstein: Alvarez-Esteban et al. (2016) fixed-point iteration
    S = sum(wi * _sym(Ai) for wi, Ai in zip(w, mats))
    for _ in range(max_iter):
        S_sqrt = _spd_sqrt(S)
        S_inv_sqrt = _spd_inv_sqrt(S)
        K = sum(wi * _spd_sqrt(S_sqrt @ _sym(Ai) @ S_sqrt) for wi, Ai in zip(w, mats))
        S_new = _sym(S_inv_sqrt @ (K @ K) @ S_inv_sqrt)
        rel = np.linalg.norm(S_new - S, ord="fro") / max(np.linalg.norm(S, ord="fro"), 1e-12)
        S = S_new
        if rel < tol:
            break
    return S


def _bw_vert_omega(P: np.ndarray, LU: np.ndarray, LV: np.ndarray) -> np.ndarray:
    """Skew-symmetric Omega solving P Omega + Omega P = -2 P^{1/2} [LU, LV] P^{1/2} for O'Neill's formula."""
    P_sqrt = _spd_sqrt(P)
    comm = LU @ LV - LV @ LU
    W = P_sqrt @ comm @ P_sqrt
    Omega = _lyap(P, -2.0 * W)
    return 0.5 * (Omega - Omega.T)


def spd_curvature(P: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray, metric: str = "airm") -> np.ndarray:
    """Riemann curvature tensor R_P(X, Y) Z on S_{++}^n.

    * AIRM: R_P(X, Y) Z = -1/4 P^{1/2} [[Xt, Yt], Zt] P^{1/2} where Xt = P^{-1/2} X P^{-1/2} (non-positive curvature).
    * Log-Euclidean: identically 0 (flat).
    * Bures-Wasserstein: exact O'Neill submersion tensor from pi: GL(n) -> S_{++}^n, A -> A A^T.
    """
    _check_metric(metric)
    n = P.shape[0]
    if metric == "log_euclid":
        return np.zeros((n, n), dtype=float)
    if metric == "airm":
        P_sqrt = _spd_sqrt(P)
        P_inv_sqrt = _spd_inv_sqrt(P)
        Xt = P_inv_sqrt @ _sym(X) @ P_inv_sqrt
        Yt = P_inv_sqrt @ _sym(Y) @ P_inv_sqrt
        Zt = P_inv_sqrt @ _sym(Z) @ P_inv_sqrt
        comm_xy = Xt @ Yt - Yt @ Xt
        comm_xyz = comm_xy @ Zt - Zt @ comm_xy
        return _sym(-0.25 * P_sqrt @ comm_xyz @ P_sqrt)

    # Bures-Wasserstein via O'Neill's formula for a flat Riemannian submersion:
    # <R(X, Y) Z, W> = 1/4 <[X,Y]^v, [W,Z]^v> - 1/4 <[Y,Z]^v, [W,X]^v> + 1/2 <[X,Z]^v, [W,Y]^v>
    # Reconstruct R_P(X, Y) Z in an orthonormal basis of T_P S_{++}^n.
    Ps = _sym(np.asarray(P, dtype=float))
    P_sqrt = _spd_sqrt(Ps)
    LX = _lyap(Ps, _sym(X))
    LY = _lyap(Ps, _sym(Y))
    LZ = _lyap(Ps, _sym(Z))
    v_xy = P_sqrt @ _bw_vert_omega(Ps, LX, LY)
    v_yz = P_sqrt @ _bw_vert_omega(Ps, LY, LZ)
    v_xz = P_sqrt @ _bw_vert_omega(Ps, LX, LZ)

    # Build basis of Sym(n) and evaluate <R(X, Y) Z, E_a> then map back via metric Gram matrix
    basis: list[np.ndarray] = []
    for i in range(n):
        for j in range(i, n):
            E = np.zeros((n, n), dtype=float)
            if i == j:
                E[i, i] = 1.0
            else:
                E[i, j] = E[j, i] = 1.0 / np.sqrt(2.0)
            basis.append(E)
    dim = len(basis)
    LE = [_lyap(Ps, E) for E in basis]
    gram = np.empty((dim, dim), dtype=float)
    rhs = np.empty(dim, dtype=float)
    for a in range(dim):
        LW = LE[a]
        for b in range(a, dim):
            val = float(0.5 * np.sum(LE[b] * basis[a]))
            gram[a, b] = gram[b, a] = val
        v_wz = P_sqrt @ _bw_vert_omega(Ps, LW, LZ)
        v_wx = P_sqrt @ _bw_vert_omega(Ps, LW, LX)
        v_wy = P_sqrt @ _bw_vert_omega(Ps, LW, LY)
        rhs[a] = (
            0.25 * float(np.sum(v_xy * v_wz))
            - 0.25 * float(np.sum(v_yz * v_wx))
            + 0.50 * float(np.sum(v_xz * v_wy))
        )
    coef = np.linalg.solve(gram, rhs)
    out = sum(c * E for c, E in zip(coef, basis))
    return _sym(out)


def spd_sectional_curvature(P: np.ndarray, X: np.ndarray, Y: np.ndarray, metric: str = "airm") -> float:
    """Sectional curvature K_P(X, Y) = <R_P(X, Y) Y, X>_P / (||X||_P^2 ||Y||_P^2 - <X, Y>_P^2)."""
    _check_metric(metric)
    if metric == "log_euclid":
        return 0.0
    xx = _spd_inner(P, X, X, metric)
    yy = _spd_inner(P, Y, Y, metric)
    xy = _spd_inner(P, X, Y, metric)
    denom = xx * yy - xy * xy
    if denom <= 1e-18 * max(xx * yy, 1.0):
        raise ValueError("tangent vectors X and Y must be linearly independent")
    if metric == "airm":
        P_inv_sqrt = _spd_inv_sqrt(P)
        Xt = P_inv_sqrt @ _sym(X) @ P_inv_sqrt
        Yt = P_inv_sqrt @ _sym(Y) @ P_inv_sqrt
        comm = Xt @ Yt - Yt @ Xt
        return float(-0.25 * np.sum(comm * comm) / denom)
    # Bures-Wasserstein: K = (3/4) ||[L_X, L_Y]^v||^2 / denom >= 0
    Ps = _sym(np.asarray(P, dtype=float))
    P_sqrt = _spd_sqrt(Ps)
    LX = _lyap(Ps, _sym(X))
    LY = _lyap(Ps, _sym(Y))
    v_xy = P_sqrt @ _bw_vert_omega(Ps, LX, LY)
    return float(0.75 * np.sum(v_xy * v_xy) / denom)


# --------------------------------------------------------------------------- Extended OT


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    """Generalized KL divergence sum_i (p_i log(p_i / q_i) - p_i + q_i)."""
    mask = p > 0
    term = np.sum(p[mask] * np.log(p[mask] / q[mask])) if np.any(mask) else 0.0
    return float(term - np.sum(p) + np.sum(q))


def sinkhorn_unbalanced(
    a: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
    eps: float,
    tau1: float,
    tau2: float,
    max_iter: int = 5000,
    tol: float = 1e-9,
) -> dict:
    """Entropic unbalanced OT (Chizat et al. 2018) in the log domain.

    Solves min_{P >= 0} <P, C> + eps KL(P | a (x) b) + tau1 KL(P1 | a) + tau2 KL(P^T 1 | b)
    via damped Sinkhorn updates with rho_k = tau_k / (tau_k + eps).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    C = np.asarray(C, dtype=float)
    if C.shape != (a.size, b.size) or eps <= 0 or tau1 <= 0 or tau2 <= 0:
        raise ValueError("bad shapes or non-positive eps/tau")
    if np.any(a < 0) or np.any(b < 0) or a.sum() <= 0 or b.sum() <= 0:
        raise ValueError("a and b must be non-negative with positive total mass")

    rho1 = float(tau1 / (tau1 + eps)) if np.isfinite(tau1) else 1.0
    rho2 = float(tau2 / (tau2 + eps)) if np.isfinite(tau2) else 1.0
    with np.errstate(divide="ignore"):
        la, lb = np.log(a), np.log(b)
    f = np.zeros(a.size, dtype=float)
    g = np.zeros(b.size, dtype=float)
    converged = False
    it = 0
    err_hist: list[float] = []

    for it in range(1, max_iter + 1):
        f_new = -rho1 * eps * logsumexp((g[None, :] - C) / eps + lb[None, :], axis=1)
        g_new = -rho2 * eps * logsumexp((f_new[:, None] - C) / eps + la[:, None], axis=0)
        if it % 5 == 0:
            err = float(max(np.max(np.abs(f_new - f)), np.max(np.abs(g_new - g))))
            err_hist.append(err)
            if err < tol:
                f, g = f_new, g_new
                converged = True
                break
        f, g = f_new, g_new

    nz = (a[:, None] > 0) & (b[None, :] > 0) & np.isfinite(C)
    with np.errstate(invalid="ignore"):
        logP = (f[:, None] + g[None, :] - C) / eps + la[:, None] + lb[None, :]
    P = np.where(nz, np.exp(np.where(nz, logP, -np.inf)), 0.0)
    cost = float(np.sum(P[nz] * C[nz])) if nz.any() else 0.0
    kl_p = _kl_div(P.ravel(), np.outer(a, b).ravel())
    kl_r = _kl_div(P.sum(axis=1), a) if np.isfinite(tau1) else 0.0
    kl_c = _kl_div(P.sum(axis=0), b) if np.isfinite(tau2) else 0.0
    obj = cost + eps * kl_p + (tau1 * kl_r if np.isfinite(tau1) else 0.0) + (tau2 * kl_c if np.isfinite(tau2) else 0.0)
    return {
        "plan": P,
        "f": f,
        "g": g,
        "cost": cost,
        "obj": float(obj),
        "iters": it,
        "converged": converged,
        "err": err_hist,
    }


def emd_exact(
    a: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Earth Mover's Distance (optimal transport LP) solved via SciPy HiGHS.

    Returns ``(cost, plan, f, g)`` where ``f, g`` are optimal dual potentials satisfying:
    * dual feasibility: ``f[i] + g[j] <= C[i, j]``
    * strong duality:   ``a @ f + b @ g == cost``
    * complementary slackness: ``plan[i, j] * (C[i, j] - f[i] - g[j]) == 0``.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    C = np.asarray(C, dtype=float)
    n, m = C.shape
    if a.shape != (n,) or b.shape != (m,):
        raise ValueError("cost matrix C shape must match (len(a), len(b))")
    if np.any(a < 0) or np.any(b < 0) or abs(a.sum() - b.sum()) > 1e-8:
        raise ValueError("a and b must be non-negative with equal total mass")

    # Sparse equality constraint matrix A_eq x = [a; b]
    row_r = np.repeat(np.arange(n), m)
    col_r = np.arange(n * m)
    row_c = n + np.tile(np.arange(m), n)
    col_c = np.arange(n * m)
    rows = np.concatenate([row_r, row_c])
    cols = np.concatenate([col_r, col_c])
    data = np.ones(2 * n * m, dtype=float)
    A_eq = sparse.csc_matrix((data, (rows, cols)), shape=(n + m, n * m))
    b_eq = np.concatenate([a, b])

    res = optimize.linprog(C.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")
    plan = res.x.reshape(n, m)
    cost = float(res.fun)
    marg = np.asarray(res.eqlin.marginals, dtype=float)
    f, g = marg[:n].copy(), marg[n:].copy()
    # Center dual gauge
    shift = float(np.mean(f))
    f -= shift
    g += shift
    return cost, plan, f, g


def gromov_wasserstein(
    Cx: np.ndarray,
    Cy: np.ndarray,
    a: np.ndarray | None = None,
    b: np.ndarray | None = None,
    eps: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-9,
    sinkhorn_max_iter: int = 2000,
    sinkhorn_tol: float = 1e-9,
    P0: np.ndarray | None = None,
) -> dict:
    """Entropic Gromov-Wasserstein discrepancy with squared loss via O(n^2 m + n m^2) factored gradient.

    Minimizes sum_{i,j,k,l} (Cx_{ik} - Cy_{jl})^2 P_{ij} P_{kl} + eps KL(P | a (x) b) over P in U(a, b)
    (Peyre, Cuturi & Solomon 2016). Optional ``P0`` overrides the default ``a (x) b`` init.
    """
    Cx = np.asarray(Cx, dtype=float)
    Cy = np.asarray(Cy, dtype=float)
    if Cx.ndim != 2 or Cx.shape[0] != Cx.shape[1]:
        raise ValueError("Cx must be a square 2-D matrix")
    if Cy.ndim != 2 or Cy.shape[0] != Cy.shape[1]:
        raise ValueError("Cy must be a square 2-D matrix")
    if eps <= 0:
        raise ValueError("eps must be > 0")
    n, m = Cx.shape[0], Cy.shape[0]
    a = np.full(n, 1.0 / n) if a is None else np.asarray(a, dtype=float)
    b = np.full(m, 1.0 / m) if b is None else np.asarray(b, dtype=float)
    if abs(a.sum() - 1.0) > 1e-9 or abs(b.sum() - 1.0) > 1e-9:
        raise ValueError("a and b must sum to 1")

    constC = ((Cx * Cx) @ a)[:, None] + ((Cy * Cy).T @ b)[None, :]
    P = np.outer(a, b) if P0 is None else np.asarray(P0, dtype=float).copy()
    if P.shape != (n, m):
        raise ValueError(f"P0 must have shape {(n, m)}, got {P.shape}")
    err_hist: list[float] = []
    converged = False
    it = 0

    for it in range(1, max_iter + 1):  # noqa: B007
        # Factored O(n^2 m + n m^2) tensor-matrix product
        M = constC - 2.0 * (Cx @ P @ Cy.T)
        res = sinkhorn_log(a, b, M, eps=eps, max_iter=sinkhorn_max_iter, tol=sinkhorn_tol)
        P_new = res["plan"]
        err = float(np.abs(P_new - P).sum())
        err_hist.append(err)
        P = P_new
        if err < tol:
            converged = True
            break

    M_final = constC - 2.0 * (Cx @ P @ Cy.T)
    gw_dist2 = float(max(np.sum(M_final * P), 0.0))
    return {
        "plan": P,
        "gw_dist2": gw_dist2,
        "gw_dist": float(np.sqrt(gw_dist2)),
        "iters": it,
        "converged": converged,
        "err": err_hist,
    }
