"""Critical phenomena (exact Onsager thermodynamics, Wolff cluster sampler) and Sherrington-Kirkpatrick spin glass.

Pure NumPy/SciPy implementations for 2-D Ising criticality and infinite-range mean-field spin glasses:

* ``onsager_free_energy`` and ``onsager_specific_heat``: exact infinite-lattice thermodynamic potentials (h = 0, k_B = 1)
  consistent with ``axiom.statphys.ising.onsager_energy`` via thermodynamic derivatives.
* ``wolff_sweep``: single-cluster Wolff Monte Carlo update for the 2-D periodic Ising lattice with the exact
  cluster-size susceptibility estimator ``chi = <|C|> / T``.
* ``sk_exact``: brute-force canonical enumeration of the Sherrington-Kirkpatrick (SK) model for ``N <= 14``.
* ``sk_rs_solve``: replica-symmetric (RS) saddle-point solver via Gauss-Hermite quadrature plus the exact
  de Almeida-Thouless (AT) stability eigenvalue ``lambda_AT``.
* ``sk_tap_solve``: damped Thouless-Anderson-Palmer (TAP) mean-field solver with the Onsager reaction term.
* ``sk_parallel_tempering``: two-replica parallel tempering sampler yielding the Parisi overlap distribution ``P(q)``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

from axiom.statphys.ising import TC_ISING

__all__ = [
    "onsager_free_energy",
    "onsager_specific_heat",
    "wolff_sweep",
    "sk_exact",
    "sk_rs_solve",
    "sk_tap_solve",
    "sk_parallel_tempering",
]


# ----------------------------------------------------------------------------- exact Onsager thermodynamics
def _onsager_kappa(K: float) -> float:
    """Elliptic modulus kappa = 2 sinh(2K) / cosh^2(2K) = 2 tanh(2K) / cosh(2K), overflow-safe."""
    if 2.0 * K > 700.0:
        return 0.0
    return float(2.0 * math.tanh(2.0 * K) / math.cosh(2.0 * K))


def onsager_free_energy(T, J: float = 1.0):
    """Exact Helmholtz free energy per spin of the infinite 2-D square Ising lattice (h = 0, k_B = 1).

    -beta f = ln(2 cosh(2K)) + (1 / pi) int_0^{pi/2} ln[(1 + sqrt(1 - kappa^2 sin^2 theta)) / 2] dtheta,
    where K = J / T and kappa = 2 sinh(2K) / cosh^2(2K).
    """
    if J <= 0:
        raise ValueError("J must be positive")
    T_arr = np.asarray(T, dtype=float)
    if np.any(T_arr <= 0):
        raise ValueError("T must be positive")
    scalar = T_arr.ndim == 0
    Ts = np.atleast_1d(T_arr)
    out = np.empty_like(Ts)
    for idx, t in enumerate(Ts.ravel()):
        K = J / float(t)
        # Overflow-safe ln(2 cosh(2K)) = 2K + ln(1 + exp(-4K))
        ln_2cosh = 2.0 * K + (math.log1p(math.exp(-4.0 * K)) if 4.0 * K < 700.0 else 0.0)
        kap = _onsager_kappa(K)
        if kap < 1e-12:
            integral = 0.0
        else:
            k2 = kap * kap

            def integrand(theta: float, k2: float = k2) -> float:
                s2 = math.sin(theta) ** 2
                arg = max(0.0, 1.0 - k2 * s2)
                return math.log(0.5 * (1.0 + math.sqrt(arg)))

            integral, _ = quad(integrand, 0.0, 0.5 * math.pi, epsabs=1e-13, epsrel=1e-13, limit=200)
        minus_beta_f = ln_2cosh + integral / math.pi
        out.ravel()[idx] = -float(t) * minus_beta_f
    return float(out[0]) if scalar else out


def onsager_specific_heat(T, J: float = 1.0):
    """Exact specific heat per spin of the infinite 2-D square Ising lattice (h = 0, k_B = 1).

    Diverges logarithmically at T_c = 2 J / ln(1 + sqrt(2)): returns ``inf`` at T == T_c.
    """
    if J <= 0:
        raise ValueError("J must be positive")
    T_arr = np.asarray(T, dtype=float)
    if np.any(T_arr <= 0):
        raise ValueError("T must be positive")
    scalar = T_arr.ndim == 0
    Ts = np.atleast_1d(T_arr)
    Tc = J * TC_ISING
    out = np.empty_like(Ts)
    for idx, t in enumerate(Ts.ravel()):
        tf = float(t)
        if math.isclose(tf, Tc, rel_tol=1e-13, abs_tol=1e-13):
            out.ravel()[idx] = math.inf
            continue
        K = J / tf
        if 2.0 * K > 350.0:
            out.ravel()[idx] = 0.0
            continue
        th = math.tanh(2.0 * K)
        kap = _onsager_kappa(K)
        k2 = kap * kap
        kp = 2.0 * th * th - 1.0  # kappa' = 2 tanh^2(2K) - 1, kappa^2 + kappa'^2 = 1
        K1 = float(ellipk(k2))
        E1 = float(ellipe(k2))
        pref = (2.0 / math.pi) * (K / th) ** 2
        bracket = 2.0 * K1 - 2.0 * E1 - (1.0 - kp) * (0.5 * math.pi + kp * K1)
        out.ravel()[idx] = pref * bracket
    return float(out[0]) if scalar else out


# ----------------------------------------------------------------------------- Wolff single-cluster sampler
def wolff_sweep(
    s: np.ndarray,
    T: float,
    rng: np.random.Generator | None = None,
    J: float = 1.0,
    n_flips: int = 1,
) -> dict:
    """Single-cluster Wolff Monte Carlo update on a 2-D periodic Ising lattice (h = 0, in place).

    Each cluster flip selects a random seed site, grows a bond-connected cluster of parallel spins with
    activation probability ``p_add = 1 - exp(-2 J / T)``, and flips the entire cluster.  In the symmetric
    disordered phase, the mean cluster size gives an exact improved susceptibility estimator:
    ``chi_est = <|C|> / T``.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    if n_flips < 1:
        raise ValueError("n_flips must be >= 1")
    if s.ndim != 2 or s.shape[0] < 2 or s.shape[1] < 2:
        raise ValueError("s must be a 2-D lattice of shape (Lx, Ly) with Lx, Ly >= 2")
    rng = rng or np.random.default_rng()
    Lx, Ly = s.shape
    p_add = -math.expm1(-2.0 * J / T)
    sizes = np.empty(n_flips, dtype=np.int64)
    g = s.tolist()

    for f in range(n_flips):
        i0 = int(rng.integers(0, Lx))
        j0 = int(rng.integers(0, Ly))
        spin = g[i0][j0]
        new_spin = -spin
        g[i0][j0] = new_spin
        stack = [(i0, j0)]
        size = 1
        while stack:
            i, j = stack.pop()
            # 4 periodic neighbours
            nb = (((i + 1) % Lx, j), ((i - 1) % Lx, j), (i, (j + 1) % Ly), (i, (j - 1) % Ly))
            for ni, nj in nb:
                if g[ni][nj] == spin and rng.random() < p_add:
                    g[ni][nj] = new_spin
                    stack.append((ni, nj))
                    size += 1
        sizes[f] = size
    s[...] = g
    mean_c = float(sizes.mean())
    return dict(cluster_sizes=sizes, mean_cluster_size=mean_c, chi_est=mean_c / T)


# ----------------------------------------------------------------------------- Sherrington-Kirkpatrick spin glass
def _validate_sk_matrix(J_mat: np.ndarray) -> np.ndarray:
    J_mat = np.asarray(J_mat, dtype=float)
    if J_mat.ndim != 2 or J_mat.shape[0] != J_mat.shape[1] or J_mat.shape[0] < 2:
        raise ValueError("J_mat must be a square matrix of shape (N, N) with N >= 2")
    if not np.allclose(J_mat, J_mat.T, atol=1e-12):
        raise ValueError("J_mat must be symmetric")
    J_sym = 0.5 * (J_mat + J_mat.T)
    np.fill_diagonal(J_sym, 0.0)
    return J_sym


def sk_exact(J_mat: np.ndarray, T: float, h: float = 0.0, compute_pq: bool | None = None) -> dict:
    """Exact brute-force canonical averages for the SK spin glass (N <= 14).

    Hamiltonian: ``H(s) = -0.5 * s^T J s - h * sum_i s_i`` with ``s_i in {-1, +1}`` and zero-diagonal symmetric ``J``.
    Computes free energy per spin ``f``, energy per spin ``e``, specific heat per spin ``c_v``, magnetization ``m``,
    ``q_ea = (1/N) sum_i <s_i>^2``, exact two-replica second moment ``q2 = (1/N^2) sum_{i,j} <s_i s_j>^2``, and
    (for ``N <= 10`` or ``compute_pq=True``) the exact two-replica overlap distribution ``P(q)``.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    J_sym = _validate_sk_matrix(J_mat)
    N = J_sym.shape[0]
    if N > 14:
        raise ValueError("sk_exact supports N <= 14")
    if compute_pq is None:
        compute_pq = N <= 10

    idx = np.arange(1 << N, dtype=np.int32)
    bits = (idx[:, None] >> np.arange(N, dtype=np.int32)[None, :]) & 1
    S = (2 * bits - 1).astype(np.float64)  # (2^N, N)
    E = -0.5 * np.einsum("ri,ij,rj->r", S, J_sym, S) - h * S.sum(axis=1)
    E_min = float(E.min())
    lw = -(E - E_min) / T
    w = np.exp(lw)
    Z_shift = float(w.sum())
    probs = w / Z_shift
    log_Z = math.log(Z_shift) - E_min / T

    e_tot = float(probs @ E)
    e2_tot = float(probs @ (E * E))
    m_i = probs @ S  # (N,)
    C = (S * probs[:, None]).T @ S  # <s_i s_j>
    q_ea = float(np.mean(m_i**2))
    q2 = float(np.mean(C**2))

    out = dict(
        f=float(-T * log_Z / N),
        e=e_tot / N,
        c_v=(e2_tot - e_tot**2) / (T * T * N),
        m=float(m_i.mean()),
        q_ea=q_ea,
        q2=q2,
        m_i=m_i,
        corr=C,
    )
    if compute_pq:
        if N > 12:
            raise ValueError("exact P(q) computation supports N <= 12")
        # Exact overlap values q = (s . s') / N in {-1, -1 + 2/N, ..., 1}
        q_vals = np.linspace(-1.0, 1.0, N + 1)
        P_q = np.zeros(N + 1, dtype=float)
        # Chunk over rows to bound memory
        chunk = 256
        for start in range(0, S.shape[0], chunk):
            stop = min(start + chunk, S.shape[0])
            dots = S[start:stop] @ S.T  # integer in {-N, -N+2, ..., N}
            bins = np.rint(0.5 * (dots + N)).astype(np.int64)
            ww = probs[start:stop, None] * probs[None, :]
            P_q += np.bincount(bins.ravel(), weights=ww.ravel(), minlength=N + 1)
        out["q_vals"] = q_vals
        out["P_q"] = P_q
    return out


def sk_rs_solve(
    T: float,
    J: float = 1.0,
    h: float = 0.0,
    n_quad: int = 101,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> dict:
    """Replica-symmetric (RS) saddle-point solution of the SK model (J_ij ~ N(0, J^2 / N)).

    Solves ``q = E_z[tanh^2(beta (J sqrt(q) z + h))]`` via damped fixed-point iteration with Gauss-Hermite
    quadrature, and evaluates the de Almeida-Thouless (AT) stability eigenvalue:
    ``lambda_AT = 1 - (beta J)^2 E_z[sech^4(beta (J sqrt(q) z + h))]``.
    RS is locally stable iff ``lambda_AT > 0``.
    """
    if T <= 0 or J < 0:
        raise ValueError("need T > 0 and J >= 0")
    if n_quad < 11:
        raise ValueError("n_quad must be >= 11")
    beta = 1.0 / T
    xg, wg = np.polynomial.hermite.hermgauss(n_quad)
    z = np.sqrt(2.0) * xg
    w = wg / np.sqrt(np.pi)

    # Initial guess: exact zero at h=0, T>=J; positive below Tc
    if h == 0.0 and T >= J:
        q = 0.0
    else:
        q = 0.5 if T < J else min(0.5, (beta * h) ** 2 / (1.0 + (beta * h) ** 2) + 0.05)

    converged = False
    n_iter = 0
    for k in range(1, max_iter + 1):
        n_iter = k
        field = beta * (J * math.sqrt(max(0.0, q)) * z + h)
        t = np.tanh(field)
        q_new = float(w @ (t * t))
        if abs(q_new - q) < tol:
            q = q_new
            converged = True
            break
        q = 0.5 * q + 0.5 * q_new

    field = beta * (J * math.sqrt(max(0.0, q)) * z + h)
    t = np.tanh(field)
    m = float(w @ t)
    # Overflow-safe ln(2 cosh(field)) = |field| + ln(1 + exp(-2 |field|))
    af = np.abs(field)
    ln_2cosh = af + np.log1p(np.exp(-2.0 * af))
    minus_beta_f = 0.25 * (beta * J) ** 2 * (1.0 - q) ** 2 + float(w @ ln_2cosh)
    f = float(-T * minus_beta_f)
    e = float(-0.5 * beta * J * J * (1.0 - q * q) - h * m)
    s = float(beta * (e - f))
    sech2 = 1.0 - t * t
    lambda_at = float(1.0 - (beta * J) ** 2 * (w @ (sech2 * sech2)))
    return dict(
        q=float(q),
        m=m,
        f=f,
        e=e,
        s=s,
        lambda_at=lambda_at,
        stable=bool(lambda_at > 0.0),
        converged=converged,
        n_iter=n_iter,
    )


def sk_tap_solve(
    J_mat: np.ndarray,
    T: float,
    h: float = 0.0,
    damping: float = 0.3,
    tol: float = 1e-10,
    max_iter: int = 2000,
    m0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Solve the Thouless-Anderson-Palmer (TAP) equations with Onsager reaction term by damped iteration.

    ``m_i = tanh(beta * h + beta * sum_j J_ij m_j - beta^2 * m_i * sum_j J_ij^2 (1 - m_j^2))``.
    """
    if T <= 0:
        raise ValueError("T must be positive")
    if not (0.0 < damping <= 1.0):
        raise ValueError("damping must lie in (0, 1]")
    J_sym = _validate_sk_matrix(J_mat)
    N = J_sym.shape[0]
    beta = 1.0 / T
    J2 = J_sym * J_sym

    if m0 is not None:
        m = np.array(m0, dtype=float, copy=True)
        if m.shape != (N,):
            raise ValueError(f"m0 must have shape ({N},)")
    else:
        rng = rng or np.random.default_rng(0)
        m = rng.uniform(-0.1, 0.1, size=N)

    converged = False
    n_iter = 0
    residual = np.inf
    for k in range(1, max_iter + 1):
        n_iter = k
        onsager = (beta * beta) * m * (J2 @ (1.0 - m * m))
        eff_field = beta * (h + J_sym @ m) - onsager
        m_target = np.tanh(eff_field)
        residual = float(np.max(np.abs(m_target - m)))
        m = (1.0 - damping) * m + damping * m_target
        if residual < tol:
            converged = True
            break

    # Final TAP free energy per spin
    eps = 1e-15
    mp = np.clip(0.5 * (1.0 + m), eps, 1.0 - eps)
    mm = np.clip(0.5 * (1.0 - m), eps, 1.0 - eps)
    entropy_term = float(np.sum(mp * np.log(mp) + mm * np.log(mm)))
    om = 1.0 - m * m
    f_tap = float(
        (
            -0.5 * float(m @ J_sym @ m)
            - h * float(m.sum())
            - 0.25 * beta * float(om @ J2 @ om)
            + T * entropy_term
        )
        / N
    )
    return dict(
        m=m,
        q=float(np.mean(m * m)),
        residual=residual,
        f_tap=f_tap,
        converged=converged,
        n_iter=n_iter,
    )


def sk_parallel_tempering(
    J_mat: np.ndarray,
    temps: np.ndarray,
    n_therm: int,
    n_meas: int,
    swaps_per_sweep: int = 1,
    rng: np.random.Generator | None = None,
    n_bins: int = 41,
    h: float = 0.0,
) -> dict:
    """Two-replica parallel tempering (replica exchange) for the SK spin glass.

    Runs two independent ladders of replicas ``(A, B)`` across ``temps`` to sample the Parisi overlap
    ``q = (1/N) sum_i s_i^A s_i^B`` and its distribution ``P(q)`` at every temperature.
    """
    J_sym = _validate_sk_matrix(J_mat)
    temps = np.sort(np.asarray(temps, dtype=float))
    if temps.ndim != 1 or temps.size < 1 or np.any(temps <= 0):
        raise ValueError("temps must be a non-empty 1-D array of positive temperatures")
    if n_therm < 0 or n_meas < 1 or swaps_per_sweep < 0:
        raise ValueError("invalid n_therm, n_meas, or swaps_per_sweep")
    rng = rng or np.random.default_rng()
    N = J_sym.shape[0]
    M = temps.size
    betas = 1.0 / temps

    # Two independent ladders: shape (M, N)
    sA = (2 * rng.integers(0, 2, size=(M, N)) - 1).astype(np.float64)
    sB = (2 * rng.integers(0, 2, size=(M, N)) - 1).astype(np.float64)
    hA = sA @ J_sym + h
    hB = sB @ J_sym + h
    EA = -0.5 * np.sum(sA * (sA @ J_sym), axis=1) - h * sA.sum(axis=1)
    EB = -0.5 * np.sum(sB * (sB @ J_sym), axis=1) - h * sB.sum(axis=1)

    def metro_sweep(s, loc_h, E):
        for i in rng.permutation(N):
            dE = 2.0 * s[:, i] * loc_h[:, i]
            acc = (dE <= 0.0) | (rng.random(M) < np.exp(-np.clip(betas * dE, 0.0, 745.0)))
            if np.any(acc):
                delta = -2.0 * s[acc, i]
                s[acc, i] += delta
                loc_h[acc] += delta[:, None] * J_sym[i][None, :]
                E[acc] += dE[acc]

    swap_acc = np.zeros(max(0, M - 1), dtype=np.int64)
    swap_att = np.zeros(max(0, M - 1), dtype=np.int64)

    def swap_step(s, loc_h, E):
        for parity in (0, 1):
            for k in range(parity, M - 1, 2):
                swap_att[k] += 1
                delta = (betas[k] - betas[k + 1]) * (E[k] - E[k + 1])
                if delta >= 0.0 or rng.random() < math.exp(max(delta, -745.0)):
                    s[k], s[k + 1] = s[k + 1].copy(), s[k].copy()
                    loc_h[k], loc_h[k + 1] = loc_h[k + 1].copy(), loc_h[k].copy()
                    E[k], E[k + 1] = E[k + 1], E[k]
                    swap_acc[k] += 1


    for _ in range(n_therm):
        metro_sweep(sA, hA, EA)
        metro_sweep(sB, hB, EB)
        for _ in range(swaps_per_sweep):
            swap_step(sA, hA, EA)
            swap_step(sB, hB, EB)

    e_series = np.empty((n_meas, M), dtype=float)
    q_series = np.empty((n_meas, M), dtype=float)
    for t in range(n_meas):
        metro_sweep(sA, hA, EA)
        metro_sweep(sB, hB, EB)
        for _ in range(swaps_per_sweep):
            swap_step(sA, hA, EA)
            swap_step(sB, hB, EB)
        e_series[t] = 0.5 * (EA + EB) / N
        q_series[t] = np.mean(sA * sB, axis=1)

    edges = np.linspace(-1.0 - 1.0 / n_bins, 1.0 + 1.0 / n_bins, n_bins + 1)
    q_centers = 0.5 * (edges[:-1] + edges[1:])
    P_q = np.empty((M, n_bins), dtype=float)
    for k in range(M):
        hist, _ = np.histogram(q_series[:, k], bins=edges, density=True)
        P_q[k] = hist
    swap_rates = np.where(swap_att > 0, swap_acc / np.maximum(swap_att, 1), np.nan)
    return dict(
        temps=temps,
        e=e_series,
        q=q_series,
        q_centers=q_centers,
        P_q=P_q,
        swap_rates=swap_rates,
    )
