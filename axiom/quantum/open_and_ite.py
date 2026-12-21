"""Open quantum systems (GKSL/Lindblad, Choi/CPTP, noisy EWL game) and complex 1-D TEBD (imaginary & real time).

Pure NumPy/SciPy classical simulations:

* Open quantum systems:
  - ``lindblad_liouvillian``: exact GKSL superoperator in column-stacking convention.
  - ``evolve_lindblad``: exact matrix-exponential evolution tracking trace, purity, and minimum eigenvalue.
  - ``choi_matrix`` and ``check_cptp``: Choi-Jamiolkowski representation and complete-positivity / trace-preservation test.
  - ``noisy_ewl_payoffs``: Eisert-Wilkens-Lewenstein quantum prisoner's dilemma (via ``axiom.games.games_quantum``)
    subject to local depolarizing, dephasing, or amplitude-damping channels.
* Matrix-product state dynamics (compatible with ``axiom.quantum.tnet_mps``):
  - ``tebd_chain``: complex-dtype 2nd- and 4th-order Suzuki-Trotter TEBD for general 1-D spin chains in imaginary
    time (ground-state cooling) or real time (unitary evolution).
  - ``mps_expect_local``, ``mps_correlator``, and ``mps_overlap`` (normalized inner product for Loschmidt echo).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from axiom.games import games_quantum as gq

__all__ = [
    "lindblad_liouvillian",
    "evolve_lindblad",
    "choi_matrix",
    "check_cptp",
    "noisy_ewl_payoffs",
    "tebd_chain",
    "mps_expect_local",
    "mps_correlator",
    "mps_overlap",
]


# ----------------------------------------------------------------------------- Lindblad / GKSL
def lindblad_liouvillian(H: np.ndarray, jump_ops: Sequence[np.ndarray] = ()) -> np.ndarray:
    """Build the GKSL (Lindblad) Liouvillian superoperator in column-stacking convention.

    ``vec(rho) = rho.reshape(-1, order='F')`` satisfies ``d vec(rho) / dt = L @ vec(rho)``, representing
        d rho / dt = -i [H, rho] + sum_k (L_k rho L_k^dag - 0.5 {L_k^dag L_k, rho}).
    """
    H = np.asarray(H, dtype=complex)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H must be a square matrix")
    if not np.allclose(H, H.conj().T, atol=1e-12):
        raise ValueError("H must be Hermitian")
    d = H.shape[0]
    eye = np.eye(d, dtype=complex)
    L_super = -1j * (np.kron(eye, H) - np.kron(H.T, eye))
    for Lk in jump_ops:
        Lk = np.asarray(Lk, dtype=complex)
        if Lk.shape != (d, d):
            raise ValueError(f"jump operator shape {Lk.shape} does not match H shape {(d, d)}")
        LdagL = Lk.conj().T @ Lk
        L_super += np.kron(Lk.conj(), Lk) - 0.5 * np.kron(eye, LdagL) - 0.5 * np.kron(LdagL.T, eye)
    return L_super


def evolve_lindblad(
    rho0: np.ndarray,
    H: np.ndarray,
    jump_ops: Sequence[np.ndarray],
    ts: np.ndarray | float,
) -> dict:
    """Evolve a density matrix ``rho0`` under the GKSL master equation at times ``ts``."""
    rho0 = np.asarray(rho0, dtype=complex)
    d = rho0.shape[0]
    if rho0.shape != (d, d):
        raise ValueError("rho0 must be a square matrix")
    t_arr = np.atleast_1d(np.asarray(ts, dtype=float))
    if np.any(t_arr < 0):
        raise ValueError("times ts must be non-negative")
    L_super = lindblad_liouvillian(H, jump_ops)
    v0 = rho0.reshape(-1, order="F")

    rhos = np.empty((t_arr.size, d, d), dtype=complex)
    # Use expm_multiply directly for arbitrary (possibly non-uniform) sorted non-negative times
    order = np.argsort(t_arr)
    t_sorted = t_arr[order]
    v_cur = v0.copy()
    t_prev = 0.0
    for idx_s, t_val in zip(order, t_sorted):
        dt = float(t_val - t_prev)
        if dt > 0.0:
            v_cur = expm_multiply(dt * L_super, v_cur)
        t_prev = float(t_val)
        rhos[idx_s] = v_cur.reshape((d, d), order="F")

    traces = np.trace(rhos, axis1=1, axis2=2)
    purities = np.real(np.einsum("tij,tji->t", rhos, rhos))
    min_eigs = np.array([float(np.linalg.eigvalsh(0.5 * (r + r.conj().T))[0]) for r in rhos])
    return dict(ts=t_arr, rhos=rhos, traces=traces, purities=purities, min_eigs=min_eigs)


# ----------------------------------------------------------------------------- Choi & CPTP
def choi_matrix(channel_map: Callable[[np.ndarray], np.ndarray] | np.ndarray, d: int) -> np.ndarray:
    """Compute the unnormalized Choi-Jamiolkowski matrix ``J = sum_{i,j} |i><j| (x) E(|i><j|)``.

    ``channel_map`` may be a callable ``rho -> E(rho)`` or a ``(d^2, d^2)`` superoperator matrix in
    column-stacking convention.
    """
    if d < 1:
        raise ValueError("dimension d must be >= 1")
    if callable(channel_map):
        fn = channel_map
    else:
        M = np.asarray(channel_map, dtype=complex)
        if M.shape != (d * d, d * d):
            raise ValueError(f"superoperator must have shape {(d * d, d * d)}, got {M.shape}")
        fn = lambda rho: (M @ rho.reshape(-1, order="F")).reshape((d, d), order="F")

    J = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d), dtype=complex)
            Eij[i, j] = 1.0
            out = np.asarray(fn(Eij), dtype=complex)
            if out.shape != (d, d):
                raise ValueError(f"channel output shape {out.shape} does not match {(d, d)}")
            J[i * d : (i + 1) * d, j * d : (j + 1) * d] = out
    return J


def check_cptp(
    channel_map: Callable[[np.ndarray], np.ndarray] | np.ndarray,
    d: int,
    tol: float = 1e-10,
) -> dict:
    """Verify whether a linear superoperator is completely positive and trace preserving (CPTP)."""
    J = choi_matrix(channel_map, d)
    herm_err = float(np.linalg.norm(J - J.conj().T))
    evals = np.linalg.eigvalsh(0.5 * (J + J.conj().T))
    min_eig = float(evals[0])
    # Partial trace over output subsystem: Tr_2(J)[i, j] = Tr(E(|i><j|))
    tr2 = np.einsum("iaja->ij", J.reshape(d, d, d, d))
    tp_err = float(np.linalg.norm(tr2 - np.eye(d, dtype=complex)))
    is_cp = bool(herm_err <= tol and min_eig >= -tol)
    is_tp = bool(tp_err <= tol)
    return dict(
        is_cp=is_cp,
        is_tp=is_tp,
        is_cptp=bool(is_cp and is_tp),
        min_eig=min_eig,
        tp_error=tp_err,
        herm_error=herm_err,
        choi=J,
    )


# ----------------------------------------------------------------------------- Noisy EWL quantum game
def _single_qubit_kraus(noise_type: str, p: float) -> list[np.ndarray]:
    if not (0.0 <= p <= 1.0):
        raise ValueError("noise strength p must lie in [0, 1]")
    I2 = np.eye(2, dtype=complex)
    X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=complex)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    if noise_type == "depolarizing":
        # Complete depolarization (rho -> I/2) at p = 1
        return [
            np.sqrt(1.0 - 0.75 * p) * I2,
            np.sqrt(0.25 * p) * X,
            np.sqrt(0.25 * p) * Y,
            np.sqrt(0.25 * p) * Z,
        ]
    if noise_type == "dephasing":
        # Phase-flip channel with probability p/2 (complete dephasing at p = 1)
        return [np.sqrt(1.0 - 0.5 * p) * I2, np.sqrt(0.5 * p) * Z]
    if noise_type == "amplitude_damping":
        return [
            np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - p)]], dtype=complex),
            np.array([[0.0, np.sqrt(p)], [0.0, 0.0]], dtype=complex),
        ]
    raise ValueError("noise_type must be 'depolarizing', 'dephasing', or 'amplitude_damping'")


def noisy_ewl_payoffs(
    gamma: float,
    sa: tuple[float, float],
    sb: tuple[float, float],
    noise_type: str = "depolarizing",
    p: float = 0.0,
    MA: np.ndarray = gq.PD_A,
    MB: np.ndarray = gq.PD_B,
) -> dict:
    """EWL quantum prisoner's dilemma payoffs under local single-qubit noise applied after players' moves.

    Integrates with ``axiom.games.games_quantum``:
        rho_f = J^dag (E_p (x) E_p)( (U_A (x) U_B) J |00><00| J^dag (U_A (x) U_B)^dag ) J.
    """
    J = gq.entangler_matrix(gamma)
    UA, UB = gq.U(*sa), gq.U(*sb)
    psi0 = np.zeros(4, dtype=complex)
    psi0[0] = 1.0
    psi_mid = np.kron(UA, UB) @ (J @ psi0)
    rho_mid = np.outer(psi_mid, psi_mid.conj())

    kraus = _single_qubit_kraus(noise_type, p)
    rho_noisy = np.zeros((4, 4), dtype=complex)
    for Ka in kraus:
        for Kb in kraus:
            K = np.kron(Ka, Kb)
            rho_noisy += K @ rho_mid @ K.conj().T

    rho_f = J.conj().T @ rho_noisy @ J
    probs = np.real(np.diag(rho_f))
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / probs.sum()
    pmat = probs.reshape(2, 2)
    return dict(
        payoff_A=float((pmat * MA).sum()),
        payoff_B=float((pmat * MB).sum()),
        probs=probs,
        rho_f=rho_f,
        purity=float(np.real(np.trace(rho_f @ rho_f))),
    )


# ----------------------------------------------------------------------------- Complex MPS utilities & TEBD
def mps_overlap(mps1: Sequence[np.ndarray], mps2: Sequence[np.ndarray]) -> complex:
    """Normalized inner product ``<mps1 | mps2> / (||mps1|| ||mps2||)`` (Loschmidt echo = ``|overlap|^2``)."""
    if len(mps1) != len(mps2) or len(mps1) == 0:
        raise ValueError("MPS lists must be non-empty and have the same length")

    def contract(a_list, b_list):
        E = np.ones((1, 1), dtype=complex)
        for a, b in zip(a_list, b_list):
            E = np.einsum("ab,asc,bsd->cd", E, a.conj(), b, optimize=True)
        return complex(E[0, 0])

    ov = contract(mps1, mps2)
    n1 = float(np.sqrt(max(0.0, np.real(contract(mps1, mps1)))))
    n2 = float(np.sqrt(max(0.0, np.real(contract(mps2, mps2)))))
    if n1 == 0.0 or n2 == 0.0:
        raise ValueError("zero-norm MPS in mps_overlap")
    return ov / (n1 * n2)


def mps_expect_local(mps: Sequence[np.ndarray], op: np.ndarray, site: int) -> complex:
    """Exact normalized expectation value ``<psi | op_site | psi> / <psi | psi>``."""
    n = len(mps)
    if not (0 <= site < n):
        raise ValueError(f"site must be in [0, {n - 1}]")
    op = np.asarray(op, dtype=complex)
    E = np.ones((1, 1), dtype=complex)
    N = np.ones((1, 1), dtype=complex)
    for k, a in enumerate(mps):
        if k == site:
            E = np.einsum("ab,asc,st,btd->cd", E, a.conj(), op, a, optimize=True)
        else:
            E = np.einsum("ab,asc,bsd->cd", E, a.conj(), a, optimize=True)
        N = np.einsum("ab,asc,bsd->cd", N, a.conj(), a, optimize=True)
    return complex(E[0, 0] / N[0, 0])


def mps_correlator(
    mps: Sequence[np.ndarray],
    op_i: np.ndarray,
    i: int,
    op_j: np.ndarray,
    j: int,
) -> complex:
    """Exact normalized two-point correlator ``<psi | op_i op_j | psi> / <psi | psi>``."""
    n = len(mps)
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"sites i, j must be in [0, {n - 1}]")
    op_i = np.asarray(op_i, dtype=complex)
    op_j = np.asarray(op_j, dtype=complex)
    E = np.ones((1, 1), dtype=complex)
    N = np.ones((1, 1), dtype=complex)
    for k, a in enumerate(mps):
        if k == i and k == j:
            o = op_i @ op_j
            E = np.einsum("ab,asc,st,btd->cd", E, a.conj(), o, a, optimize=True)
        elif k == i:
            E = np.einsum("ab,asc,st,btd->cd", E, a.conj(), op_i, a, optimize=True)
        elif k == j:
            E = np.einsum("ab,asc,st,btd->cd", E, a.conj(), op_j, a, optimize=True)
        else:
            E = np.einsum("ab,asc,bsd->cd", E, a.conj(), a, optimize=True)
        N = np.einsum("ab,asc,bsd->cd", N, a.conj(), a, optimize=True)
    return complex(E[0, 0] / N[0, 0])


def _mps_to_vidal(mps: Sequence[np.ndarray], cutoff: float = 1e-14) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Convert an open MPS ``A[i]`` into Vidal Gamma-Lambda canonical form ``(gammas, lams)``."""
    n = len(mps)
    A = [np.array(a, dtype=complex, copy=True) for a in mps]
    # Left-orthogonalize 0 .. n-2
    for i in range(n - 1):
        cl, d, cr = A[i].shape
        q, r = np.linalg.qr(A[i].reshape(cl * d, cr))
        k = q.shape[1]
        A[i] = q.reshape(cl, d, k)
        A[i + 1] = np.tensordot(r, A[i + 1], axes=(1, 0))
    nrm = np.linalg.norm(A[-1])
    if nrm == 0.0:
        raise ValueError("zero-norm initial MPS")
    A[-1] /= nrm

    # Sweep right-to-left via SVD to extract singular values on every bond
    lams: list[np.ndarray] = [np.ones(1, dtype=float) for _ in range(n + 1)]
    gammas: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    for i in range(n - 1, 0, -1):
        cl, d, cr = A[i].shape
        u, s, vt = np.linalg.svd(A[i].reshape(cl, d * cr), full_matrices=False)
        keep = max(1, int(np.sum(s > cutoff * s[0]))) if s[0] > 0 else 1
        u, s, vt = u[:, :keep], s[:keep], vt[:keep]
        s = s / np.linalg.norm(s)
        lams[i] = s
        inv_r = np.where(lams[i + 1] > cutoff, 1.0 / lams[i + 1], 0.0)
        gammas[i] = vt.reshape(keep, d, cr) * inv_r[None, None, :]
        A[i - 1] = np.tensordot(A[i - 1], u * s[None, :], axes=(2, 0))

    inv_r = np.where(lams[1] > cutoff, 1.0 / lams[1], 0.0)
    gammas[0] = A[0] * inv_r[None, None, :]
    return gammas, lams


def _vidal_to_mps(gammas: Sequence[np.ndarray], lams: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Convert Vidal form to right-canonical MPS tensors ``A[i]`` compatible with ``tnet_mps``."""
    A = [g * lams[i + 1][None, None, :] for i, g in enumerate(gammas)]
    A[0] = lams[0][:, None, None] * A[0]
    return A


def tebd_chain(
    n: int,
    bond_hams: np.ndarray | Sequence[np.ndarray],
    dt: float,
    n_steps: int,
    chi_max: int = 32,
    mode: str = "imag",
    order: int = 2,
    mps0: Sequence[np.ndarray] | None = None,
    local_dim: int = 2,
    cutoff: float = 1e-12,
) -> dict:
    """Complex-dtype Time-Evolving Block Decimation (TEBD) for general 1-D open spin chains.

    Supports both imaginary-time evolution (``mode="imag"``, ``exp(-H dt)`` with renormalization) and
    real-time unitary evolution (``mode="real"``, ``exp(-i H dt)``) using 2nd-order or 4th-order Suzuki-Trotter
    brick-wall decompositions.

    ``bond_hams`` is either a single ``(d^2, d^2)`` Hermitian matrix (uniform chain) or a sequence of ``n - 1``
    two-site Hermitian Hamiltonians (one per bond ``(i, i+1)``).
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    if dt <= 0 or n_steps < 1 or chi_max < 1:
        raise ValueError("dt, n_steps, and chi_max must be positive")
    if mode not in ("imag", "real"):
        raise ValueError("mode must be 'imag' or 'real'")
    if order not in (2, 4):
        raise ValueError("order must be 2 or 4")

    d = local_dim
    d2 = d * d
    if isinstance(bond_hams, np.ndarray) and bond_hams.ndim == 2:
        h_list = [np.asarray(bond_hams, dtype=complex)] * (n - 1)
    else:
        h_list = [np.asarray(h, dtype=complex) for h in bond_hams]
        if len(h_list) != n - 1:
            raise ValueError(f"expected {n - 1} bond Hamiltonians, got {len(h_list)}")
    for idx, hb in enumerate(h_list):
        if hb.shape != (d2, d2):
            raise ValueError(f"bond {idx} Hamiltonian has shape {hb.shape}, expected {(d2, d2)}")
        if not np.allclose(hb, hb.conj().T, atol=1e-12):
            raise ValueError(f"bond {idx} Hamiltonian must be Hermitian")

    if mps0 is None:
        # Default initial state: product state |+>^n (superposition with nonzero overlap on both Z sectors)
        plus = np.ones(d, dtype=complex) / np.sqrt(d)
        mps_init = [plus.reshape(1, d, 1).copy() for _ in range(n)]
    else:
        if len(mps0) != n:
            raise ValueError(f"mps0 must have length {n}, got {len(mps0)}")
        mps_init = mps0

    gammas, lams = _mps_to_vidal(mps_init)
    pref = -1.0 if mode == "imag" else -1j
    even_bonds = list(range(0, n - 1, 2))
    odd_bonds = list(range(1, n - 1, 2))

    # Cache matrix exponentials by step factor alpha
    gate_cache: dict[float, list[np.ndarray]] = {}

    def get_gates(alpha: float) -> list[np.ndarray]:
        key = round(alpha, 15)
        if key not in gate_cache:
            gate_cache[key] = [expm(pref * alpha * dt * hb).reshape(d, d, d, d) for hb in h_list]
        return gate_cache[key]

    trunc = np.zeros(n - 1, dtype=float)
    cum_log_norm = 0.0

    def apply_bond(i: int, gate: np.ndarray) -> None:
        nonlocal cum_log_norm
        ll, lc, lr = lams[i], lams[i + 1], lams[i + 2]
        g1, g2 = gammas[i], gammas[i + 1]
        cl, cr = g1.shape[0], g2.shape[2]
        # theta: (cl, d, d, cr)
        theta = np.einsum("a,asb,b,btc,c->astc", ll, g1, lc, g2, lr, optimize=True)
        # gate: (out1, out2, in1, in2)
        theta = np.einsum("ijst,astc->aijc", gate, theta, optimize=True)
        u, s, vt = np.linalg.svd(theta.reshape(cl * d, d * cr), full_matrices=False)
        total_s2 = float(np.sum(s * s))
        if total_s2 == 0.0:
            raise ValueError("encountered zero state during TEBD evolution")
        keep = min(chi_max, max(1, int(np.sum(s > cutoff * s[0]))))
        trunc[i] = float(np.sum(s[keep:] * s[keep:]) / total_s2)
        s = s[:keep]
        nrm = float(np.linalg.norm(s))
        cum_log_norm += float(np.log(nrm))
        s = s / nrm
        lams[i + 1] = s
        inv_l = np.where(ll > 1e-14, 1.0 / ll, 0.0)
        inv_r = np.where(lr > 1e-14, 1.0 / lr, 0.0)
        gammas[i] = u[:, :keep].reshape(cl, d, keep) * inv_l[:, None, None]
        gammas[i + 1] = vt[:keep, :].reshape(keep, d, cr) * inv_r[None, None, :]

    def step_order2(alpha: float) -> None:
        g_half = get_gates(0.5 * alpha)
        g_full = get_gates(alpha)
        for i in even_bonds:
            apply_bond(i, g_half[i])
        for i in odd_bonds:
            apply_bond(i, g_full[i])
        for i in even_bonds:
            apply_bond(i, g_half[i])

    if order == 2:
        trotter_factors = (1.0,)
    else:
        s4 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
        trotter_factors = (s4, s4, 1.0 - 4.0 * s4, s4, s4)

    for _ in range(n_steps):
        for alpha in trotter_factors:
            step_order2(alpha)

    mps_out = _vidal_to_mps(gammas, lams)
    entropies = []
    for i in range(1, n):
        p = lams[i] ** 2
        p = p[p > 1e-15]
        entropies.append(float(-(p * np.log(p)).sum()))

    return dict(
        mps=mps_out,
        lams=[lam.copy() for lam in lams[1:-1]],
        entropy=entropies,
        trunc_weight=trunc.tolist(),
        bond_dims=[int(a.shape[2]) for a in mps_out[:-1]],
        t_final=float(n_steps * dt),
        mode=mode,
        order=order,
        log_norm=cum_log_norm,
    )
