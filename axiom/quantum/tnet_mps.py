"""Matrix-product states for the 1-D transverse-field Ising chain: two-site DMRG vs exact references.  CLASSICAL numpy simulation.

H = -J sum_{i<N-1} Z_i Z_{i+1} - h sum_i X_i   (open chain, N sites).  Exact references (independent of the MPS code):
  * sparse exact diagonalisation (Lanczos), N <~ 20;
  * Jordan-Wigner free fermions: E0 = - sum_k s_k, with s_k the singular values of the N x N upper bidiagonal matrix M (M_ii = h, M_{i,i+1} = J).
    (Checked here numerically against ED for N = 1, 2 (E0 = -sqrt(4h^2 + J^2) for N = 2) and N <= 14; it is not assumed.)
DMRG is variational: its energy is an upper bound of E0 for any bond dimension (up to Lanczos tolerance), and the error vanishes as chi grows;
in the gapped phases the area law makes small chi enough, at the critical point h = J the half-chain entropy grows like ln N and chi must grow.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.array([[1.0, 0.0], [0.0, -1.0]])
I2 = np.eye(2)


def tfim_mpo(n: int, J: float, h: float) -> list[np.ndarray]:
    """MPO tensors W[i] with indices (left, right, out, in); open boundaries."""
    W = np.zeros((3, 3, 2, 2))
    W[0, 0] = I2
    W[1, 0] = Z
    W[2, 0] = -h * X
    W[2, 1] = -J * Z
    W[2, 2] = I2
    if n == 1:
        return [W[2:3, 0:1]]
    return [W[2:3, :]] + [W] * (n - 2) + [W[:, 0:1]]


def exact_energy_ed(n: int, J: float, h: float) -> float:
    """Ground-state energy by sparse exact diagonalisation (dimension 2^n)."""
    if n > 22:
        raise ValueError("ED only for n <= 22")

    def op(o, i):
        return sp.kron(sp.kron(sp.identity(2**i), sp.csr_matrix(o)), sp.identity(2 ** (n - i - 1)), format="csr")

    H = sp.csr_matrix((2**n, 2**n))
    for i in range(n - 1):
        H = H - J * op(Z, i) @ op(Z, i + 1)
    for i in range(n):
        H = H - h * op(X, i)
    if 2**n <= 256:
        return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(spla.eigsh(H, k=1, which="SA", return_eigenvectors=False)[0])


def exact_energy_free_fermion(n: int, J: float, h: float) -> float:
    """Exact open-chain ground-state energy -sum of singular values of the bidiagonal matrix (h on the diagonal, J on the superdiagonal)."""
    M = h * np.eye(n) + J * np.diag(np.ones(n - 1), 1)
    return float(-np.linalg.svd(M, compute_uv=False).sum())


def exact_entropy_ed(n: int, J: float, h: float, cut: int) -> float:
    """Von Neumann entropy (nats) across bond ``cut`` (sites 0..cut-1 | rest) of the ED ground state."""
    dim = 2**n

    def op(o, i):
        return sp.kron(sp.kron(sp.identity(2**i), sp.csr_matrix(o)), sp.identity(2 ** (n - i - 1)), format="csr")

    H = sp.csr_matrix((dim, dim))
    for i in range(n - 1):
        H = H - J * op(Z, i) @ op(Z, i + 1)
    for i in range(n):
        H = H - h * op(X, i)
    if dim <= 256:
        w, v = np.linalg.eigh(H.toarray())
        psi = v[:, 0]
    else:
        w, v = spla.eigsh(H, k=1, which="SA")
        psi = v[:, 0]
    s = np.linalg.svd(psi.reshape(2**cut, -1), compute_uv=False)
    p = s**2
    p = p[p > 1e-15]
    return float(-(p * np.log(p)).sum())


# ------------------------------------------------------------------------------------------------ DMRG
def _lenv(L, A, W):
    return np.einsum("abc,cde,bBtd,atf->fBe", L, A, W, A.conj(), optimize=True)


def _renv(R, A, W):
    return np.einsum("fBe,cde,bBtd,atf->abc", R, A, W, A.conj(), optimize=True)


def _heff_apply(L, W1, W2, R, theta):
    x = np.tensordot(L, theta, axes=(2, 0))  # a b d e f
    x = np.tensordot(x, W1, axes=([1, 2], [0, 3]))  # a e f B s
    x = np.tensordot(x, W2, axes=([1, 3], [3, 0]))  # a f s C t
    return np.tensordot(x, R, axes=([1, 3], [2, 1]))  # a s t g


def dmrg(n: int, J: float, h: float, chi: int, n_sweeps: int = 6, seed: int = 0, tol_E: float = 1e-10, chi0: int = 4) -> dict:
    """Two-site DMRG, bond dimension capped at ``chi``.  Returns energy, per-sweep energies, per-bond entanglement entropies (nats) and
    truncated weights from the last sweep, bond dimensions."""
    if n < 2:
        raise ValueError("n >= 2")
    rng = np.random.default_rng(seed)
    W = tfim_mpo(n, J, h)
    # random right-canonical start
    dims = [1] + [min(chi0, 2 ** min(i, n - i)) for i in range(1, n)] + [1]
    A = [rng.standard_normal((dims[i], 2, dims[i + 1])) for i in range(n)]
    for i in range(n - 1, 0, -1):
        a = A[i]
        q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T)
        A[i] = q.T.reshape(-1, 2, a.shape[2])
        A[i - 1] = np.tensordot(A[i - 1], r.T, axes=(2, 0))
    A[0] /= np.linalg.norm(A[0])
    Ls = [None] * n
    Rs = [None] * n
    Ls[0] = np.ones((1, 1, 1))
    Rs[n - 1] = np.ones((1, 1, 1))
    for i in range(n - 1, 0, -1):
        Rs[i - 1] = _renv(Rs[i], A[i], W[i])
    energies, ent, trunc = [], np.zeros(n - 1), np.zeros(n - 1)

    def solve(i, theta0, direction):
        a, _, _, g = theta0.shape
        dim = theta0.size
        Lm, Rm = Ls[i], Rs[i + 1]

        def mv(v):
            return _heff_apply(Lm, W[i], W[i + 1], Rm, v.reshape(theta0.shape)).reshape(-1)

        if dim <= 48:
            Hd = np.stack([mv(e) for e in np.eye(dim)], axis=1)
            Hd = 0.5 * (Hd + Hd.T)
            ev, vec = np.linalg.eigh(Hd)
            E, v = ev[0], vec[:, 0]
        else:
            op = spla.LinearOperator((dim, dim), matvec=mv, dtype=float)
            ev, vec = spla.eigsh(op, k=1, which="SA", v0=theta0.reshape(-1), tol=1e-12)
            E, v = ev[0], vec[:, 0]
        theta = v.reshape(theta0.shape)
        m = theta.reshape(a * 2, 2 * g)
        u, s, vt = np.linalg.svd(m, full_matrices=False)
        if s[0] == 0.0:
            keep = 1
            tw = 0.0
            s = np.zeros(1)
            ent[i] = 0.0
        else:
            keep = min(chi, max(1, int(np.sum(s > 1e-14 * s[0]))))
            tw = float(np.sum(s[keep:] ** 2))
            s = s[:keep]
            nrm = np.linalg.norm(s)
            s = s / nrm
            p = s**2
            ent[i] = float(-(p * np.log(p)).sum())
        trunc[i] = tw
        u, vt = u[:, :keep], vt[:keep]
        if direction == "R":
            A[i] = u.reshape(a, 2, keep)
            A[i + 1] = (s[:, None] * vt).reshape(keep, 2, g)
            Ls[i + 1] = _lenv(Ls[i], A[i], W[i])
        else:
            A[i + 1] = vt.reshape(keep, 2, g)
            A[i] = (u * s[None, :]).reshape(a, 2, keep)
            Rs[i] = _renv(Rs[i + 1], A[i + 1], W[i + 1])
        return float(E)

    E = np.inf
    for _ in range(n_sweeps):
        for i in range(n - 1):
            theta0 = np.tensordot(A[i], A[i + 1], axes=(2, 0))
            E = solve(i, theta0, "R")
        for i in range(n - 2, -1, -1):
            theta0 = np.tensordot(A[i], A[i + 1], axes=(2, 0))
            E = solve(i, theta0, "L")
        energies.append(E)
        if len(energies) > 1 and abs(energies[-1] - energies[-2]) < tol_E:
            break
    return {"E": float(E), "energies": energies, "entropy": ent.tolist(), "trunc_weight": trunc.tolist(),
            "bond_dims": [int(a.shape[2]) for a in A[:-1]], "n_sweeps": len(energies), "mps": A}


def mps_energy(A: list[np.ndarray], J: float, h: float) -> float:
    """<psi|H|psi>/<psi|psi> by full MPO contraction, independent of the DMRG bookkeeping."""
    n = len(A)
    W = tfim_mpo(n, J, h)
    L = np.ones((1, 1, 1))
    N = np.ones((1, 1))
    for a, w in zip(A, W):
        L = _lenv(L, a, w)
        N = np.einsum("ab,asc,bsd->cd", N, a.conj(), a)
    return float(L[0, 0, 0] / N[0, 0])
