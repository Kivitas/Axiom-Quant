"""Eisert-Wilkens-Lewenstein (EWL) quantum prisoner's dilemma, simulated classically with numpy.

Setup (two qubits, |0> = C, |1> = D):
    J(gamma) = exp(-i gamma/2 sigma_y (x) sigma_y)      so  J|00> = cos(g/2)|00> + i sin(g/2)|11>
    U(theta, phi) = [[e^{i phi} cos(theta/2), sin(theta/2)], [-sin(theta/2), e^{-i phi} cos(theta/2)]]
    psi_f = J^dagger (U_A (x) U_B) J |00>,   payoff_A = sum_ab P_ab(psi_f) * M_A[a,b]
with the PD payoffs M_A = [[3, 0], [5, 1]] (row = Alice's own action, M_B = M_A^T).  C = U(0,0) = I, D = U(pi, 0),  Q = U(0, pi/2).

What is and is not "quantum" here (see also the report): the whole object is a NORMAL-FORM GAME whose pure strategies are the points
(theta, phi) and whose payoff function is the smooth map (s_A, s_B) -> sum_ab P_ab M_ab computed above.  J is a fixed, publicly known
operator, so the construction re-parametrises a classical game with an enlarged strategy space (a continuum containing the classical
2x2 game as the corners C, D at gamma = 0).  No quantum speed-up is involved (the simulation is a 4x4 matrix product), and results
depend on the choice of the strategy set: with the full SU(2) the Q (x) Q equilibrium disappears (checked numerically in the benchmark).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

PD_A = np.array([[3.0, 0.0], [5.0, 1.0]])
PD_B = PD_A.T
SY = np.array([[0, -1j], [1j, 0]])
GAMMA_MAX = np.pi / 2


def U(theta: float, phi: float) -> np.ndarray:
    """EWL two-parameter unitary, theta in [0, pi], phi in [0, pi/2] (or any reals)."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[np.exp(1j * phi) * c, s], [-s, np.exp(-1j * phi) * c]])


def entangler_matrix(gamma: float) -> np.ndarray:
    """4x4 J via scipy.linalg.expm (the 'direct unitary simulation')."""
    return expm(-0.5j * gamma * np.kron(SY, SY))


def final_state_direct(gamma: float, sa: tuple[float, float], sb: tuple[float, float]) -> np.ndarray:
    """psi_f from explicit 4x4 matrices (kron, expm)."""
    J = entangler_matrix(gamma)
    psi0 = np.zeros(4, complex)
    psi0[0] = 1.0
    return J.conj().T @ np.kron(U(*sa), U(*sb)) @ J @ psi0


def final_state_closed(gamma: float, sa: tuple[float, float], sb: tuple[float, float]) -> np.ndarray:
    """psi_f computed WITHOUT expm / kron: analytic J (cos/sin form on the |00>,|11> and |01>,|10> blocks) applied as 2-qubit tensor
    contractions.  Independent code path from ``final_state_direct`` (used to cross-check)."""
    c, s = np.cos(gamma / 2), np.sin(gamma / 2)

    def Jmul(psi: np.ndarray, sign: int) -> np.ndarray:
        # J = cos(g/2) I - i sin(g/2) (sy (x) sy);  (sy (x) sy): |00> -> -|11>, |11> -> -|00>, |01> -> |10>, |10> -> |01>
        t = psi.reshape(2, 2)
        flip = np.empty((2, 2), complex)
        flip[1, 1], flip[0, 0], flip[1, 0], flip[0, 1] = -t[0, 0], -t[1, 1], t[0, 1], t[1, 0]
        return (c * t - sign * 1j * s * flip).reshape(4)

    psi = np.zeros(4, complex)
    psi[0] = 1.0
    psi = Jmul(psi, +1)
    t = psi.reshape(2, 2)
    t = np.einsum("ia,jb,ab->ij", U(*sa), U(*sb), t)
    return Jmul(t.reshape(4), -1)


def outcome_probs(gamma: float, sa: tuple[float, float], sb: tuple[float, float]) -> np.ndarray:
    psi = final_state_direct(gamma, sa, sb)
    return np.abs(psi) ** 2


def payoffs(gamma: float, sa: tuple[float, float], sb: tuple[float, float],
            MA: np.ndarray = PD_A, MB: np.ndarray = PD_B) -> tuple[float, float]:
    p = outcome_probs(gamma, sa, sb).reshape(2, 2)
    return float((p * MA).sum()), float((p * MB).sum())


C_ = (0.0, 0.0)
D_ = (np.pi, 0.0)
Q_ = (0.0, np.pi / 2)


def best_deviation_gain(gamma: float, s_fixed: tuple[float, float], n_theta: int = 61, n_phi: int = 61, player: str = "A",
                        phi_max: float = np.pi / 2) -> tuple[float, tuple[float, float]]:
    """max over the grid theta in [0,pi], phi in [0,phi_max] of the deviating player's payoff, against ``s_fixed`` played by the other.
    Returns (best payoff, argmax strategy).  Grid is a lower bound on the true supremum (refined in the benchmark by local optimisation)."""
    th, ph = np.meshgrid(np.linspace(0, np.pi, n_theta), np.linspace(0, phi_max, n_phi), indexing="ij")
    ca, sA = np.cos(th / 2), np.sin(th / 2)
    (tf, pf) = s_fixed
    cb, sB = np.cos(tf / 2), np.sin(tf / 2)
    g = gamma
    # amplitudes with the deviating player in the "A" slot (swap roles by symmetry of the game when player == "B")
    if player == "B":
        ca, sA, cb, sB, pa_, pb_ = cb, sB, np.cos(th / 2), np.sin(th / 2), pf, ph
    else:
        pa_, pb_ = ph, pf
    P = pa_ + pb_
    psi = np.stack([
        ca * cb * (np.cos(P) + 1j * np.cos(g) * np.sin(P)),
        -ca * sB * (np.cos(pa_) + 1j * np.cos(g) * np.sin(pa_)) + np.sin(g) * sA * cb * np.sin(pb_),
        -sA * cb * (np.cos(pb_) + 1j * np.cos(g) * np.sin(pb_)) + np.sin(g) * ca * sB * np.sin(pa_),
        sA * sB + np.sin(g) * ca * cb * np.sin(P),
    ])
    prob = np.abs(psi) ** 2
    M = PD_A.reshape(4) if player == "A" else PD_B.reshape(4)
    pay = np.tensordot(M, prob, axes=(0, 0))
    k = np.unravel_index(int(np.argmax(pay)), pay.shape)
    return float(pay[k]), (float(th[k]), float(ph[k]))


def su2_from_params(a: float, b: float, c: float) -> np.ndarray:
    """General SU(2) element exp(i a sz) exp(i b sy) exp(i c sz) (Euler angles) for the unrestricted-strategy check."""
    sz = np.diag([1.0, -1.0]).astype(complex)
    sy = np.array([[0, -1j], [1j, 0]])
    return expm(1j * a * sz) @ expm(1j * b * sy) @ expm(1j * c * sz)


def payoff_unitary(gamma: float, UA: np.ndarray, UB: np.ndarray, MA: np.ndarray = PD_A) -> float:
    J = entangler_matrix(gamma)
    psi0 = np.zeros(4, complex)
    psi0[0] = 1.0
    psi = J.conj().T @ np.kron(UA, UB) @ J @ psi0
    return float((np.abs(psi).reshape(2, 2) ** 2 * MA).sum())


def amplitudes_analytic(gamma: float, sa: tuple[float, float], sb: tuple[float, float]) -> np.ndarray:
    """Amplitudes in the basis (CC, CD, DC, DD), obtained symbolically with sympy (derivation checked numerically in the tests):
    with ca=cos(ta/2), sa=sin(ta/2), cb, sb likewise and Phi = phi_A + phi_B:
      psi_CC = ca cb [cos Phi + i cos(g) sin Phi]
      psi_CD = -cA sB [cos phiA + i cos(g) sin phiA] + sin(g) sA cB sin phiB
      psi_DC = -sA cB [cos phiB + i cos(g) sin phiB] + sin(g) cA sB sin phiA
      psi_DD = sA sB + sin(g) ca cb sin Phi
    (these are the EWL expressions in this parametrisation; the symbolic result, not memory, is the source)."""
    (ta, pa), (tb, pb) = sa, sb
    ca, sA, cb, sB = np.cos(ta / 2), np.sin(ta / 2), np.cos(tb / 2), np.sin(tb / 2)
    P = pa + pb
    g = gamma
    return np.array([
        ca * cb * (np.cos(P) + 1j * np.cos(g) * np.sin(P)),
        -ca * sB * (np.cos(pa) + 1j * np.cos(g) * np.sin(pa)) + np.sin(g) * sA * cb * np.sin(pb),
        -sA * cb * (np.cos(pb) + 1j * np.cos(g) * np.sin(pb)) + np.sin(g) * ca * sB * np.sin(pa),
        sA * sB + np.sin(g) * ca * cb * np.sin(P),
    ])
