"""Deep tests for nonequilibrium Langevin, spin glasses, quantum open systems, and math/OT additions."""
from __future__ import annotations

import numpy as np
import pytest

from axiom.geometry import spd_ot
from axiom.quantum import open_and_ite as oi
from axiom.rmt import spectral
from axiom.statphys import critical_and_spinglass as cs
from axiom.statphys import noneq_langevin as nl


def test_baoab_equipartition_harmonic_oscillator():
    # Harmonic oscillator U(q) = 0.5 * q^2 -> <q^2> = 1/beta, <p^2> = mass/beta
    grad_U = lambda q: q
    rng = np.random.default_rng(42)
    out = nl.baoab_simulate(
        grad_U,
        q0=0.0,
        p0=0.0,
        dt=0.05,
        n_steps=4000,
        gamma=1.0,
        beta=1.0,
        mass=1.0,
        rng=rng,
    )
    q = np.asarray(out["q"])[500:]
    p = np.asarray(out["p"])[500:]
    assert np.mean(q**2) == pytest.approx(1.0, abs=0.25)
    assert np.mean(p**2) == pytest.approx(1.0, abs=0.25)


def test_eyring_kramers_rate_exponential_barrier():
    rate = nl.eyring_kramers_rate(
        U_well=0.0,
        U_saddle=4.0,
        d2U_well=2.0,
        d2U_saddle=-1.5,
        D=1.0,
        gamma=1.0,
        mass=1.0,
    )
    rate_hi = nl.eyring_kramers_rate(
        U_well=0.0,
        U_saddle=6.0,
        d2U_well=2.0,
        d2U_saddle=-1.5,
        D=1.0,
        gamma=1.0,
        mass=1.0,
    )
    assert rate > 0.0 and np.isfinite(rate)
    assert rate_hi < rate * 0.2


def test_wolff_cluster_and_sk_rs_tap():
    rng = np.random.default_rng(7)
    L = 8
    spins = rng.choice([-1, 1], size=(L, L))
    Tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
    out = cs.wolff_sweep(spins, T=Tc, rng=rng, J=1.0, n_flips=10)
    assert out["mean_cluster_size"] >= 1.0
    assert out["chi_est"] > 0.0
    assert set(np.unique(spins)).issubset({-1, 1})

    rs = cs.sk_rs_solve(T=1.5, J=1.0, h=0.0)
    # Paramagnetic phase above T_c = J = 1: q = 0
    assert rs["q"] == pytest.approx(0.0, abs=1e-4)

    n = 6
    J_mat = rng.standard_normal((n, n)) / np.sqrt(n)
    J_mat = np.triu(J_mat, 1)
    J_mat = J_mat + J_mat.T
    tap = cs.sk_tap_solve(J_mat, T=1.2)
    assert tap["m"].shape == (n,) and np.all(np.isfinite(tap["m"]))


def test_quantum_choi_cptp_and_lindblad_evolution():
    # Amplitude damping channel is CPTP
    gamma = 0.2
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)

    def amp_damp(rho: np.ndarray) -> np.ndarray:
        return K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T

    C = oi.choi_matrix(amp_damp, d=2)
    assert C.shape == (4, 4)
    ok = oi.check_cptp(amp_damp, d=2)
    assert ok["is_cptp"] is True

    # Evolving |1><1| under decay decreases excited-state population and preserves trace
    sz = np.diag([1.0, -1.0]).astype(complex)
    sm = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    rho0 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    out = oi.evolve_lindblad(rho0, 0.5 * sz, [0.5 * sm], ts=1.0)
    rho_t = out["rhos"][-1]
    assert np.trace(rho_t).real == pytest.approx(1.0, abs=1e-8)
    assert np.all(np.asarray(out["min_eigs"]) >= -1e-10)
    assert rho_t[1, 1].real < 1.0


def test_spd_frechet_mean_and_unbalanced_sinkhorn():
    rng = np.random.default_rng(11)
    mats = []
    for _ in range(4):
        A = rng.standard_normal((3, 3))
        mats.append(A @ A.T + 3.0 * np.eye(3))
    mean_p = spd_ot.spd_frechet_mean(mats, metric="airm")
    assert np.allclose(mean_p, mean_p.T, atol=1e-10)
    assert np.linalg.eigvalsh(mean_p).min() > 0

    a = np.array([0.4, 0.6])
    b = np.array([0.5, 0.5])
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    ub = spd_ot.sinkhorn_unbalanced(a, b, C, eps=0.2, tau1=1.0, tau2=1.0)
    P = ub["plan"] if "plan" in ub else ub["P"]
    assert np.all(P >= 0) and np.all(np.isfinite(P))


def test_free_additive_convolution_semicircle():
    # Sum of two free standard semicircles (R(w) = w) has R(w) = 2w -> variance 2, density on [-2*sqrt(2), 2*sqrt(2)]
    r_sc = lambda w: w
    x_grid = np.linspace(-3.0, 3.0, 121)
    density = spectral.free_add_conv(r_sc, r_sc, x_grid=x_grid, eta=1e-2)
    assert np.all(np.isfinite(density))
    assert np.all(density >= -1e-6)
    area = float(np.trapezoid(density, x_grid))
    assert area == pytest.approx(1.0, abs=0.05)


def test_symplectic_integrators_and_mfpt():
    # Harmonic oscillator H = 0.5*(p^2 + q^2)
    grad_U = lambda q: q
    sv = nl.stormer_verlet(grad_U, q0=1.0, p0=0.0, dt=0.2, n_steps=100)
    rf = nl.ruth_forest_4(grad_U, q0=1.0, p0=0.0, dt=0.2, n_steps=100)
    e0 = 0.5
    e_sv = 0.5 * (np.asarray(sv["q"]) ** 2 + np.asarray(sv["p"]) ** 2)
    e_rf = 0.5 * (np.asarray(rf["q"]) ** 2 + np.asarray(rf["p"]) ** 2)
    # 4th-order Forest-Ruth preserves energy much better than 2nd-order Verlet
    assert np.max(np.abs(e_rf - e0)) < 0.05 * np.max(np.abs(e_sv - e0))

    # 1-D MFPT in double-well potential is strictly positive and decreases toward absorbing boundary
    mfpt = nl.mfpt_ode_1d(lambda x: 2.0 * (x**2 - 1.0) ** 2, x_min=-1.5, x_max=0.0, n=120, D=0.5, absorb="right")
    tau = np.asarray(mfpt["tau"])
    assert np.all(np.isfinite(tau)) and tau[0] > tau[-1] > 0.0


def test_sk_parallel_tempering_noisy_ewl_and_tebd():
    rng = np.random.default_rng(23)
    n = 6
    J_mat = rng.standard_normal((n, n)) / np.sqrt(n)
    J_mat = np.triu(J_mat, 1)
    J_mat = J_mat + J_mat.T
    pt = cs.sk_parallel_tempering(J_mat, temps=np.array([0.8, 1.2, 1.8]), n_therm=50, n_meas=100, rng=rng)
    assert np.all(np.isfinite(pt["e"]))

    # Zero-noise EWL with maximal entanglement gamma=pi/2 matches quantum equilibrium (3, 3) for (Q, Q)
    Q = (0.0, 0.5 * np.pi)
    ewl_clean = oi.noisy_ewl_payoffs(0.5 * np.pi, Q, Q, noise_type="depolarizing", p=0.0)
    ewl_noisy = oi.noisy_ewl_payoffs(0.5 * np.pi, Q, Q, noise_type="depolarizing", p=0.5)
    assert ewl_clean["payoff_A"] == pytest.approx(3.0, abs=1e-8)
    assert ewl_noisy["payoff_A"] < ewl_clean["payoff_A"]

    # 2-site TFIM imaginary-time TEBD drives energy down toward ground state -sqrt(2)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    sz = np.diag([1.0, -1.0]).astype(complex)
    I2 = np.eye(2, dtype=complex)
    H_bond = -np.kron(sz, sz) - 0.5 * (np.kron(sx, I2) + np.kron(I2, sx))
    tebd = oi.tebd_chain(n=2, bond_hams=[H_bond], dt=0.05, n_steps=40, chi_max=8, mode="imag", order=2)
    # Contract 2-site MPS into dense statevector psi of shape (4,)
    psi = np.einsum("aib,bjc->ij", tebd["mps"][0], tebd["mps"][1]).reshape(-1)
    psi /= np.linalg.norm(psi)
    e_final = float(np.real(np.vdot(psi, H_bond @ psi)))
    assert e_final < -1.0


def test_spd_curvature_transport_gw_and_spiked_shrink():
    rng = np.random.default_rng(29)
    A = rng.standard_normal((3, 3))
    P = A @ A.T + 3.0 * np.eye(3)
    B = rng.standard_normal((3, 3))
    Q = B @ B.T + 3.0 * np.eye(3)
    X = rng.standard_normal((3, 3)); X = 0.5 * (X + X.T)
    Y = rng.standard_normal((3, 3)); Y = 0.5 * (Y + Y.T)
    curv = spd_ot.spd_sectional_curvature(P, X, Y, metric="airm")
    assert curv < 0.0

    # AIRM parallel transport preserves inner product norm
    V_t = spd_ot.spd_parallel_transport(P, Q, X, metric="airm")
    n_p = float(np.trace(np.linalg.solve(P, X) @ np.linalg.solve(P, X)))
    n_q = float(np.trace(np.linalg.solve(Q, V_t) @ np.linalg.solve(Q, V_t)))
    assert n_q == pytest.approx(n_p, rel=1e-6)

    # Gromov-Wasserstein between identical metric spaces vanishes with symmetry-breaking init
    Cx = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    gw = spd_ot.gromov_wasserstein(Cx, Cx, eps=0.05, max_iter=50, P0=np.eye(3) / 3.0)
    assert gw["gw_dist"] == pytest.approx(0.0, abs=1e-4)

    # Spiked shrinkage returns PSD symmetric matrix
    X_data = rng.standard_normal((300, 12))
    C = np.corrcoef(X_data, rowvar=False)
    Cs = spectral.spiked_shrink(C, T=300)
    assert np.allclose(Cs, Cs.T, atol=1e-10)
    assert np.linalg.eigvalsh(Cs).min() > 0


def test_jump_diffusion_and_bates_bs_limits():
    from axiom.pricing import bs
    from axiom.stochastic import jumps_and_svj as js

    S, K, r, q, T, sigma = 100.0, 100.0, 0.05, 0.02, 1.0, 0.2
    c_bs = bs.call(S, K, r, sigma, T, q=q)

    # Zero jump intensity reduces Merton, Kou, and Bates (xi=0) to Black-Scholes
    mp = js.MertonParams(sigma=sigma, lam=0.0, mu_j=0.0, sigma_j=0.1)
    assert js.merton_call(S, K, r, T, mp, q=q) == pytest.approx(c_bs, abs=1e-8)

    kp = js.KouParams(sigma=sigma, lam=0.0, p_up=0.4, eta1=10.0, eta2=5.0)
    assert js.kou_call_cos(S, K, r, T, kp, q=q) == pytest.approx(c_bs, abs=1e-6)

    bp = js.BatesParams(kappa=2.0, theta=sigma**2, xi=1e-4, rho=0.0, v0=sigma**2, lam=0.0, mu_j=0.0, sigma_j=0.1)
    assert js.bates_call(S, K, r, T, bp, q=q) == pytest.approx(c_bs, abs=1e-4)
