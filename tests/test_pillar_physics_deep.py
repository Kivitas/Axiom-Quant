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
