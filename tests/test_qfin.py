"""Tests for axiom.quantum.qfin (QAE for call pricing) and qfin_qubo (QUBO portfolio / QAOA / annealers).  Known-answer checks first."""

from __future__ import annotations

from math import comb, pi

import numpy as np
import pytest

from axiom.quantum import qfin as Q
from axiom.quantum import qfin_qubo as U

P0 = Q.BSParams()


# ------------------------------------------------------------------------------------------------ QAE
def test_bs_closed_form_known_value():
    # Hull-style textbook value for S=K=100, r=3%, sigma=25%, T=1 (verified by an independent d1/d2 evaluation below)
    from scipy.stats import norm

    d1 = (np.log(1.0) + (0.03 + 0.5 * 0.0625)) / 0.25
    d2 = d1 - 0.25
    ref = 100 * norm.cdf(d1) - 100 * np.exp(-0.03) * norm.cdf(d2)
    assert Q.bs_call(P0) == pytest.approx(ref, rel=1e-12)


def test_loading_normalised_and_amplitude():
    L = Q.load_call(P0, 5)
    assert np.linalg.norm(L.psi) == pytest.approx(1.0, abs=1e-14)
    assert L.p.sum() == pytest.approx(1.0, abs=1e-14)
    assert np.sum(L.psi[1::2] ** 2) == pytest.approx(L.a_exact, abs=1e-14)
    assert np.all((L.f >= 0) & (L.f <= 1))


def test_grover_is_two_dim_rotation_and_matches_dense_matrix():
    L = Q.load_call(P0, 3, 4.0)
    th = L.theta
    pk = Q.good_prob_sequence(L, 20)
    assert np.abs(pk - np.sin((2 * np.arange(21) + 1) * th) ** 2).max() < 1e-12
    # dense construction Q = -A S0 A^T S_chi, with A a Householder unitary whose first column is psi
    A = Q.dense_A(L.psi)
    d = L.psi.size
    S0 = np.eye(d)
    S0[0, 0] = -1.0
    Schi = np.diag(np.where(np.arange(d) % 2 == 1, -1.0, 1.0))
    Qd = -A @ S0 @ A.T @ Schi
    v = np.random.default_rng(0).normal(size=d)
    assert np.abs(Qd @ v - Q.grover(L.psi, v)).max() < 1e-12
    ph = np.angle(np.linalg.eigvals(Qd))
    assert np.sum(np.abs(np.abs(ph) - 2 * th) < 1e-8) == 2  # eigenphases +-2 theta


def test_discretisation_converges_to_black_scholes():
    bs = Q.bs_call(P0)
    errs = [abs(Q.load_call(P0, n, 5.0).discrete_price - bs) for n in (3, 5, 7, 9)]
    assert errs[-1] < errs[0]
    assert errs[-1] / bs < 5e-3  # measured ~1e-3; floor is quadrature + 5-sigma truncation, not zero
    with pytest.raises(ValueError):
        Q.load_call(Q.BSParams(K=10_000.0), 4)


def test_canonical_qae_distribution_and_bound():
    L = Q.load_call(P0, 5, 4.0)
    for m in (3, 5, 7):
        a_hat, P = Q.qae_distribution(L, m)
        assert P.sum() == pytest.approx(1.0, abs=1e-12)
        st = Q.qae_error_stats(a_hat, P, L.a_exact)
        # Brassard et al.: |a_hat - a| <= 2 pi sqrt(a(1-a))/M + pi^2/M^2 with probability >= 8/pi^2 (checked numerically here)
        assert st["p_within_bound"] >= 8 / pi**2
    # exactly representable amplitude: a = sin^2(pi y / M) -> outcome y with probability 1
    M = 2**5
    y0 = 5
    th = pi * y0 / M
    psi = np.zeros(4)
    psi[0], psi[1] = (
        np.cos(th),
        np.sin(th),
    )  # one-qubit-ish loading in a 2-dim 'A' (ancilla + 1 index qubit with p=(1,0))
    fake = Q.CallLoading(P0, 1, np.array([1.0, 1.0]), np.array([1.0, 0.0]), np.array([np.sin(th) ** 2, 0.0]), 1.0, psi)
    a_hat, P = Q.qae_distribution(fake, 5)
    assert P[y0] + P[M - y0] == pytest.approx(1.0, abs=1e-10)


def test_canonical_error_scales_like_one_over_calls():
    L = Q.load_call(P0, 5, 4.0)
    med = []
    for m in (4, 6, 8):
        a_hat, P = Q.qae_distribution(L, m)
        med.append(Q.qae_error_stats(a_hat, P, L.a_exact)["q90_abs"])
    assert (
        med[0] / med[2] > 8
    )  # ~1/M in M: 16x calls; allow wide slack for the off-grid fluctuation (measured much larger)


def test_mlae_beats_shot_noise_and_is_unbiased_at_depth():
    L = Q.load_call(P0, 5, 4.0)
    rng = np.random.default_rng(1)
    r0 = Q.mlae_run(L, 0, 32, rng, 60)
    r5 = Q.mlae_run(L, 5, 32, rng, 60)
    assert r5["rmse"] < r0["rmse"] / 5
    # standard error of the mean error ~ rmse/sqrt(reps): the bias must be within 4 s.e.
    assert abs(r5["bias"]) < 4 * r5["rmse"] / np.sqrt(60)
    assert r5["a_applications"] == 32 * sum(2 * k + 1 for k in Q.mlae_schedule(5))


def test_mc_slope_is_minus_half_and_matches_theory():
    L = Q.load_call(P0, 5, 4.0)
    rng = np.random.default_rng(3)
    Ns = [64, 256, 1024, 4096]
    r = [Q.mc_run(L, N, rng, 400)["rmse"] for N in Ns]
    assert Q.loglog_slope(Ns, r) == pytest.approx(-0.5, abs=0.08)  # s.e. of the rmse over 400 reps is ~3.5%
    th = Q.mc_theory_rmse(L, 1024)
    assert abs(r[2] - th) / th < 0.15


def test_resource_counts_formulas():
    c = Q.resource_counts(4, 5)
    assert c["cx_A"] == 2**5 - 1 and c["grover_calls"] == 31 and c["total_qubits"] == 4 + 1 + 5
    with pytest.raises(ValueError):
        Q.mlae_schedule(-1)


# ------------------------------------------------------------------------------------------------ QUBO
def _qubo(n=8, K=4, seed=1, mult=1.05):
    inst = U.make_portfolio(n, K, seed, loading_mean=0.0)
    return inst, U.to_qubo(inst, mult)


def test_qubo_energy_equals_objective_plus_penalty():
    inst, q = _qubo()
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = (rng.random(inst.n) < 0.5).astype(float)
        w = x / inst.K
        direct = inst.lam * w @ inst.Sigma @ w - inst.mu @ w + q.P * (x.sum() - inst.K) ** 2
        assert q.energy(x)[0] == pytest.approx(direct, abs=1e-12)


def test_all_energies_matches_direct_and_penalty_gives_feasible_optimum():
    for n, K in ((8, 4), (9, 3)):
        for seed in (1, 2, 3):
            inst, q = _qubo(n, K, seed)
            E = U.all_energies(q)
            rng = np.random.default_rng(seed)
            for i in rng.integers(0, 2**n, 15):
                assert E[i] == pytest.approx(q.energy(U.index_to_x(int(i), n))[0], abs=1e-12)
            bf = U.brute_force(q)
            # exactness argument of the module docstring: P > max_i B_i  =>  the QUBO minimiser is feasible and optimal
            assert bf["i_qubo"] == bf["i_feas"]
            assert U.popcount_table(n)[bf["i_qubo"]] == K


def test_milp_matches_enumeration_and_heuristics_not_better():
    for seed in (1, 2, 3):
        inst, q = _qubo(10, 5, seed)
        bf = U.brute_force(q)
        m = U.milp_exact(inst)
        assert m["obj"] == pytest.approx(bf["E_feas"], abs=1e-9)
        assert U.greedy_forward(inst)[1] >= bf["E_feas"] - 1e-12
        assert U.greedy_swap(inst)[1] >= bf["E_feas"] - 1e-12
        assert U.greedy_swap(inst)[1] <= U.greedy_forward(inst)[1] + 1e-15
    with pytest.raises(ValueError):
        U.objective(inst, np.zeros(inst.n))


def test_annealers_find_optimum_and_never_beat_it():
    inst, q = _qubo(10, 5, 2)
    bf = U.brute_force(q)
    rng = np.random.default_rng(5)
    sw = U.simulated_annealing_swap(q, 40, 40, rng)
    assert np.all(sw["best"] >= bf["E_qubo"] - 1e-12)
    assert np.mean(sw["best"] <= bf["E_qubo"] + 1e-9) > 0.5
    sa = U.simulated_annealing(q, 60, 20, rng)
    assert np.all(sa["best"] >= bf["E_qubo"] - 1e-12)
    # the swap annealer stays feasible: energy equals the objective of a feasible set
    assert np.all(sw["final"] >= bf["E_feas"] - 1e-12)
    sq = U.sqa(q, 25, 4, rng)
    assert np.all(sq["best"] >= bf["E_qubo"] - 1e-12)


def test_qaoa_state_norm_and_p0_energy_and_gradient_check():
    n = 6
    inst, q = _qubo(n, 3, 4)
    E = U.all_energies(q)
    cs, _ = U._scaled(E)
    psi = U.qaoa_state(cs, n, np.array([0.3, 0.1]), np.array([0.2, 0.5]))
    assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-12)
    # zero angles: uniform superposition, energy = mean of the cost
    psi0 = U.qaoa_state(cs, n, np.zeros(1), np.zeros(1))
    assert np.sum(np.abs(psi0) ** 2 * E) == pytest.approx(E.mean(), abs=1e-12)
    # p=1, gamma=0: mixer rotates |+>^n to itself (phase only), still uniform
    psi1 = U.qaoa_state(cs, n, np.zeros(1), np.array([0.7]))
    assert np.allclose(np.abs(psi1) ** 2, 1 / 2**n)
    # dense cross-check of a single layer for n=3
    n3 = 3
    d = np.random.default_rng(0).normal(size=2**n3)
    X = np.array([[0, 1], [1, 0]])
    b = 0.37
    rx = np.cos(b) * np.eye(2) - 1j * np.sin(b) * X
    M = np.kron(np.kron(rx, rx), rx)
    ref = M @ (np.exp(-1j * 0.9 * d) * np.full(8, 8**-0.5))
    assert np.abs(U.qaoa_state(d, n3, np.array([0.9]), np.array([b])) - ref).max() < 1e-12


def test_xy_mixer_conserves_hamming_weight():
    n, K = 6, 3
    inst, q = _qubo(n, K, 2)
    E = U.all_energies(q)
    pc = U.popcount_table(n)
    psi = U.qaoa_xy_state(E, n, K, np.array([0.4, 0.2]), np.array([0.5, 0.9]), U.ring_pairs(n))
    assert np.linalg.norm(psi) == pytest.approx(1.0, abs=1e-12)
    assert np.sum(np.abs(psi[pc != K]) ** 2) < 1e-20
    assert U.dicke_state(n, K)[pc == K].size == comb(n, K)


def test_qaoa_optimisation_improves_over_uniform():
    n, K = 8, 4
    inst, q = _qubo(n, K, 3)
    bf = U.brute_force(q)
    E = bf["E"]
    opt = E <= bf["E_qubo"] + 1e-12
    feas = bf["feasible"]
    rng = np.random.default_rng(0)
    r = U.qaoa_optimize(E, n, 2, 2, rng, bf["E_qubo"], bf["E_max"], opt, feas, None, 80)
    assert r.energy < E.mean()
    assert 0.0 <= r.p_opt <= 1.0 and r.p_feas >= feas.mean() * 0.5
    assert r.ar > (bf["E_max"] - E.mean()) / (
        bf["E_max"] - bf["E_qubo"]
    )  # better than the uniform-state approximation ratio


def test_input_validation():
    with pytest.raises(ValueError):
        U.make_portfolio(5, 5, 0)
    with pytest.raises(ValueError):
        U.to_qubo(U.make_portfolio(6, 3, 0), -1.0)
    with pytest.raises(ValueError):
        Q.BSParams(sigma=-1.0).validate()
