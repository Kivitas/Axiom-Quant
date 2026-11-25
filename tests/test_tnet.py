import numpy as np
import pytest

from axiom.quantum import tnet as T
from axiom.quantum import tnet_mps as M
from axiom.quantum import tnet_pde as P


def _lowrank_tensor(shape, rank, seed):
    rng = np.random.default_rng(seed)
    cores = [
        rng.standard_normal((1 if k == 0 else rank, n, 1 if k == len(shape) - 1 else rank)) for k, n in enumerate(shape)
    ]
    return cores, T.tt_full(cores)


# ------------------------------------------------------------------------------------------------ TT-SVD and arithmetic
def test_tt_svd_recovers_exact_low_rank():
    _, A = _lowrank_tensor((5, 6, 7, 5), 3, 0)
    cores, info = T.tt_svd(A, eps=1e-12)
    assert max(T.tt_ranks(cores)) == 3
    assert np.linalg.norm(T.tt_full(cores) - A) / np.linalg.norm(A) < 1e-12


def test_tt_svd_error_bound_holds_for_every_truncation():
    x = np.linspace(-1, 1, 12)
    A = np.maximum(sum(np.meshgrid(*[x] * 4, indexing="ij")) - 0.2, 0.0)  # kinked, not exactly low rank
    for r in (1, 2, 3, 5, 8):
        cores, info = T.tt_svd(A, max_rank=r)
        err = np.linalg.norm(T.tt_full(cores) - A) / np.linalg.norm(A)
        assert err <= info["err_bound"] * (1 + 1e-9) + 1e-14  # Oseledets 2011 quasi-optimality bound
        assert max(T.tt_ranks(cores)) <= r
    # and the error decreases with rank
    errs = [np.linalg.norm(T.tt_full(T.tt_svd(A, max_rank=r)[0]) - A) for r in (1, 2, 4, 8)]
    assert all(a >= b for a, b in zip(errs, errs[1:]))


def test_random_tensor_is_incompressible():
    A = np.random.default_rng(1).standard_normal((6, 6, 6, 6))
    cores, _ = T.tt_svd(A, eps=1e-6)
    assert T.tt_ranks(cores) == [6, 36, 6]  # full rank: no saving, nparams > dense size
    assert T.tt_nparams(cores) > A.size


def test_tt_arithmetic_matches_dense():
    ca, A = _lowrank_tensor((4, 5, 6), 2, 2)
    cb, B = _lowrank_tensor((4, 5, 6), 3, 3)
    s = T.tt_add(ca, cb)
    assert np.allclose(T.tt_full(s), A + B)
    r = T.tt_round(s, 1e-12)
    assert max(T.tt_ranks(r)) <= 5 and np.allclose(T.tt_full(r), A + B)
    assert T.tt_dot(ca, cb) == pytest.approx(float((A * B).sum()), rel=1e-12)
    assert T.tt_norm(ca) == pytest.approx(np.linalg.norm(A), rel=1e-12)
    idx = np.random.default_rng(4).integers(0, 4, size=(20, 3))
    assert np.allclose(T.tt_eval(ca, idx), A[idx[:, 0], idx[:, 1], idx[:, 2]])
    assert np.allclose(T.tt_full(T.tt_scale(ca, 2.5)), 2.5 * A)


def test_qtt_smooth_vs_random():
    L = 12
    x = (np.arange(2**L) + 0.5) / 2**L
    cores, _ = T.qtt_from_vector(np.exp(-((x - 0.5) ** 2) / 0.02), eps=1e-8)
    assert (
        max(T.tt_ranks(cores)) <= 14 and T.tt_nparams(cores) < 2**L / 5
    )  # smooth: measured ~530 params for 4096 entries
    cores_r, _ = T.qtt_from_vector(np.random.default_rng(0).standard_normal(2**L), eps=1e-8)
    assert T.tt_nparams(cores_r) > 2**L  # noise: QTT is worse than storing the vector
    kink, _ = T.qtt_from_vector(np.maximum(x - 0.37, 0), eps=1e-10)
    assert max(T.tt_ranks(kink)) <= 3  # exact: a ramp max(x-a,0) has QTT rank <= 3
    with pytest.raises(ValueError):
        T.qtt_from_vector(np.ones(12))


# ------------------------------------------------------------------------------------------------ maxvol / cross / integration
def test_maxvol_dominant_submatrix():
    a = np.random.default_rng(0).standard_normal((200, 6))
    idx = T.maxvol(a, tol=1.01)
    B = a @ np.linalg.inv(a[idx])
    assert np.abs(B).max() <= 1.01 + 1e-9
    assert len(set(idx.tolist())) == 6


def test_tt_cross_exact_for_low_rank_function_with_few_evals():
    # f(i) = exp(-(sum_k a_k x_k)^2) is NOT low-rank; use sum-of-separable (rank 3 in every bond)
    n, d = 16, 6
    x = np.linspace(-1, 1, n)
    f = lambda idx: x[idx].sum(1) ** 2 + np.cos(x[idx[:, 0]]) * x[idx[:, 3]]  # noqa: E731
    cores, info = T.tt_cross(f, (n,) * d, tol=1e-10, max_rank=8)
    assert info["evals"] < n**d / 50  # 16.7M entries, far fewer evaluations
    rng = np.random.default_rng(1)
    pts = rng.integers(0, n, size=(500, d))
    assert np.max(np.abs(T.tt_eval(cores, pts) - f(pts))) < 1e-8
    assert max(T.tt_ranks(cores)) <= 4


def test_tt_integrate_gaussian_closed_form_correlated():
    # E[exp(-z'Qz/2)] = det(I+Q)^(-1/2) for z ~ N(0, I); Q correlated => non-separable integrand
    d, n = 4, 41
    Q = 0.5 * np.eye(d) + 0.4 * np.ones((d, d))
    z = np.linspace(-7, 7, n)
    w1 = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) * (z[1] - z[0])
    f = lambda idx: np.exp(-0.5 * np.einsum("mi,ij,mj->m", z[idx], Q, z[idx]))  # noqa: E731
    cores, info = T.tt_cross(f, (n,) * d, tol=1e-9, max_rank=20, probs=[w1] * d)
    val = T.tt_integrate(cores, [w1] * d)
    assert val == pytest.approx(np.linalg.det(np.eye(d) + Q) ** -0.5, rel=1e-8)


# ------------------------------------------------------------------------------------------------ PDE solver
def test_heat_gaussian_second_order_convergence_and_tt_agrees():
    d = 3
    C = 0.09 * P.make_corr(d, 0.5)
    errs = []
    for n in (13, 25):
        x = np.linspace(-1.5, 1.5, n)
        h = x[1] - x[0]
        X = np.stack(np.meshgrid(*[x] * d, indexing="ij"), -1).reshape(-1, d)
        v0 = np.exp(-0.5 * (X**2).sum(1) / 0.3**2).reshape((n,) * d)
        ns = P.stable_steps(C, h, 1.0)
        v = P.solve_full(v0, C, h, 1.0, ns)
        ex = P.heat_gaussian_exact(X, C, 0.3, 1.0).reshape((n,) * d)
        errs.append(np.abs(v - ex).max())
        if n == 13:
            cores0, _ = T.tt_svd(v0, eps=1e-12)
            g, _ = P.solve_tt(cores0, C, h, 1.0, ns, eps=1e-10)
            assert np.abs(T.tt_full(g) - v).max() < 1e-8  # TT == dense on the same discretisation
    order = np.log(errs[0] / errs[1]) / np.log(24 / 12)
    assert order > 1.7, (errs, order)  # 2nd-order in h (measured ~1.9)


def test_geometric_basket_closed_form_vs_qmc_and_pde():
    p = P.Problem(3, [0.3, 0.25, 0.35], P.make_corr(3, 0.4), payoff="geo_call")
    # the closed form is a 1-D Black-Scholes call on the geometric average: compare with QMC (seeded; z-score)
    mc, se, _ = P.qmc_price(p, m=15, n_rep=8, seed=3)
    ex = P.geometric_call_exact(p)
    assert abs(mc - ex) < 4.5 * se
    # put-call parity of the closed form
    pp = P.Problem(3, p.sigma, p.corr, payoff="geo_put")
    m = float(p.w @ p.mu) * p.T
    v = float(p.w @ p.C @ p.w) * p.T
    assert ex - P.geometric_call_exact(pp) == pytest.approx(np.exp(-p.r * p.T) * (np.exp(m + v / 2) - p.K), rel=1e-12)
    # PDE on a moderately fine grid reproduces it to discretisation accuracy
    x, h = P.grid(p, 41, width=5.0)
    v0 = P.initial_full(p, x)
    val = P.price_from_full(P.solve_full(v0, p.C, h, p.T, P.stable_steps(p.C, h, p.T)), p)
    assert abs(val - ex) / ex < 5e-3, (val, ex)


def test_tt_pde_with_cross_initial_matches_full_grid():
    p = P.Problem(3, [0.3] * 3, P.make_corr(3, 0.5), payoff="max_call")
    x, h = P.grid(p, 15, width=5.0)
    ns = P.stable_steps(p.C, h, p.T)
    full = P.price_from_full(P.solve_full(P.initial_full(p, x), p.C, h, p.T, ns), p)
    c0, _ = P.tt_initial(p, x, tol=1e-7, max_rank=40)
    g, info = P.solve_tt(c0, p.C, h, p.T, ns, eps=1e-8)
    assert P.price_from_tt(g, p, x) == pytest.approx(full, abs=2e-6)
    assert info["max_rank_seen"] >= 1


def test_problem_validation():
    with pytest.raises(ValueError):
        P.Problem(2, [0.3, -0.1], np.eye(2))
    with pytest.raises(ValueError):
        P.Problem(2, [0.3, 0.3], np.array([[1.0, 2.0], [2.0, 1.0]]))  # not PSD
    with pytest.raises(ValueError):
        P.Problem(2, [0.3, 0.3], np.eye(2), payoff="nope")
    with pytest.raises(ValueError):
        P.grid(P.Problem(2, [0.3, 0.3], np.eye(2)), 20)  # even n
    with pytest.raises(ValueError):
        P.geometric_call_exact(P.Problem(2, [0.3, 0.3], np.eye(2), payoff="max_call"))


# ------------------------------------------------------------------------------------------------ MPS / DMRG
def test_free_fermion_energy_matches_ed():
    for n in (1, 2, 5, 9):
        for h in (0.3, 1.0, 2.0):
            assert M.exact_energy_free_fermion(n, 1.0, h) == pytest.approx(M.exact_energy_ed(n, 1.0, h), abs=1e-10)
    assert M.exact_energy_ed(2, 1.0, 0.7) == pytest.approx(
        -np.sqrt(4 * 0.49 + 1.0), abs=1e-12
    )  # hand-derived 2-site result


@pytest.mark.parametrize("h", [0.5, 1.0, 1.7])
def test_dmrg_matches_ed(h):
    n = 10
    r = M.dmrg(n, 1.0, h, chi=32, n_sweeps=8)
    e0 = M.exact_energy_ed(n, 1.0, h)
    assert r["E"] == pytest.approx(e0, abs=1e-9)
    assert M.mps_energy(r["mps"], 1.0, h) == pytest.approx(r["E"], abs=1e-9)  # independent contraction
    s_ed = M.exact_entropy_ed(n, 1.0, h, n // 2)
    assert r["entropy"][n // 2 - 1] == pytest.approx(s_ed, abs=1e-6)


def test_dmrg_is_variational_and_converges_in_chi():
    n, h = 24, 1.0
    e0 = M.exact_energy_free_fermion(n, 1.0, h)
    errs = []
    for chi in (2, 4, 8):
        r = M.dmrg(n, 1.0, h, chi=chi, n_sweeps=6)
        assert r["E"] >= e0 - 1e-9  # upper bound
        assert max(r["bond_dims"]) <= chi
        errs.append(r["E"] - e0)
    assert errs[0] > errs[1] > errs[2]
    with pytest.raises(ValueError):
        M.dmrg(1, 1.0, 1.0, chi=4)


def test_tt_cross_patience_guards_against_false_convergence():
    # measured: with seed 0 a single stage at rank 16 of a (17,17,17) kinked payoff passed a 1e-6 random-test check while the TRUE error was ~3e-3
    p = P.Problem(3, [0.3] * 3, P.make_corr(3, 0.3), payoff="geo_call")
    x, _ = P.grid(p, 17, 5.0)
    f = lambda idx: p.pay(x[idx] + p.mu * p.T)  # noqa: E731
    dense = P.initial_full(p, x)
    c2, _ = T.tt_cross(f, (17,) * 3, tol=1e-6, max_rank=60, seed=0, patience=2)
    assert np.linalg.norm(T.tt_full(c2) - dense) / np.linalg.norm(dense) < 1e-6
