"""Known-answer tests for axiom.geometry.wasserstein (no network, no real data)."""

import numpy as np
import pytest
import scipy.optimize as so
import scipy.stats as st

from axiom.geometry import wasserstein as W


def test_w1d_known_values_and_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=300), rng.standard_t(4, size=500)
    assert W.wasserstein_1d(x, y, 1) == pytest.approx(st.wasserstein_distance(x, y), rel=1e-10)
    a, b = rng.random(300), rng.random(500)
    assert W.wasserstein_1d(x, y, 1, a, b) == pytest.approx(st.wasserstein_distance(x, y, a, b), rel=1e-10)
    # two Diracs
    assert W.wasserstein_1d([0.0], [3.0], 2) == pytest.approx(3.0)
    # translation: W_p(X, X+c) = |c| for every p
    for p in (1, 2, 3):
        assert W.wasserstein_1d(x, x + 0.7, p) == pytest.approx(0.7, rel=1e-12)
    # scaling: W_p(X, aX) = |a-1| (E|X|^p)^(1/p)
    assert W.wasserstein_1d(x, 2 * x, 2) == pytest.approx(np.sqrt(np.mean(x**2)), rel=1e-12)
    # symmetry, identity
    assert W.wasserstein_1d(x, y, 2) == pytest.approx(W.wasserstein_1d(y, x, 2))
    assert W.wasserstein_1d(x, x, 2) == 0.0


def test_w1d_gaussian_closed_form_se():
    # W2^2(N(m1,s1^2),N(m2,s2^2)) = dm^2 + ds^2; empirical estimate converges at ~n^-1/2
    n, R = 4000, 40
    est = []
    for r in range(R):
        g = np.random.default_rng(r)
        est.append(W.wasserstein_1d(g.normal(0, 1, n), g.normal(1.0, 2.0, n), 2) ** 2)
    truth = 1.0**2 + (2.0 - 1.0) ** 2
    se = np.std(est, ddof=1) / np.sqrt(R)
    assert abs(np.mean(est) - truth) < 4 * se + 0.01  # small finite-n bias O(1/n) allowed explicitly


def test_w1d_validation():
    with pytest.raises(ValueError):
        W.wasserstein_1d([1, np.nan], [1.0])
    with pytest.raises(ValueError):
        W.wasserstein_1d([1.0], [1.0], p=0.5)
    with pytest.raises(ValueError):
        W.wasserstein_1d([1.0, 2.0], [1.0], a=[-1, 2])


def test_mergeplan_matches_exact():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(5, 60)), rng.normal(size=(5, 240))
    pl = W.MergePlan(60, 240)
    got = pl.distance(np.sort(x, 1), np.sort(y, 1), 1.0)
    ref = [W.wasserstein_1d(x[i], y[i], 1) for i in range(5)]
    assert np.allclose(got, ref, rtol=1e-10)


def _exact_ot(a, b, C):
    n, m = C.shape
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m : (i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    r = so.linprog(C.ravel(), A_eq=A, b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs")
    return r.fun, r.x.reshape(n, m)


def test_sinkhorn_vs_exact_and_marginals_and_eps_limit():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(15, 2)), rng.normal(size=(12, 2)) + 1.0
    a, b = rng.dirichlet(np.ones(15)), rng.dirichlet(np.ones(12))
    C = W.sq_cost(x, y)
    ex, _ = _exact_ot(a, b, C)
    costs = []
    for eps in (1.0, 0.3, 0.1, 0.03):
        r = W.sinkhorn_log(a, b, C, eps, max_iter=50000, tol=1e-11)
        assert r["converged"]
        assert np.allclose(r["plan"].sum(1), a, atol=1e-9) and np.allclose(r["plan"].sum(0), b, atol=1e-9)
        assert r["plan"].min() >= 0
        # dual value = primal regularised value at convergence
        P = r["plan"]
        kl = np.sum(P * np.log(P / np.outer(a, b) + 1e-300))
        assert r["reg_cost"] == pytest.approx(r["cost"] + eps * kl, abs=1e-7)
        costs.append(r["cost"])
    err = np.abs(np.array(costs) - ex)
    assert np.all(np.diff(err) < 0)  # monotone in eps: eps -> 0 limit is the exact OT
    assert err[-1] < 0.05 * max(ex, 1e-9) + 0.02
    # regularised value is a lower bound on... <P,C> >= OT (P feasible)
    assert all(c >= ex - 1e-9 for c in costs)


def test_sinkhorn_small_eps_log_stable_naive_fails():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(20, 2)), rng.normal(size=(20, 2)) + 2
    a = b = np.full(20, 0.05)
    C = W.sq_cost(x, y)
    r = W.sinkhorn_log(
        a, b, C, 0.02, max_iter=3000, tol=1e-9, eps_scaling=0.5
    )  # not converged to 1e-9: slow at tiny eps
    assert np.all(np.isfinite(r["plan"])) and r["err"][-1] < 1e-3
    ex, _ = _exact_ot(a, b, C)
    assert r["cost"] == pytest.approx(ex, rel=0.03)
    naive = W.sinkhorn_naive(a, b, C, 0.02)
    assert not np.all(np.isfinite(naive)) or np.abs(naive.sum(1) - a).max() > 1e-3


def test_sinkhorn_vs_pot():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(25, 2)), rng.normal(size=(30, 2)) + 0.5
    a, b = np.full(25, 1 / 25), np.full(30, 1 / 30)
    C = W.sq_cost(x, y)
    mine = W.sinkhorn_log(a, b, C, 0.1, tol=1e-12, max_iter=100000)["plan"]
    pot = ot.sinkhorn(a, b, C, 0.1, method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
    assert np.abs(mine - pot).max() < 1e-8
    ex, _ = _exact_ot(a, b, C)
    assert ot.emd2(a, b, C) == pytest.approx(ex, rel=1e-8)


def test_sinkhorn_divergence_debiased():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 2))
    y = rng.normal(size=(40, 2)) + np.array([1.0, 0.0])
    s_same = W.sinkhorn_divergence(x, x, 0.5)["divergence"]
    assert abs(s_same) < 1e-9
    # entropic OT of identical measures is NOT zero (bias); the divergence removes it
    C = W.sq_cost(x, x)
    a = np.full(40, 1 / 40)
    assert W.sinkhorn_log(a, a, C, 0.5)["reg_cost"] > 1e-3
    d_small = W.sinkhorn_divergence(x, y, 0.1)["divergence"]
    ex, _ = _exact_ot(a, a, W.sq_cost(x, y))
    assert d_small == pytest.approx(ex, rel=0.15)
    assert W.sinkhorn_divergence(x, y, 0.5)["divergence"] >= 0


def test_sinkhorn_input_validation():
    with pytest.raises(ValueError):
        W.sinkhorn_log([0.5, 0.5], [0.5, 0.5], np.zeros((2, 2)), eps=0.0)
    with pytest.raises(ValueError):
        W.sinkhorn_log([0.7, 0.5], [0.5, 0.5], np.zeros((2, 2)), eps=0.1)


def test_sliced_closed_form_and_1d_consistency():
    d, n = 10, 3000
    g = np.random.default_rng(6)
    m = np.zeros(d)
    m[0] = 2.0
    X, Y = g.normal(size=(n, d)), 1.5 * g.normal(size=(n, d)) + m
    truth = np.sqrt(4.0 / d + 0.5**2)
    est = [W.sliced_wasserstein(X, Y, 400, 2, rng=np.random.default_rng(100 + r)) ** 2 for r in range(20)]
    se = np.std(est, ddof=1) / np.sqrt(20)
    assert abs(np.mean(est) - truth**2) < 4 * se + 0.02
    # d = 1: sliced = exact W (directions are +-1)
    x, y = g.normal(size=200), g.normal(size=300) + 1
    assert W.sliced_wasserstein(x[:, None], y[:, None], 5, 2) == pytest.approx(W.wasserstein_1d(x, y, 2), rel=1e-10)
    # more projections -> smaller Monte-Carlo scatter (order 1/sqrt(L))
    sd = lambda L: np.std([W.sliced_wasserstein(X, Y, L, 2, rng=np.random.default_rng(r)) for r in range(30)])  # noqa: E731
    assert sd(16) > 1.5 * sd(256)


def test_barycenter_1d_gaussians():
    g = np.random.default_rng(7)
    ms, ss, lam = [-2.0, 1.0, 4.0], [1.0, 2.0, 0.5], np.array([0.2, 0.5, 0.3])
    samples = [g.normal(m, s, 20000) for m, s in zip(ms, ss)]
    bar = W.barycenter_1d(samples, lam, m=4000)
    assert np.mean(bar) == pytest.approx(float(lam @ ms), abs=0.05)
    assert np.std(bar) == pytest.approx(float(lam @ ss), abs=0.05)
    # barycenter of a single measure is itself; of a measure and its translate is the midpoint
    x = g.normal(size=500)
    mid = W.barycenter_1d([x, x + 2.0], [0.5, 0.5], m=500)
    assert W.wasserstein_1d(mid, x + 1.0, 2) < 0.02


def test_barycenter_bregman_vs_gaussian_and_eps_bias():
    x = np.linspace(-8, 12, 161)
    dx = x[1] - x[0]
    ms, ss, lam = [-2.0, 4.0], [1.0, 1.0], [0.5, 0.5]
    A = np.stack([st.norm.pdf(x, m, s) * dx for m, s in zip(ms, ss)], 1)
    A /= A.sum(0)
    sds = []
    for eps in (2.0, 0.5, 0.1):
        r = W.barycenter_bregman(A, x, eps, lam, max_iter=3000, tol=1e-10)
        b = r["b"]
        assert b.sum() == pytest.approx(1.0)
        mu = b @ x
        sds.append(np.sqrt(b @ (x - mu) ** 2))
        assert mu == pytest.approx(1.0, abs=1e-3)  # symmetric problem
    assert sds[0] > sds[1] > sds[2] >= 1.0 - 1e-3  # entropic blur shrinks with eps towards exact sd = 1.0
    assert sds[2] == pytest.approx(1.0, abs=0.05)


def test_rolling_w1_no_lookahead_and_shift():
    g = np.random.default_rng(8)
    x = g.normal(size=600)
    w = W.rolling_w1(x, 40, 120)
    assert np.isnan(w[:159]).all() and np.isfinite(w[159:]).all()
    # modifying the future does not change past values
    x2 = x.copy()
    x2[400:] += 5.0
    w2 = W.rolling_w1(x2, 40, 120)
    assert np.allclose(w[:400], w2[:400], equal_nan=True)
    assert w2[430] > 3 * np.nanmedian(w)
    assert w[300] == pytest.approx(W.wasserstein_1d(x[261:301], x[141:261], 1), rel=1e-10)


def test_permutation_null_calibration():
    # Under H0 (iid) the permutation p-value is uniform: rejection rate at alpha ~ alpha (binomial SE)
    g = np.random.default_rng(9)
    R, alpha, rej = 300, 0.1, 0
    plan_rng = np.random.default_rng(1)
    for _ in range(R):
        z = g.normal(size=200)
        w_obs = W.wasserstein_1d(z[150:], z[:150], 1)
        null = W.block_permutation_null(z[150:], z[:150], B=99, rng=plan_rng)
        rej += (1 + np.sum(null >= w_obs)) / 100 <= alpha
    se = np.sqrt(alpha * (1 - alpha) / R)
    assert abs(rej / R - alpha) < 4 * se
    # block version runs and has the right size
    nb = W.block_permutation_null(z[150:], z[:150], B=10, block=7, rng=plan_rng)
    assert nb.shape == (10,) and np.all(nb > 0)


def test_cusum():
    S, first = W.cusum(np.r_[np.zeros(50), 2 * np.ones(20)], k=0.5, h=5.0)
    assert first == 53 and S[49] == 0.0
    S, first = W.cusum(-np.ones(30), 0.5, 1.0)
    assert first == -1 and np.all(S == 0)


def test_pit_mixture_w1_matches_calibrated_forecast():
    lv = np.arange(1, 10) / 10
    q = np.tile(st.norm.ppf(lv), (3000, 1))
    y = np.random.default_rng(10).normal(size=3000)
    good = W.pit_mixture_w1(lv, q, y, 99)
    bad = W.pit_mixture_w1(lv, q, 2.0 * y, 99)
    # 0.095 is the (measured) representation error of nine linearly interpolated deciles, not sampling noise
    assert good < 0.12 and bad > 0.7 and bad > 6 * good


def test_sliced_permutation_null_calibrated_2d():
    g = np.random.default_rng(11)
    dirs = W.random_directions(2, 8, np.random.default_rng(0))
    R, alpha, rej = 250, 0.1, 0
    prng = np.random.default_rng(2)
    for _ in range(R):
        Z = g.normal(size=(150, 2))
        obs = W.sliced_wasserstein(Z[100:], Z[:100], directions=dirs, p=1.0)
        null = W.sliced_permutation_null(Z[100:], Z[:100], dirs, B=99, rng=prng)
        rej += (1 + np.sum(null >= obs)) / 100 <= alpha
    se = np.sqrt(alpha * (1 - alpha) / R)
    assert abs(rej / R - alpha) < 4 * se
    # the (wrong) per-projection independent permutations would be anti-conservative: spread of the null is smaller
    ind = np.mean(
        [W.block_permutation_null((Z @ dirs.T)[100:, k], (Z @ dirs.T)[:100, k], B=300, rng=prng) for k in range(8)],
        axis=0,
    )
    assert ind.std() < W.sliced_permutation_null(Z[100:], Z[:100], dirs, B=300, rng=prng).std()
