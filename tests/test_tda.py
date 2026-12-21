"""Known-answer tests for axiom.tda.persistence (no network, simulated shapes only)."""

import numpy as np
import pytest
from scipy.sparse.csgraph import minimum_spanning_tree

pytest.importorskip("ripser")

from axiom.tda import persistence as P  # noqa: E402


def top(dgm, k=3):
    """k longest lifetimes, zero padded."""
    life = np.sort(P.lifetimes(dgm))[::-1][:k]
    return np.concatenate([life, np.zeros(k - len(life))])


def rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------------------------------ own engines vs references
def test_h0_deaths_equal_mst_edges_scipy():
    X = rng(1).standard_normal((40, 4))
    D = P.pairwise_distances(X)
    ref = np.sort(minimum_spanning_tree(D).data)
    np.testing.assert_allclose(np.sort(P.h0_persistence(D)[:, 1]), ref, rtol=1e-12)
    assert len(ref) == 39 and np.all(P.h0_persistence(D)[:, 0] == 0)


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_own_h0_h1_match_ripser_and_gudhi(seed):
    X = rng(seed).standard_normal((26, 3))
    D = P.pairwise_distances(X)
    own = P.own_diagrams(D)
    rip = P.ripser_diagrams(D, distance_matrix=True)
    gud = P.gudhi_diagrams(D)
    for k in (0, 1):
        assert len(own[k]) == len(rip[k]) == len(gud[k])
        np.testing.assert_allclose(P.sort_diagram(own[k]), P.sort_diagram(rip[k]), atol=1e-9)
        np.testing.assert_allclose(P.sort_diagram(own[k]), P.sort_diagram(gud[k]), atol=1e-9)
    assert len(own[1]) > 0  # the comparison is not vacuous


def test_own_h1_circle_has_one_class_and_triangle_has_none():
    X = P.circle(24, 1.0, 0.0, rng(5))
    h1 = P.h1_persistence(P.pairwise_distances(X))
    assert np.sum(P.lifetimes(h1) > 0.5) == 1
    # a single triangle: 3 points, no loop in VR (the triangle fills as soon as all edges exist)
    assert len(P.h1_persistence(P.pairwise_distances(np.array([[0.0, 0], [1, 0], [0, 1]])))) == 0
    # four corners of a square: one loop born at side length 1, killed at the diagonal sqrt(2)
    sq = P.h1_persistence(P.pairwise_distances(np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])))
    np.testing.assert_allclose(sq, [[1.0, np.sqrt(2)]])


def test_own_h1_input_validation():
    with pytest.raises(ValueError):
        P.h1_persistence(np.zeros((70, 70)))
    with pytest.raises(ValueError):
        P.h0_persistence(np.array([[0.0, 1.0], [2.0, 0.0]]))
    with pytest.raises(ValueError):
        P.pairwise_distances(np.zeros(5))


# ------------------------------------------------------------------------------------------ shapes with known topology
def test_circle_one_dominant_h1_death_near_sqrt3_r_and_scale_equivariance():
    X = P.circle(300, 1.0, 0.0, rng(6))
    h1 = P.ripser_diagrams(X, 1)[1]
    life = np.sort(P.lifetimes(h1))[::-1]
    assert life[0] > 4 * (life[1] if len(life) > 1 else 0.0)  # one dominant class (dense sample: the only one)
    assert abs(h1[np.argmax(P.lifetimes(h1))][1] - np.sqrt(3)) < 0.05  # Euclidean circle: death at sqrt(3) r
    h1_3 = P.ripser_diagrams(3.0 * X, 1)[1]
    np.testing.assert_allclose(np.max(P.lifetimes(h1_3)), 3 * life[0], rtol=1e-10)  # lifetime scales with r


def test_two_circles_figure_eight_and_noise_counts_use_null_calibrated_threshold():
    n = 200
    thr, _ = P.null_max_lifetime(lambda g: g.standard_normal((n, 2)) * 0.5, reps=60, alpha=0.02, rng=rng(7))
    c1 = P.ripser_diagrams(P.circle(n, 1.0, 0.0, rng(8)), 1)[1]
    c2 = P.ripser_diagrams(P.two_circles(n, 1.0, 4.0, 0.0, rng(9)), 1)[1]
    f8 = P.ripser_diagrams(P.figure_eight(n, 1.0, 0.0, rng(10)), 1)[1]
    assert P.count_significant(c1, thr) == 1
    assert P.count_significant(c2, thr) == 2
    assert P.count_significant(f8, thr) == 2
    # two separated circles: the second long H0 class dies at ~ the gap between them (4r - 2r = 2r)
    h0 = P.ripser_diagrams(P.two_circles(n, 1.0, 4.0, 0.0, rng(9)), 0)[0]
    assert abs(np.max(h0[:, 1]) - 2.0) < 0.1


def test_sphere_has_one_h2_class():
    S = P.ripser_diagrams(P.sphere(120, 1.0, 0.0, rng(11)), 2)
    l2 = top(S[2])
    assert l2[0] > 2 * l2[1] and l2[0] > 0.5
    assert np.max(P.lifetimes(S[1])) < 0.5 * l2[0]  # no dominant H1


def test_torus_h1_two_h2_one():
    T = P.ripser_diagrams(P.torus(400, 2.0, 1.0, 0.0, rng(12)), 2, thresh=2.5)
    l1, l2 = top(T[1]), top(T[2])
    assert l1[1] > 1.5 * l1[2]  # two H1 classes separated from the rest
    assert l2[0] > 2 * l2[1]  # one dominant H2


def test_noise_false_positive_rate_matches_calibration_alpha():
    n, alpha, reps = 100, 0.1, 150
    samp = lambda g: g.uniform(size=(n, 2))  # noqa: E731
    thr, _ = P.null_max_lifetime(samp, reps=reps, alpha=alpha, rng=rng(13))
    g = rng(14)
    fp = sum(P.count_significant(P.ripser_diagrams(samp(g), 1)[1], thr) > 0 for _ in range(reps))
    se = np.sqrt(alpha * (1 - alpha) / reps)
    assert abs(fp / reps - alpha) < 3.5 * se


def test_uniform_noise_max_lifetime_far_below_circle():
    g = rng(15)
    mx = [np.max(P.lifetimes(P.ripser_diagrams(g.uniform(-1, 1, (100, 2)), 1)[1])) for _ in range(20)]
    circ = np.max(P.lifetimes(P.ripser_diagrams(P.circle(100, 1.0, 0.0, g), 1)[1]))
    assert max(mx) < 0.5 * circ


# ------------------------------------------------------------------------------------------ stability theorem
@pytest.mark.parametrize("eps", [0.01, 0.03, 0.1])
def test_bottleneck_stability_2x_max_displacement(eps):
    g = rng(16)
    X = P.circle(60, 1.0, 0.05, g)
    for _ in range(4):
        dxy = g.standard_normal(X.shape)
        dxy *= eps * g.uniform(0.2, 1.0, (len(X), 1)) / np.linalg.norm(dxy, axis=1, keepdims=True)
        delta = np.linalg.norm(dxy, axis=1).max()
        for k in (0, 1):
            a, b = P.ripser_diagrams(X, 1)[k], P.ripser_diagrams(X + dxy, 1)[k]
            assert P.bottleneck_distance(a, b) <= 2 * delta + 1e-12


# ------------------------------------------------------------------------------------------ landscapes
def test_single_tent_landscape_values_and_norms():
    d = np.array([[0.0, 2.0]])
    g = np.linspace(0, 2, 201)
    lam = P.landscape(d, g)
    assert lam.shape == (1, 201) and lam[0].max() == pytest.approx(1.0) and lam[0, 100] == pytest.approx(1.0)
    assert P.landscape_norm(d, 1) == pytest.approx(1.0)  # (d-b)^2/4
    assert P.landscape_norm(d, 2) == pytest.approx(np.sqrt(2 / 3), rel=1e-4)


def test_landscape_ordering_sum_identity_and_p_norm_grid_vs_exact():
    D = P.pairwise_distances(rng(17).standard_normal((30, 3)))
    h1 = P.ripser_diagrams(D, 1, distance_matrix=True)[1]
    g = np.linspace(h1[:, 0].min(), h1[:, 1].max(), 4001)
    lam = P.landscape(h1, g)
    assert np.all(np.diff(lam, axis=0) <= 1e-15)  # lambda_1 >= lambda_2 >= ...
    tents = np.maximum(0, np.minimum(g[None] - h1[:, :1], h1[:, 1:] - g[None])).sum(axis=0)
    np.testing.assert_allclose(lam.sum(axis=0), tents, atol=1e-12)
    # exact L1 vs numerical integral of the grid landscape
    assert np.trapezoid(lam.sum(axis=0), g) == pytest.approx(P.landscape_norm(h1, 1), rel=1e-5)
    # L2 norm: grid refinement converges
    assert P.landscape_norm(h1, 2, 512) == pytest.approx(P.landscape_norm(h1, 2, 4096), rel=2e-3)


def test_landscape_norm_increases_with_signal_strength():
    g = rng(18)
    means = []
    for sigma in (0.5, 0.3, 0.15, 0.05):  # decreasing noise = increasing circle signal
        v = [
            (
                P.landscape_norm(P.ripser_diagrams(P.circle(80, 1.0, sigma, g), 1)[1], 1),
                P.landscape_norm(P.ripser_diagrams(P.circle(80, 1.0, sigma, g), 1)[1], 2),
            )
            for _ in range(12)
        ]
        means.append(np.mean(v, axis=0))
    means = np.array(means)
    assert np.all(np.diff(means[:, 0]) > 0) and np.all(np.diff(means[:, 1]) > 0)


def test_betti_curve_of_circle():
    X = P.circle(200, 1.0, 0.0, rng(19))
    dg = P.ripser_diagrams(X, 1)[1]
    b = P.betti_curve(dg, np.array([0.0, 1.0, 1.6]))
    assert b[0] == 0 and b[1] == 1 and b[2] == 1  # the loop lives on [~gap, sqrt(3))
    assert P.betti_curve(np.zeros((0, 2)), np.array([1.0]))[0] == 0


# ------------------------------------------------------------------------------------------ diagram distances
def test_bottleneck_and_wasserstein_known_values_and_metric_axioms():
    A = np.array([[0.0, 2.0]])
    E = np.zeros((0, 2))
    assert P.bottleneck_distance(A, E) == pytest.approx(1.0)
    assert P.wasserstein_distance(A, E, 1) == pytest.approx(1.0)
    assert P.wasserstein_distance(A, E, 2) == pytest.approx(1.0)
    assert P.bottleneck_distance(A, A) == 0 and P.bottleneck_distance(E, E) == 0
    B = np.array([[0.5, 2.0], [1.0, 1.4]])
    assert P.bottleneck_distance(A, B) == pytest.approx(P.bottleneck_distance(B, A))
    C = np.array([[0.2, 3.0]])
    assert P.bottleneck_distance(A, C) <= P.bottleneck_distance(A, B) + P.bottleneck_distance(B, C) + 1e-12


def test_distances_match_gudhi_and_pot():
    import gudhi
    from gudhi.wasserstein import wasserstein_distance as gw

    g = rng(20)
    for _ in range(5):
        a = P.ripser_diagrams(g.standard_normal((30, 3)), 1)[1]
        b = P.ripser_diagrams(g.standard_normal((30, 3)), 1)[1]
        assert P.bottleneck_distance(a, b) == pytest.approx(gudhi.bottleneck_distance(a, b), rel=1e-9)
        for p in (1, 2):
            assert P.wasserstein_distance(a, b, p) == pytest.approx(gw(a, b, order=p, internal_p=np.inf), rel=1e-7)


# ------------------------------------------------------------------------------------------ embeddings / features
def test_delay_embedding_and_window_clouds():
    x = np.arange(10.0)
    E = P.delay_embedding(x, 3, 2)
    assert E.shape == (6, 3) and np.all(E[0] == [0, 2, 4]) and np.all(E[-1] == [5, 7, 9])
    X = np.column_stack([np.arange(8.0), 10 + np.arange(8.0)])
    assert P.delay_embedding(X, 2, 1).shape == (7, 4)
    wins = list(P.window_clouds(X, 4, 2))
    assert [e for e, _ in wins] == [3, 5, 7] and wins[1][1].shape == (4, 2) and wins[1][1][0, 0] == 2
    with pytest.raises(ValueError):
        P.delay_embedding(x, 11, 1)


def test_window_features_scale_invariant_and_baselines():
    W = rng(21).standard_normal((50, 6))
    f1, f2 = P.tda_features(W), P.tda_features(7.0 * W)
    for k in f1:
        assert f1[k] == pytest.approx(f2[k], rel=1e-9)  # within-window standardisation removes the vol level
    c = P.corr_features(W)
    C = np.corrcoef(W, rowvar=False)
    assert c["lambda1"] == pytest.approx(np.linalg.eigvalsh(C)[-1])
    assert c["mean_corr"] == pytest.approx(C[np.triu_indices(6, 1)].mean())
    # a rank-one common factor drives lambda_1 towards k and mean correlation towards 1
    f = rng(22).standard_normal((50, 1))
    Wc = f + 0.05 * rng(23).standard_normal((50, 6))
    assert P.corr_features(Wc)["lambda1"] > 5.5 and P.corr_features(Wc)["mean_corr"] > 0.95
