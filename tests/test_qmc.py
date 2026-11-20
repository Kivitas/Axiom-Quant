import numpy as np
import pytest
from scipy.stats import kstest

from axiom.mc.qmc import brownian_bridge_matrix, incremental_matrix, sobol_owen


def test_bridge_has_exact_brownian_covariance():
    for n in (1, 2, 5, 8, 16, 33):
        A = brownian_bridge_matrix(n, T=1.7)
        t = np.arange(1, n + 1) * 1.7 / n
        cov = np.minimum.outer(t, t)
        np.testing.assert_allclose(A @ A.T, cov, atol=1e-12)


def test_incremental_has_exact_brownian_covariance():
    n = 12
    A = incremental_matrix(n, T=2.0)
    t = np.arange(1, n + 1) * 2.0 / n
    np.testing.assert_allclose(A @ A.T, np.minimum.outer(t, t), atol=1e-12)


def test_points_strictly_inside_unit_cube_and_uniform_marginals():
    x = sobol_owen(10, 6, seed=1)
    assert x.shape == (1024, 6)
    assert x.min() > 0 and x.max() < 1
    for j in range(6):
        assert kstest(x[:, j], "uniform").pvalue > 0.01


def test_net_structure_preserved_in_each_dimension():
    # first 2^m points: each of the 2^m elementary intervals of a 1-D projection holds exactly one point
    m = 8
    x = sobol_owen(m, 5, seed=3)
    for j in range(5):
        cells = np.floor(x[:, j] * 2**m).astype(int)
        assert np.array_equal(np.sort(cells), np.arange(2**m))


def test_two_dim_net_property():
    # (0,m,2)-net property of Sobol in base 2 for the first two dimensions: each 2^a x 2^b box (a+b=m) has 1 point
    m = 8
    x = sobol_owen(m, 2, seed=5)
    for a in range(m + 1):
        b = m - a
        cells = np.floor(x[:, 0] * 2**a).astype(int) * 2**b + np.floor(x[:, 1] * 2**b).astype(int)
        assert len(np.unique(cells)) == 2**m


def test_different_seeds_give_different_points_same_seed_reproduces():
    a, b, c = sobol_owen(6, 3, 1), sobol_owen(6, 3, 2), sobol_owen(6, 3, 1)
    assert not np.allclose(a, b)
    np.testing.assert_array_equal(a, c)


def test_randomised_qmc_estimate_is_unbiased():
    # integrate f(u) = prod(2u_j) over [0,1]^4 (true value 1) with many independent randomisations
    ests = np.array([np.prod(2 * sobol_owen(8, 4, seed=s), axis=1).mean() for s in range(200)])
    se = ests.std(ddof=1) / np.sqrt(len(ests))
    assert abs(ests.mean() - 1.0) < 4 * se + 1e-12


def test_input_validation():
    with pytest.raises(ValueError):
        sobol_owen(31, 2, 0)
    with pytest.raises(ValueError):
        brownian_bridge_matrix(0)
