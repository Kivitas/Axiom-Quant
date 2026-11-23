"""Known-answer tests for the from-scratch signature implementation (no network, no real data)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from axiom.signatures import signature as S


def rw(B, L, d, seed=0):
    return np.cumsum(np.random.default_rng(seed).standard_normal((B, L, d)), axis=1)


def test_dimensions():
    assert S.sig_dim(3, 4) == 3 + 9 + 27 + 81
    assert [S.witt_dim(2, k) for k in range(1, 6)] == [2, 1, 2, 3, 6]
    assert S.logsig_dim(2, 3) == 5
    assert len(S.lyndon_words(3, 3)) == S.logsig_dim(3, 3)
    with pytest.raises(ValueError):
        S.sig_dim(0, 2)


def test_straight_line_is_exp_of_increment():
    a = np.array([0.7, -1.3, 0.4])
    path = np.stack([np.zeros(3), a])[None]
    got = S.signature(path, 4)[0]
    want = np.concatenate([np.array(S.tensor_exp(a, 4)[k]).ravel() for k in range(4)])
    assert np.allclose(got, want)
    # explicit closed form for a few coefficients: S^{ijk} = a_i a_j a_k / 6
    lv = S.signature(path, 3, flatten=False)
    assert np.isclose(S.coefficient(lv, (0, 1, 2), 3)[0], a[0] * a[1] * a[2] / 6)
    # subdividing the line leaves the signature unchanged (Chen + reparametrisation)
    path5 = np.stack([np.zeros(3), 0.2 * a, 0.5 * a, 0.9 * a, a])[None]
    assert np.allclose(S.signature(path5, 4), got, atol=1e-12)


def test_chen_identity():
    x = rw(5, 17, 2, 1)
    y = rw(5, 11, 2, 2)
    y = y - y[:, :1] + x[:, -1:]  # y starts where x ends
    xy = np.concatenate([x, y[:, 1:]], axis=1)
    A, B, C = (S.signature(p, 4, flatten=False) for p in (x, y, xy))
    prod = S.tensor_mul(A, B)
    for c, p in zip(C, prod):
        assert np.allclose(c, p, atol=1e-10)


def test_level1_total_increment_and_odd_lengths():
    for L in (2, 3, 7, 8, 33):
        x = rw(3, L, 2, L)
        lv = S.signature(x, 2, flatten=False)
        assert np.allclose(lv[0], x[:, -1] - x[:, 0])


def test_levy_area_circle():
    n, r = 2000, 1.7
    th = np.linspace(0, 2 * np.pi, n + 1)
    circ = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)[None]
    lv = S.signature(circ, 2, flatten=False)
    s2 = lv[1][0].reshape(2, 2)
    area = 0.5 * (s2[0, 1] - s2[1, 0])
    polygon = 0.5 * n * r**2 * np.sin(2 * np.pi / n)  # exact area of the inscribed polygon
    assert np.isclose(area, polygon, rtol=1e-10)
    assert np.isclose(area, np.pi * r**2, rtol=1e-5)  # polygon error ~ (2 pi/n)^2/6 = 1.6e-6
    assert np.allclose(lv[0], 0, atol=1e-12)  # closed loop


def test_symmetric_part_of_level2_is_half_increment_squared():
    x = rw(4, 25, 3, 5)
    lv = S.signature(x, 2, flatten=False)
    inc = lv[0]
    s2 = lv[1].reshape(-1, 3, 3)
    sym = 0.5 * (s2 + s2.transpose(0, 2, 1))
    assert np.allclose(sym, 0.5 * inc[:, :, None] * inc[:, None, :], atol=1e-10)


def test_reparametrisation_invariance():
    x = rw(3, 10, 2, 7)
    # (a) insert extra points on linear pieces at random fractions
    rng = np.random.default_rng(0)
    pts = [x[:, :1]]
    for k in range(9):
        f = np.sort(rng.uniform(0, 1, 3))
        for fi in f:
            pts.append(x[:, k : k + 1] + fi * (x[:, k + 1 : k + 2] - x[:, k : k + 1]))
        pts.append(x[:, k + 1 : k + 2])
    y = np.concatenate(pts, axis=1)
    assert np.allclose(S.signature(x, 4), S.signature(y, 4), atol=1e-10)
    # (b) repeated points (pauses)
    z = np.repeat(x, 3, axis=1)
    assert np.allclose(S.signature(x, 4), S.signature(z, 4), atol=1e-12)


def test_path_followed_by_reverse_is_trivial():
    x = rw(4, 20, 3, 3)
    loop = np.concatenate([x, x[:, -2::-1]], axis=1)
    assert np.allclose(S.signature(loop, 4), 0, atol=1e-10)


def test_tree_like_excursion_invisible():
    x = rw(3, 12, 2, 4)
    exc = rw(3, 6, 2, 9)
    exc = exc - exc[:, :1]
    k = 5
    base = x[:, k : k + 1]
    out_and_back = np.concatenate([base + exc[:, 1:], (base + exc[:, -2::-1])], axis=1)
    y = np.concatenate([x[:, : k + 1], out_and_back, x[:, k + 1 :]], axis=1)
    assert np.allclose(S.signature(x, 4), S.signature(y, 4), atol=1e-10)


def test_shuffle_product_identity():
    d = 3
    x = rw(3, 30, d, 11)
    lv = S.signature(x, 4, flatten=False)
    for u, v in [((0,), (1,)), ((0, 1), (2,)), ((0, 1), (1, 0)), ((2,), (2, 0, 1)), ((1, 1), (0, 2))]:
        lhs = S.coefficient(lv, u, d) * S.coefficient(lv, v, d)
        rhs = sum(S.coefficient(lv, w, d) for w in S.shuffle(u, v))
        assert np.allclose(lhs, rhs, rtol=1e-9, atol=1e-10)


def test_factorial_decay_bound():
    x = rw(20, 40, 3, 13) * 0.3
    L = S.path_length(x)
    lv = S.signature(x, 6, flatten=False)
    nrm = S.level_norms(lv)
    for k in range(1, 7):
        assert np.all(nrm[:, k - 1] <= L**k / math.factorial(k) * (1 + 1e-9))


def test_logsignature_of_line_is_increment_only():
    a = np.array([0.3, -0.8])
    path = np.stack([np.zeros(2), a, 2 * a])[None]  # collinear, two segments
    lv = S.logsignature_levels(path, 4)
    assert np.allclose(lv[0], 2 * a)
    for k in range(1, 4):
        assert np.allclose(lv[k], 0, atol=1e-12)
    ls = S.logsignature(path, 4)
    assert ls.shape == (1, S.logsig_dim(2, 4))
    assert np.allclose(ls[0, 2:], 0, atol=1e-12)


def test_log_exp_roundtrip_and_lyndon_projection_is_exact():
    x = rw(4, 15, 2, 21) * 0.5
    sig = S.signature(x, 4, flatten=False)
    lg = S.tensor_log(sig)
    assert all(np.allclose(a, b, atol=1e-10) for a, b in zip(S.tensor_exp_full(lg), sig))
    # log-signature is a Lie element: reconstruct from Lyndon coordinates, residual must vanish
    ls = S.logsignature(x, 4)
    mats = S.lyndon_basis(2, 4)
    s = 0
    for k, M in enumerate(mats):
        c = ls[:, s : s + M.shape[1]]
        s += M.shape[1]
        assert np.allclose(c @ M.T, lg[k], atol=1e-9)


def test_lead_lag_and_time_augmentation():
    x = rw(2, 6, 1, 2)
    ll = S.lead_lag(x)
    assert ll.shape == (2, 11, 2)
    assert np.allclose(ll[:, -1], x[:, -1].repeat(2, axis=-1))
    ta = S.time_augment(x)
    assert ta.shape == (2, 6, 2) and ta[0, 0, 1] == 0 and ta[0, -1, 1] == 1
    # lead-lag antisymmetric level-2 part = half of (sum dx^2 + path-dependent area); its Levy area of (lead,lag)
    # for the lead-lag path equals 0.5 * sum (dx)^2 (known identity for piecewise-linear lead-lag)
    lv = S.signature(ll, 2, flatten=False)
    s2 = lv[1][0].reshape(2, 2)
    qv = np.sum(np.diff(x[0, :, 0]) ** 2)
    assert np.isclose(0.5 * (s2[0, 1] - s2[1, 0]), 0.5 * qv, rtol=1e-10)


def test_kernels():
    x, y = rw(1, 12, 2, 31)[0] * 0.15, rw(1, 9, 2, 32)[0] * 0.15
    kt = S.sig_kernel_truncated(x[None], y[None], 12)[0, 0]
    kp = S.sig_kernel_pde(x, y, order_refine=8)
    assert np.isclose(kt, kp, rtol=1e-6)
    # self-kernel of a straight segment: sum_k |a|^{2k}/(k!)^2 = I_0(2|a|); PDE scheme converges as r grows
    from scipy.special import i0

    a = np.array([[0.0, 0.0], [0.6, 0.8]])
    errs = [abs(S.sig_kernel_pde(a, a, r) - i0(2.0)) for r in (4, 8, 16)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 1e-4 * i0(2.0)
    # PSD gram
    X = rw(6, 10, 2, 40) * 0.2
    K = S.sig_kernel_truncated(X, X, 5)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_expected_signature_and_input_validation():
    X = rw(50, 10, 2, 50)
    assert np.allclose(S.expected_signature(X, 3), S.signature(X, 3).mean(0))
    with pytest.raises(ValueError):
        S.signature(np.zeros((2, 1, 2)), 2)
    with pytest.raises(ValueError):
        S.signature(np.array([[[0.0, np.nan], [1.0, 1.0]]]), 2)


def test_crosscheck_iisignature_if_installed():
    iis = pytest.importorskip("iisignature")
    x = rw(6, 20, 3, 60)
    assert np.allclose(S.signature(x, 4), iis.sig(x, 4), rtol=1e-9, atol=1e-10)
    # expanded log-signature vs iisignature's tensor-form logsig
    ours = S.logsignature(x, 4, basis="expanded")
    prep = iis.prepare(3, 4, "x")
    theirs = iis.logsig(x, prep, "x")
    assert np.allclose(ours, theirs, rtol=1e-8, atol=1e-9)
    assert S.logsignature(x, 4).shape[1] == iis.logsiglength(3, 4)
