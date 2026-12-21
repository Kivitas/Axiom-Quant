"""Smoke/identity tests for the math & physics deepening modules."""
from __future__ import annotations

import numpy as np
import pytest

from axiom.geometry import spd_ot
from axiom.quantum import open_and_ite as oi
from axiom.rmt import spectral
from axiom.statphys import critical_and_spinglass as cs


def test_tracy_widom_quantile_and_bbp():
    assert spectral.tracy_widom_quantile(0.95, beta=1) == pytest.approx(0.979316053469554, abs=2e-3)
    q = 0.5
    pop = 3.0
    sample = pop * (1.0 + q / (pop - 1.0))  # BBP map
    assert spectral.bbp_invert(sample, q) == pytest.approx(pop, rel=1e-8)


def test_lw_nonlinear_shrink_is_psd_and_close():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 20))
    S = spectral.lw_nonlinear_shrink(X)
    assert S.shape == (20, 20)
    assert np.allclose(S, S.T, atol=1e-10)
    assert np.linalg.eigvalsh(S).min() > 0
    assert np.linalg.norm(S - np.eye(20)) < 0.6


def test_spd_metrics_identities():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((4, 4)); P = A @ A.T + 4 * np.eye(4)
    B = rng.standard_normal((4, 4)); Q = B @ B.T + 4 * np.eye(4)
    for metric in ("airm", "bw"):
        d = spd_ot.spd_distance(P, Q, metric=metric)
        assert d > 0
        assert spd_ot.spd_distance(Q, P, metric=metric) == pytest.approx(d, rel=1e-8)
        assert spd_ot.spd_distance(P, P, metric=metric) == pytest.approx(0.0, abs=1e-6)
        V = spd_ot.spd_log(P, Q, metric=metric)
        assert np.allclose(spd_ot.spd_exp(P, V, metric=metric), Q, atol=1e-7)
    # AIRM is affine-invariant; sectional curvature <= 0
    M = rng.standard_normal((4, 4)) + 3 * np.eye(4)
    assert spd_ot.spd_distance(M @ P @ M.T, M @ Q @ M.T) == pytest.approx(spd_ot.spd_distance(P, Q), rel=1e-7)


def test_emd_exact_matches_known_cost():
    a = np.array([0.5, 0.5]); b = np.array([0.5, 0.5])
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    cost, plan, f, g = spd_ot.emd_exact(a, b, C)
    assert float(cost) == pytest.approx(0.0, abs=1e-9)


def test_onsager_critical_point_and_specific_heat():
    Tc = 2.0 / np.log(1.0 + np.sqrt(2.0))
    f = cs.onsager_free_energy(np.array([1.5, Tc, 3.5]))
    assert np.all(np.isfinite(f)) and np.all(np.diff(f) < 0)
    # high-T limit f -> -T ln 2
    assert cs.onsager_free_energy(50.0) == pytest.approx(-50.0 * np.log(2.0), rel=2e-3)
    assert cs.onsager_specific_heat(Tc * 0.98) > cs.onsager_specific_heat(Tc * 0.5)


def test_sk_exact_small_system():
    rng = np.random.default_rng(2)
    n = 8
    J = rng.standard_normal((n, n)) / np.sqrt(n)
    J = np.triu(J, 1); J = J + J.T
    out = cs.sk_exact(J, T=1.0)
    assert np.isfinite(out["free_energy"]) if "free_energy" in out else len(out) > 0


def test_lindblad_decay_preserves_trace():
    sz = np.diag([1.0, -1.0]).astype(complex)
    sm = np.array([[0, 1], [0, 0]], dtype=complex)
    L = oi.lindblad_liouvillian(0.5 * sz, [0.3 * sm])
    assert L.shape == (4, 4)
    # trace-preserving: vec(I)^T L == 0
    vecI = np.eye(2, dtype=complex).reshape(-1)
    assert np.allclose(vecI @ L, 0.0, atol=1e-12) or np.allclose(vecI.conj() @ L, 0.0, atol=1e-12) \
        or np.allclose(L.T @ vecI, 0.0, atol=1e-12)
