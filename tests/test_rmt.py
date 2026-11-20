import numpy as np
import pytest
from scipy.stats import kstest
from sklearn.covariance import ledoit_wolf as sk_lw

from axiom.core.rng import spawn
from axiom.rmt import core as R


def test_mp_pdf_integrates_to_one_and_edges():
    for q in (0.1, 0.5, 1.0):
        lo, hi = R.mp_edges(q)
        g = np.linspace(lo, hi, 400001)
        assert np.trapezoid(R.mp_pdf(g, q), g) == pytest.approx(1.0, abs=2e-3)
    assert R.mp_edges(0.25) == pytest.approx((0.25, 2.25))


def test_pure_noise_spectrum_follows_marchenko_pastur():
    rng = spawn(61, 1)[0]
    N, T = 300, 900
    X = rng.standard_normal((T, N))
    w = np.linalg.eigvalsh(R.sample_corr(X))
    q = N / T
    assert kstest(w, lambda x: R.mp_cdf(x, q)).pvalue > 0.01
    lo, hi = R.mp_edges(q)
    assert w.max() < hi * 1.05 and w.min() > lo * 0.85


def test_planted_factor_separates_from_bulk_above_bbp_threshold():
    rng = spawn(62, 1)[0]
    N, T, strength = 200, 800, 0.4
    f = rng.standard_normal((T, 1))
    X = np.sqrt(1 - strength) * rng.standard_normal((T, N)) + np.sqrt(strength) * f
    w = np.sort(np.linalg.eigvalsh(R.sample_corr(X)))[::-1]
    _, hi = R.mp_edges(N / T)
    assert w[0] > 2 * hi  # the market mode is far outside the noise bulk
    assert w[1] < 1.15 * hi  # exactly one outlier


def test_ledoit_wolf_matches_scikit_learn():
    rng = spawn(63, 1)[0]
    X = rng.standard_normal((120, 30)) @ np.diag(np.linspace(0.5, 2.0, 30))
    mine, delta = R.ledoit_wolf(X)
    theirs, sk_delta = sk_lw(X)
    assert delta == pytest.approx(sk_delta, rel=1e-8)
    np.testing.assert_allclose(mine, theirs, rtol=1e-8, atol=1e-10)


def test_clip_denoise_returns_valid_correlation_and_keeps_signal():
    rng = spawn(64, 1)[0]
    N, T = 100, 400
    f = rng.standard_normal((T, 1))
    X = 0.6 * rng.standard_normal((T, N)) + 0.8 * f
    Cd = R.clip_denoise(R.sample_corr(X), T)
    np.testing.assert_allclose(np.diag(Cd), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(Cd).min() > 0
    assert np.sort(np.linalg.eigvalsh(Cd))[-1] > 20  # market mode preserved


def test_ipr_and_absorption_ratio():
    rng = spawn(65, 1)[0]
    V = np.linalg.qr(rng.standard_normal((400, 400)))[0]
    assert R.inverse_participation_ratio(V).mean() == pytest.approx(3 / 400, rel=0.2)
    e = np.zeros((10, 1))
    e[0] = 1.0
    assert R.inverse_participation_ratio(e)[0] == 1.0
    assert R.absorption_ratio(np.array([5.0, 3.0, 2.0]), 1) == pytest.approx(0.5)


@pytest.mark.slow
def test_denoised_and_shrunk_covariance_give_lower_out_of_sample_risk_than_sample_covariance():
    """Synthetic one-factor world with known true covariance; many independent replications."""
    rng = spawn(66, 1)[0]
    N, T = 80, 160
    beta = 0.5 + 0.5 * rng.random(N)
    idio = 0.5 + rng.random(N)
    true = np.outer(beta, beta) + np.diag(idio**2)
    L = np.linalg.cholesky(true)
    realised = {"sample": [], "lw": [], "clip": []}
    for _ in range(60):
        X = rng.standard_normal((T, N)) @ L.T
        S = np.cov(X.T)
        lw, _ = R.ledoit_wolf(X)
        sd = np.sqrt(np.diag(S))
        Cc = R.clip_denoise(R.sample_corr(X), T)
        clip = Cc * np.outer(sd, sd)
        for name, Sig in (("sample", S), ("lw", lw), ("clip", clip)):
            w = R.min_variance_weights(Sig)
            realised[name].append(float(w @ true @ w))
    m = {k: np.mean(v) for k, v in realised.items()}
    assert m["lw"] < m["sample"] and m["clip"] < m["sample"], m
