import numpy as np
import pytest

from axiom.core.rng import spawn
from axiom.mc import greeks as g
from axiom.pricing import bs

S0, K, r, sig, T = 100.0, 100.0, 0.03, 0.2, 1.0


def num_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def test_put_call_parity():
    assert abs(bs.call(S0, K, r, sig, T) - bs.put(S0, K, r, sig, T) - (S0 - K * np.exp(-r * T))) < 1e-12


def test_known_atm_value():
    # standard textbook case S=K=100, r=5%, sigma=20%, T=1 -> 10.4506
    assert bs.call(100, 100, 0.05, 0.2, 1.0) == pytest.approx(10.4506, abs=5e-4)


def test_call_greeks_match_numerical_derivatives():
    assert bs.call_delta(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: bs.call(s, K, r, sig, T), S0, 1e-4), rel=1e-7
    )
    assert bs.call_gamma(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: bs.call_delta(s, K, r, sig, T), S0, 1e-4), rel=1e-6
    )
    assert bs.call_vega(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: bs.call(S0, K, r, s, T), sig, 1e-5), rel=1e-6
    )


def test_digital_closed_form_greeks_match_numerical_derivatives():
    f = bs.digital_price
    assert bs.digital_delta(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: f(s, K, r, sig, T), S0, 1e-4), rel=1e-6
    )
    assert bs.digital_gamma(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: bs.digital_delta(s, K, r, sig, T), S0, 1e-4), rel=1e-5
    )
    assert bs.digital_vega(S0, K, r, sig, T) == pytest.approx(
        num_diff(lambda s: f(S0, K, r, s, T), sig, 1e-5), rel=1e-6
    )


@pytest.mark.parametrize("strike", [90.0, 100.0, 112.0])
def test_malliavin_digital_greeks_unbiased(strike):
    z = spawn(11, 1)[0].standard_normal(2_000_000)
    ests = g.lr_digital(z, S0, strike, r, sig, T)
    refs = (
        bs.digital_delta(S0, strike, r, sig, T),
        bs.digital_gamma(S0, strike, r, sig, T),
        bs.digital_vega(S0, strike, r, sig, T),
    )
    for e, ref in zip(ests, refs):
        m, se = g.mean_se(e)
        assert abs(m - ref) < 4.5 * se


def test_fd_variance_grows_as_bump_shrinks_while_malliavin_does_not_depend_on_it():
    """Theory: per-sample FD std scales like h^(-1/2) (delta) and h^(-3/2) (gamma) for a discontinuous payoff."""
    z = spawn(12, 1)[0].standard_normal(400_000)
    lr = g.lr_digital(z, S0, K, r, sig, T)
    small = g.fd_digital(z, S0, K, r, sig, T, h_rel=0.004)
    large = g.fd_digital(z, S0, K, r, sig, T, h_rel=0.016)
    assert small[0].std() / large[0].std() == pytest.approx(2.0, rel=0.25)  # (0.016/0.004)^(1/2)
    assert small[1].std() / large[1].std() == pytest.approx(8.0, rel=0.30)  # (0.016/0.004)^(3/2)
    # at a small bump the Malliavin estimators have far lower per-sample spread
    assert lr[0].std() < small[0].std() / 3
    assert lr[1].std() < small[1].std() / 20


@pytest.mark.slow
def test_barrier_lr_agrees_with_fd_and_lr_variance_grows_with_monitoring_dates():
    B = 130.0
    rng = spawn(13, 1)[0]
    stds = {}
    for n in (6, 24):
        z = rng.standard_normal((400_000, n))
        lr = g.lr_barrier(z, S0, K, B, r, sig, T)
        fd = g.fd_barrier(z, S0, K, B, r, sig, T, h_rel=0.01)  # small bump: bias negligible vs noise
        for a, b in zip(lr, fd):
            ma, sa = g.mean_se(a)
            mb, sb = g.mean_se(b)
            assert abs(ma - mb) < 5 * np.hypot(sa, sb)  # independent estimators of the same Greek agree
        stds[n] = lr[0].std()
    # first-step weight: variance ~ 1/dt, so std ~ sqrt(n). Quadrupling n should about double the std.
    assert stds[24] / stds[6] == pytest.approx(2.0, rel=0.25)
