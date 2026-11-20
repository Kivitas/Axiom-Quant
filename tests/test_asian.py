import numpy as np
import pytest

from axiom.core.rng import spawn
from axiom.mc.qmc import incremental_matrix
from axiom.pricing.asian import asian_payoffs, control_variate, geometric_asian_call

S0, K, r, sig, T, n = 100.0, 100.0, 0.05, 0.2, 1.0, 12


def test_geometric_closed_form_matches_large_mc():
    z = spawn(21, 1)[0].standard_normal((1_000_000, n))
    _, geo = asian_payoffs(z, incremental_matrix(n, T), S0, K, r, sig, T)
    exact = geometric_asian_call(S0, K, r, sig, T, n)
    assert abs(geo.mean() - exact) < 4.5 * geo.std(ddof=1) / np.sqrt(len(geo))


def test_geometric_with_one_date_equals_black_scholes():
    from axiom.pricing import bs

    assert geometric_asian_call(S0, K, r, sig, T, 1) == pytest.approx(bs.call(S0, K, r, sig, T), rel=1e-12)


def test_control_variate_reduces_variance_and_stays_consistent():
    rng = spawn(22, 1)[0]
    z = rng.standard_normal((200_000, n))
    arith, geo = asian_payoffs(z, incremental_matrix(n, T), S0, K, r, sig, T)
    exact = geometric_asian_call(S0, K, r, sig, T, n)
    est, beta = control_variate(arith, geo, exact)
    plain_se = arith.std(ddof=1) / np.sqrt(len(arith))
    resid = arith - beta * (geo - exact)
    cv_se = resid.std(ddof=1) / np.sqrt(len(arith))
    assert cv_se < plain_se / 5
    assert abs(est - arith.mean()) < 4.5 * plain_se
    assert 0.9 < beta < 1.1
