"""E-backtests of VaR/ES, online conformal thresholds and QIS shrinkage: closed forms, simulated size and exact bounds."""

import math

import numpy as np
import pytest
from scipy import integrate, stats

from axiom.forecasting.online_conformal import conformal_pi, decaying_step_conformal, default_c_sat, tan_integrator
from axiom.portfolio.shrinkage import qis
from axiom.risk.ebacktest import _bet, e_backtest, e_values
from axiom.rmt import core, spectral

P = 0.975
VAR = float(stats.norm.ppf(P))
ES = float(stats.norm.pdf(VAR) / (1 - P))
METHODS = ("gree", "grel", "fixed")


# ------------------------------------------------------------------------------------------------ e-backtest


def test_e_values_have_mean_one_under_a_correct_forecast():
    assert e_values(np.array([VAR + 1, VAR]), VAR, None, P).tolist() == pytest.approx([40.0, 0.0])
    mean = integrate.quad(lambda x: float(e_values(x, VAR, ES, P)) * stats.norm.pdf(x), VAR, 12)[0]
    assert mean == pytest.approx(1.0, abs=1e-7)
    # A correct VaR with too low an ES has mean above one, too high an ES below one.
    for es, sign in ((ES - 0.1, 1), (ES + 0.1, -1)):
        m = integrate.quad(lambda x, es=es: float(e_values(x, VAR, es, P)) * stats.norm.pdf(x), VAR, 12)[0]
        assert sign * (m - 1) > 0.1


def _reference(x, z, r, method, gamma, lam, window):
    """Definition written as a plain loop over scalars."""
    def e(v, zz, rr):
        if rr is None:
            return 1 / (1 - P) if v > zz else 0.0
        return max(v - zz, 0.0) / ((1 - P) * (rr - zz))

    m, out, bets = 1.0, [], []
    for t in range(len(x)):
        past = range(max(0, t - (window or t)), t)
        if method == "gree":
            d = [e(x[s], z[s], None if r is None else r[s]) - 1 for s in past]
        else:
            d = [e(x[s], z[t], None if r is None else r[t]) - 1 for s in past]
        den = sum(v * v for v in d)
        b = lam if method == "fixed" else (min(max(sum(d) / den, 0.0), gamma) if den > 0 else 0.0)
        m *= 1 - b + b * e(x[t], z[t], None if r is None else r[t])
        out.append(m)
        bets.append(b)
    return np.array(out), np.array(bets)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("window", [None, 40])
@pytest.mark.parametrize("target", ["var", "es"])
def test_e_process_matches_a_scalar_reference(method, window, target):
    rng = np.random.default_rng(1)
    sd = np.exp(np.cumsum(rng.normal(0, 0.05, 200)))
    x, z, r = 1.5 * sd * rng.standard_normal(200), VAR * sd, ES * sd if target == "es" else None
    res = e_backtest(x, z, r, P, method, window=window)
    m, bets = _reference(x, z, r, method, 0.5, 0.01, window)
    np.testing.assert_allclose(res["lambdas"], bets, atol=1e-10)
    np.testing.assert_allclose(res["e_process"], m, rtol=1e-8)
    for c, i in res["first_crossing"].items():
        hits = np.flatnonzero(m >= c)
        assert i == (hits[0] if hits.size else None)
    assert res["p_value"] == pytest.approx(1 / max(1, m.max()))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("window", [None, 50])
def test_bets_do_not_depend_on_the_present_loss_or_the_future(method, window):
    rng = np.random.default_rng(2)
    n, k = 300, 180
    x, sd = 1.4 * rng.standard_normal(n), np.exp(rng.normal(0, 0.2, n))
    x2, sd2 = x.copy(), sd.copy()
    x2[k:] = 50.0 * rng.standard_normal(n - k)  # loss k itself changes
    sd2[k + 1:] *= 3.0  # the forecast for k is known when bet k is placed, later ones are not
    a = e_backtest(x, VAR * sd, ES * sd, P, method, window=window)
    b = e_backtest(x2, VAR * sd2, ES * sd2, P, method, window=window)
    # not bit for bit: vectorised sums can differ in the last digit between platforms
    np.testing.assert_allclose(a["lambdas"][:k + 1], b["lambdas"][:k + 1], rtol=1e-12)
    np.testing.assert_allclose(a["log_e_process"][:k], b["log_e_process"][:k], rtol=1e-12, atol=1e-14)
    if method != "fixed":
        assert a["lambdas"][:k + 1].max() > 0
        assert not np.array_equal(a["lambdas"][k + 1:], b["lambdas"][k + 1:])


def test_growth_bet_is_near_the_exact_optimum_for_small_deviations():
    e = 1 + np.random.default_rng(3).normal(0.004, 0.1, 5000)
    grid = np.linspace(0, 1, 2001)
    best = grid[np.argmax([np.log(1 - g + g * e).mean() for g in grid])]
    assert _bet(e, 1.0) == pytest.approx(best, abs=0.02)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("target", ["var", "es"])
def test_ville_bound_under_a_correct_forecast(method, target):
    reps = 400
    rng = np.random.default_rng(4)
    r = ES if target == "es" else None
    res = [e_backtest(rng.standard_normal(250), VAR, r, P, method) for _ in range(reps)]
    for c in (2, 5, 10):
        rate = np.mean([x["first_crossing"][c] is not None for x in res])
        assert rate <= 1 / c + 3 * math.sqrt((1 / c) * (1 - 1 / c) / reps)


def test_fixed_bet_process_has_mean_one_under_a_correct_forecast():
    rng = np.random.default_rng(5)
    m = np.array([e_backtest(rng.standard_normal(100), VAR, ES, P, "fixed")["e_process"][-1] for _ in range(4000)])
    assert abs(m.mean() - 1) < 4 * m.std() / math.sqrt(m.size)


@pytest.mark.parametrize("method", ["gree", "grel"])
def test_power_against_under_forecast_risk_and_none_against_over_forecast(method):
    rng = np.random.default_rng(6)
    x = rng.standard_normal((60, 500))
    low = [e_backtest(1.4 * v, VAR, ES, P, method)["first_crossing"][10] is not None for v in x]
    high = [e_backtest(0.7 * v, VAR, ES, P, method)["first_crossing"][10] is not None for v in x]
    assert np.mean(low) > 0.9
    assert np.mean(high) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_es_equal_to_var_is_counted_and_never_nan(method):
    x = np.random.default_rng(7).standard_normal(300)
    r = np.full(300, ES)
    r[100:200] = VAR
    x[100:200] = np.minimum(x[100:200], VAR)
    calm = e_backtest(x, VAR, r, P, method)
    assert calm["n_es_equal_var"] == 100 and calm["n_infinite"] == 0
    assert np.all(calm["e_values"][100:200] == 1.0)  # 0/0 = 1: no evidence, the process stands still
    np.testing.assert_allclose(np.diff(calm["log_e_process"][100:200]), 0, atol=1e-12)
    x[:5], x[150] = 3.0, 4.0  # early exceedances make every rule bet
    hit = e_backtest(x, VAR, r, P, method)
    assert hit["n_infinite"] == hit["n_infinite_bet"] == 1
    assert np.all(np.isposinf(hit["e_process"][150:])) and np.isfinite(hit["e_process"][:150]).all()
    assert hit["p_value"] == 0.0
    for v in (hit["e_process"], hit["log_e_process"], hit["lambdas"]):
        assert not np.isnan(v).any()


def test_infinite_e_value_without_a_bet_leaves_the_process_unchanged():
    x = np.zeros(20)
    x[0] = 5.0  # the first bet is always 0
    res = e_backtest(x, 1.0, 1.0, P)
    assert res["n_infinite"] == 1 and res["n_infinite_bet"] == 0
    assert np.all(res["e_process"] == 1.0) and np.all(res["lambdas"][1:] == 0.5)


def test_ruin_is_absorbing():
    r = np.array([2.0, 2.0, 1.0])
    res = e_backtest([1.5, 0.0, 5.0], 1.0, r, P, "fixed", lam=1.0)  # infinite e-value after M reached 0
    assert res["e_process"].tolist() == pytest.approx([20.0, 0.0, 0.0])
    assert res["max_e"] == pytest.approx(20.0)


def test_long_runs_stay_in_log_space():
    x = 2.0 * np.random.default_rng(8).standard_normal(100_000)
    res = e_backtest(x, VAR, ES, P)
    assert np.isfinite(res["log_e_process"]).all() and res["max_log_e"] > 1000
    assert np.isposinf(res["max_e"]) and res["n_infinite"] == 0
    calm = e_backtest(-np.abs(x), VAR, ES, P, "fixed", lam=0.5)
    assert calm["log_e_process"][-1] == pytest.approx(100_000 * math.log(0.5))


def test_e_backtest_rejects_bad_input():
    x = np.zeros(5)
    with pytest.raises(ValueError, match="index 3"):
        e_backtest(x, 1.0, [2, 2, 2, 0.5, 2])
    for args, kw in (((x, np.nan), {}), (([0, np.nan], 1.0), {}), ((x, [1.0, 2.0]), {}), (([], 1.0), {}),
                     ((x, 1.0), {"level": 1.0}), ((x, 1.0), {"method": "x"}), ((x, 1.0), {"window": 0}),
                     ((x, 1.0), {"gamma": 0.0}), ((x, 1.0), {"lam": 1.5})):
        with pytest.raises(ValueError):
            e_backtest(*args, **kw)


# ------------------------------------------------------------------------------------------------ online conformal


def _adaptive(rule, n, lo, hi):
    """Greedy adversary: sees each threshold, then misses while errors are too many and covers while they are too few."""
    s, excess = [], 0.0
    for _ in range(n):
        q = rule(s + [0.0])["q"][-1]
        high = excess >= 0
        s.append(hi if high else lo)
        excess += float(s[-1] > q) - 0.1
    return np.array(s)


def _sequences(lo, hi, n=2000):
    rng = np.random.default_rng(9)
    t = np.arange(n)
    return [np.full(n, hi), np.full(n, lo), np.where(t % 2, lo, hi), np.where(t < n // 2, lo, hi), np.where(t < n // 2, hi, lo),
            np.where((t // 100) % 2, hi, lo), np.where(t % 10, lo, hi), np.linspace(lo, hi, n), rng.uniform(lo, hi, n)]


def _gaps(res, alpha):
    c = res["covered"][res["start"]:]
    return np.abs(np.cumsum(1 - c - alpha))  # |sum(err - alpha)| for every horizon


@pytest.mark.parametrize("eta", [0.05, 0.5, 3.0])
def test_fixed_step_coverage_bound_holds_for_every_horizon(eta):
    b = 2.0

    def rule(s):
        return conformal_pi(s, 0.1, eta=eta, k_i=0.0, burn_in=0)

    for s in [*_sequences(-b, b), _adaptive(rule, 200, -b, b)]:
        res = rule(s)
        assert np.all(_gaps(res, 0.1) <= (b + eta) / eta + 1e-9)
        assert abs(res["coverage"] - 0.9) <= res["coverage_bound"] + 1e-12
        assert res["n_infinite"] == 0


@pytest.mark.parametrize("epsilon", [0.05, 0.3])
def test_decaying_step_coverage_bound_holds_for_every_horizon(epsilon):
    B, eta0 = 1.0, 0.5

    def rule(s):
        return decaying_step_conformal(s, 0.1, eta0, epsilon)

    for s in [*_sequences(0.0, B), _adaptive(rule, 200, 0.0, B)]:
        res = rule(s)
        eta_t = eta0 * np.arange(1, s.size + 1.0) ** (-0.5 - epsilon)
        assert np.all(_gaps(res, 0.1) <= (B + eta0) / eta_t + 1e-9)
        assert abs(res["coverage"] - 0.9) <= res["coverage_bound"] + 1e-12


def test_integrator_coverage_bound_holds_for_unbounded_scores():
    n, c_sat = 2000, 0.6
    t = np.arange(1, n + 1.0)
    explode = 1e3 * np.exp(t / 100)  # outruns any fixed step
    seqs = [explode, -explode, np.where((t // 200) % 2, explode, -explode)]
    for s in seqs:
        res = conformal_pi(s, 0.1, eta=0.1, k_i=1.0, c_sat=c_sat, burn_in=0)
        assert not np.isnan(res["q"]).any()
        for T in (50, 500, n):
            bound = conformal_pi(s[:T], 0.1, eta=0.1, k_i=1.0, c_sat=c_sat, burn_in=0)["coverage_bound"]
            assert _gaps(res, 0.1)[T - 1] / T <= bound + 1e-12
    assert conformal_pi(explode, 0.1, eta=0.1, k_i=1.0, c_sat=c_sat, burn_in=0)["n_infinite"] > 0
    plain = conformal_pi(explode, 0.1, eta=0.1, k_i=0.0, burn_in=0)
    assert plain["coverage"] == 0.0  # without the integrator the tracker never catches up


def test_infinite_thresholds_last_one_step_and_decide_the_error():
    res = conformal_pi(np.full(400, 1e6), 0.1, eta=0.1, k_i=1.0, c_sat=0.2, burn_in=0)
    inf = np.isposinf(res["q"])
    assert res["n_infinite"] == inf.sum() > 0
    assert np.all(res["covered"][inf] == 1.0) and np.all(res["covered"][~inf] == 0.0)
    assert np.isfinite(res["q"][np.flatnonzero(inf)[0]:]).any()  # finite again afterwards
    low = conformal_pi(np.full(400, -1e6), 0.9, eta=0.1, k_i=1.0, c_sat=0.2, burn_in=0)
    neg = np.isneginf(low["q"])
    assert neg.any() and np.all(low["covered"][neg] == 0.0)


def test_tan_integrator_values_and_saturation():
    assert tan_integrator(5.0, 1, 2.0, 1.0) == 0.0  # log 1 = 0
    assert tan_integrator(3.0, 10, 2.0, 1.0) == pytest.approx(2 * math.tan(0.3 * math.log(10)))
    edge = math.pi / 2 * 10 / math.log(10)
    assert tan_integrator(edge * 1.001, 10, 2.0, 1.0) == math.inf
    assert tan_integrator(-edge * 1.5, 10, 2.0, 1.0) == -math.inf  # beyond the pole tan would change sign
    assert tan_integrator(-edge * 1.5, 10, 0.0, 1.0) == 0.0
    assert default_c_sat(1000) == pytest.approx(2 / math.pi * (1 - 1 / math.log(1000)))


def test_thresholds_use_past_scores_only():
    rng = np.random.default_rng(10)
    s = np.abs(rng.standard_normal(600))
    s2 = s.copy()
    k = 350
    s2[k:] = 100 * rng.random(600 - k)
    for rule in (lambda v: conformal_pi(v, 0.1), lambda v: conformal_pi(v, 0.1, eta=0.05, k_i=0.0),
                 lambda v: decaying_step_conformal(v, 0.1, 1.0, 0.1)):
        a, b = rule(s)["q"], rule(s2)["q"]
        np.testing.assert_array_equal(a[:k + 1], b[:k + 1])
        assert not np.array_equal(a[k + 1:], b[k + 1:])
    # With the planned horizon fixed, extending the stream does not revise earlier thresholds.
    np.testing.assert_array_equal(conformal_pi(s[:k], 0.1, horizon=500)["q"], conformal_pi(s, 0.1, horizon=500)["q"][:k])


def test_burn_in_is_not_scored_and_coverage_recovers_after_a_volatility_jump():
    rng = np.random.default_rng(11)
    s = np.abs(rng.standard_normal(3000)) * np.where(np.arange(3000) < 1500, 1.0, 5.0)
    res = conformal_pi(s, 0.1, burn_in=100)
    assert np.isnan(res["q"][:100]).all() and np.isnan(res["covered"][:100]).all()
    assert np.isfinite(res["covered"][100:]).all() and res["n_scored"] == 2900
    assert res["coverage"] == pytest.approx(0.9, abs=0.02)
    assert res["covered"][1600:].mean() == pytest.approx(0.9, abs=0.02)
    static = np.quantile(s[:1500], 0.9)
    assert (s[1600:] <= static).mean() < 0.4  # a frozen threshold fails


def test_decaying_step_converges_for_iid_scores_and_fixed_step_does_not():
    s = np.random.default_rng(12).random(40_000)
    dec = decaying_step_conformal(s, 0.1, 1.0, 0.1)["q"][-5000:]
    fix = conformal_pi(s, 0.1, eta=0.1, k_i=0.0, burn_in=0)["q"][-5000:]
    assert abs(dec.mean() - 0.9) < 0.01 and dec.std() < 0.02
    assert fix.std() > 3 * dec.std()


def test_conformal_rejects_bad_input():
    s = np.ones(50)
    calls = [lambda: conformal_pi([1.0, np.nan], 0.1, burn_in=1), lambda: conformal_pi(s, 0.0, burn_in=10), lambda: conformal_pi(s, 0.1),
             lambda: conformal_pi(s, 0.1, burn_in=0), lambda: conformal_pi(s, 0.1, eta=-1.0, burn_in=10),
             lambda: conformal_pi(s, 0.1, c_sat=0.0, burn_in=10), lambda: decaying_step_conformal(s, 0.1, 1.0, 0.5),
             lambda: decaying_step_conformal(s, 0.1, 0.0, 0.1), lambda: decaying_step_conformal([], 0.1, 1.0, 0.1)]
    for call in calls:
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------------------------------------ QIS


def _qis_reference(X):
    """The published formulas as scalar loops."""
    Y = X - X.mean(0)
    n, p = len(X) - 1, X.shape[1]
    lam, U = np.linalg.eigh(Y.T @ Y / n)
    m, c = min(p, n), p / n
    x = [1 / v for v in lam[p - m:]]
    h = min(c**2, c**-2) ** 0.35 / p**0.35
    d = [1 / ((c - 1) * sum(x) / m)] * (p - n) if p > n else []
    for xj in x:
        th = sum(xi * (xi - xj) / ((xi - xj) ** 2 + h**2 * xi**2) for xi in x) / m
        hh = sum(h * xi**2 / ((xi - xj) ** 2 + h**2 * xi**2) for xi in x) / m
        a = th**2 + hh**2
        d.append(1 / ((1 - c) ** 2 * xj + 2 * c * (1 - c) * xj * th + c**2 * xj * a) if p <= n else 1 / (xj * a))
    d = np.array(d)
    return (U * (d * lam[p - m:].sum() / d.sum())) @ U.T


SHAPES = [(12, 9), (9, 20), (11, 10), (12, 10), (10, 10), (200, 5), (60, 1), (3, 30)]


@pytest.mark.parametrize("shape", SHAPES)
def test_qis_reference_trace_definiteness_and_rotation(shape):
    rng = np.random.default_rng(13)
    N, p = shape
    X = rng.standard_normal(shape) * np.linspace(0.5, 3, p) + 1.0
    E = qis(X)
    S = np.atleast_2d(np.cov(X, rowvar=False))
    np.testing.assert_allclose(E, _qis_reference(X), rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(E, E.T)
    assert np.trace(E) == pytest.approx(np.trace(S), rel=1e-10)
    assert np.linalg.eigvalsh(E)[0] > 0
    Q = np.linalg.qr(rng.standard_normal((p, p)))[0]
    np.testing.assert_allclose(qis(X @ Q), Q.T @ E @ Q, atol=1e-8)
    np.testing.assert_allclose(qis(7.0 * X), 49.0 * E, rtol=1e-8, atol=1e-8)


def test_qis_is_close_to_the_sample_covariance_when_p_over_n_is_tiny():
    rng = np.random.default_rng(14)
    rel = []
    for n in (200, 20_000):
        X = rng.standard_normal((n, 5)) * [1, 2, 3, 4, 5]
        S = np.cov(X, rowvar=False)
        rel.append(np.linalg.norm(qis(X) - S) / np.linalg.norm(S))
    assert rel[1] < 1e-3 and rel[1] < rel[0]


def _draw(rng, lam, n):
    p = lam.size
    Q = np.linalg.qr(rng.standard_normal((p, p)))[0]
    return (rng.standard_normal((n, p)) * np.sqrt(lam)) @ Q.T, (Q * lam) @ Q.T


@pytest.mark.parametrize("n", [50, 200, 1000])
def test_qis_beats_the_sample_covariance_and_nears_the_oracle_on_a_spiked_spectrum(n):
    rng = np.random.default_rng(15)
    lam = np.ones(100)
    lam[:3] = 25, 10, 5
    ours, sample, oracle = 0.0, 0.0, 0.0
    for _ in range(10):
        X, Sig = _draw(rng, lam, n + 1)
        S = np.cov(X, rowvar=False)
        U = np.linalg.eigh(S)[1]
        best = (U * np.einsum("ij,ik,kj->j", U, Sig, U)) @ U.T  # best estimate with sample eigenvectors
        ours, sample, oracle = (a + np.sum((E - Sig) ** 2) for a, E in ((ours, qis(X)), (sample, S), (oracle, best)))
    assert ours < 0.6 * sample
    assert oracle <= ours < 1.6 * oracle


def test_qis_against_the_existing_shrinkers():
    """No estimator wins everywhere: linear shrinkage wins near a scaled identity, nonlinear on dispersed spectra."""
    def losses(lam, n):
        rng = np.random.default_rng(16)
        tot = np.zeros(4)
        for _ in range(8):
            X, Sig = _draw(rng, lam, n + 1)
            sd = X.std(0, ddof=1)
            clip = core.clip_denoise(core.sample_corr(X), n + 1) * np.outer(sd, sd)
            tot += [np.sum((E - Sig) ** 2) for E in (qis(X), core.ledoit_wolf(X)[0], spectral.lw_nonlinear_shrink(X), clip)]
        return tot

    q, lw, nl, clip = losses(np.repeat([1.0, 3.0, 10.0], [20, 40, 40]), 200)
    assert q < 0.95 * lw and q < 0.5 * clip and q == pytest.approx(nl, rel=0.05)
    q, lw, nl, _ = losses(np.ones(100), 200)
    assert lw < 0.5 * q


def test_qis_at_p_equal_n_is_accurate_in_frobenius_loss_but_unsafe_to_invert():
    rng = np.random.default_rng(17)

    def run(n):
        frob, ratio = [], []
        for _ in range(20):
            E = qis(rng.standard_normal((n + 1, 60)))
            w = core.min_variance_weights(E)
            frob.append(np.sum((E - np.eye(60)) ** 2) / 60)
            ratio.append(60 * w @ w)  # variance relative to the optimal portfolio
        return np.mean(frob), np.median(ratio)

    f, r = run(60)
    assert f < 0.2 and r > 2
    assert run(120)[1] < 1.1


def test_qis_rejects_degenerate_input():
    X = np.random.default_rng(18).standard_normal((40, 5))
    flat = X.copy()
    flat[:, 2] = 0.1
    with pytest.raises(ValueError, match=r"without variation: \[2\]"):
        qis(flat)
    with pytest.raises(ValueError, match=r"without variation: \[2\]"):
        qis(flat[:4])  # also for p > n
    with pytest.raises(ValueError, match="rank"):
        qis(np.column_stack([X, X[:, 0]]))
    assert np.linalg.eigvalsh(qis(flat, demean=False))[0] > 0  # a known-zero mean makes a constant column informative
    for bad in (X[:, 0], X[:2], X * np.nan):
        with pytest.raises(ValueError):
            qis(bad)
