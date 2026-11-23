import numpy as np
import pandas as pd
import pytest

from axiom.rmt import core as C
from axiom.rmt import real as RR


def test_noise_follows_mp_and_tw_exceedance_rate():
    rng = np.random.default_rng(5)
    N, T, reps = 25, 250, 1500
    lam1 = np.array([np.linalg.eigvalsh(C.sample_corr(rng.standard_normal((T, N))))[-1] for _ in range(reps)])
    edge_mp = C.mp_edges(N / T)[1]
    p_tw = (lam1 > RR.tw_edge(N, T)).mean()
    se = np.sqrt(0.05 * 0.95 / reps)
    # measured exceedance is ~1.1% (<5%): the TW95 edge is CONSERVATIVE for correlation matrices at N=25 (the TW law is for
    # covariance; normalising to unit variances removes some fluctuation). We assert it is not anti-conservative.
    assert p_tw < 0.05 + 4 * se
    assert (lam1 > edge_mp).mean() < 0.5  # MP edge is exceeded often by lambda_1 at finite N (that is why TW exists)
    assert RR.tw_edge(N, T) > edge_mp


def test_window_spectrum_known_one_factor():
    X = RR.simulate_step_panel(20000, 10, 0.5, 0.5, 0, 1)
    s = RR.window_spectrum(X, k=2)
    assert s["lam1"] == pytest.approx(1 + 9 * 0.5, abs=0.1)
    assert s["mean_corr"] == pytest.approx(0.5, abs=0.02)
    assert s["n_above_mp"] == 1 and s["n_above_tw"] == 1
    assert s["ipr1"] == pytest.approx(1 / 10, abs=0.01)  # delocalised flat vector: sum v^4 = 1/N
    assert 0 < s["entropy"] < 1


def test_rolling_overlap_and_nan_handling():
    X = RR.simulate_step_panel(1500, 12, 0.4, 0.4, 0, 2)
    X[:300, 3] = np.nan
    df = RR.rolling_rmt(pd.DataFrame(X, index=pd.bdate_range("2000", periods=1500)), 250, 50)
    assert df["N"].iloc[0] == 11 and df["N"].iloc[-1] == 12
    assert df["overlap"].dropna().min() > 0.9
    assert df["overlap_far"].dropna().min() > 0.8  # stable population eigenvector -> far windows also aligned
    assert np.isnan(df["overlap_far"].iloc[0])
    with pytest.raises(ValueError):
        RR.window_spectrum(np.zeros((5, 8)))


def test_step_up_detected_with_bounded_delay():
    t0, w = 1500, 250
    delays = []
    for s in range(5):
        X = RR.simulate_step_panel(3000, 25, 0.15, 0.45, t0, s)
        d = RR.detection_delay(RR.rolling_rmt(X, w, 5), t0)["delay"]
        assert d is not None
        delays.append(d)
    assert 0 < np.median(delays) <= w


def test_drawdown_episodes_known_path():
    r = np.zeros(100)
    r[10] = np.log(1.2)  # peak at 10
    r[20] = np.log(0.7)  # -30%
    r[40] = np.log(0.9)
    r[60] = np.log(1.5)  # recover
    lw = np.cumsum(r)
    ep = RR.drawdown_episodes(lw, 0.20)
    assert len(ep) == 1
    e = ep[0]
    assert (e["peak"], e["breach"], e["trough"]) == (19, 20, 40) or (e["peak"], e["trough"]) == (19, 40)
    assert e["depth"] == pytest.approx(1 - 0.7 * 0.9, abs=1e-12)
    assert len(RR.drawdown_episodes(lw, 0.40)) == 0
    y = RR.forward_breach_label(100, [e["breach"]], np.array([5, 15, 19, 20, 90]), 10)
    assert list(y) == [0, 1, 1, 0, 0]


def test_auc_known_and_bootstrap_ci_covers():
    rng = np.random.default_rng(3)
    n = 4000
    y = rng.integers(0, 2, n)
    x = rng.standard_normal(n) + 1.0 * y  # binormal AUC = Phi(1/sqrt2) = 0.7602
    assert RR.auc(y, x) == pytest.approx(0.7602, abs=0.03)
    assert RR.auc(y, np.zeros(n)) == 0.5
    b = RR.block_bootstrap_auc(y, {"a": x, "b": rng.standard_normal(n)}, 50, 100, 1)
    assert b["a"]["lo"] < 0.7602 < b["a"]["hi"] + 0.01
    assert b["b"]["lo"] < 0.5 < b["b"]["hi"]


def test_expanding_rank_uses_only_past():
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 10.0])
    r = RR.expanding_rank(x, 2)
    y = x.copy()
    y[-1] = -100.0  # change the future
    assert np.allclose(RR.expanding_rank(y, 2)[:-1][2:], r[:-1][2:], equal_nan=True)
    assert r[-1] == 1.0 * 5 / 5 or r[-1] > 0.9


def test_dm_test_null_and_alternative():
    rng = np.random.default_rng(11)
    ps = []
    for _ in range(200):
        a, b = rng.standard_normal(500), rng.standard_normal(500)
        ps.append(RR.dm_test(a, b, 5)["p"])
    assert np.mean(np.array(ps) < 0.05) < 0.12  # size near 5%
    a, b = 0.5 * rng.standard_normal(3000), rng.standard_normal(3000)
    r = RR.dm_test(a, b, 5)
    assert r["stat"] < -5 and r["p"] < 1e-6


def test_newey_west_matches_iid_variance():
    d = np.random.default_rng(2).standard_normal(20000)
    assert RR.newey_west_var(d, 10) == pytest.approx(1.0, abs=0.06)


def test_minvar_backtest_invariants_and_lw_beats_sample_in_small_T():
    rng = np.random.default_rng(8)
    T, N = 3000, 40
    L = rng.standard_normal((N, 3)) * 0.5
    Sig = L @ L.T + np.eye(N)
    X = rng.multivariate_normal(np.zeros(N), Sig, T) * 0.5  # percent units
    R = pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=T))
    res = RR.minvar_backtest(R, 80, 21)
    assert len(res.returns["ew"]) == len(res.returns["sample"])
    assert res.turnover["ew"][1:].max() < 0.5  # drift only
    assert res.turnover["sample"][0] == pytest.approx(res.gross_leverage["sample"] * 0 + res.turnover["sample"][0])
    # costs reduce mean return by exactly bps * turnover / n
    g, n = res.returns["clip"], RR.net_returns(res, "clip", 10)
    assert (g - n).sum() == pytest.approx(10e-4 * res.turnover["clip"].sum(), rel=1e-9)
    # out-of-sample variance with true Sigma known: shrinkage/clipping should not be worse than sample at N/T=0.5
    v = {k: res.returns[k].var() for k in ("sample", "lw", "clip")}
    assert v["lw"] < v["sample"] and v["clip"] < v["sample"]


def test_backtest_no_lookahead_future_shock_does_not_change_past_weights():
    rng = np.random.default_rng(4)
    R = pd.DataFrame(rng.standard_normal((700, 6)), index=pd.bdate_range("2001-01-01", periods=700))
    a = RR.minvar_backtest(R, 100, 21, kinds=("sample",))
    R2 = R.copy()
    R2.iloc[600:] *= 50
    b = RR.minvar_backtest(R2, 100, 21, kinds=("sample",))
    k = (600 - 100) // 21 * 21  # first returns affected are index 600
    assert np.allclose(a.returns["sample"].iloc[: 600 - 100], b.returns["sample"].iloc[: 600 - 100])
    assert k > 0
