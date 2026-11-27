"""Strategy-robustness lab (rb_* analyses) and the risk simulators (risk_of_ruin_sim, kelly_sim), validated on data with known truth.
All series are seeded TEST DATA built here, not app content.

NOTE: axiom.app.analyses must be imported BEFORE axiom.app.analyses_portfolio (the pack is auto-discovered by analyses)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from axiom.app import analyses, simlab  # `analyses` first: it must load before the packs
from axiom.app import analyses_portfolio as ap
from axiom.app import simlab_risk as sr
from axiom.app.analyses import ANALYSES, Resolved, validate_params
from axiom.app.server import create_app
from axiom.app.state import InvalidInputError
from axiom.backtest import validation as val

PPY = 252


def series(x, name="x") -> Resolved:
    return Resolved([name], pd.DataFrame({name: np.asarray(x, float)}, index=pd.bdate_range("2010-01-01", periods=len(x))), [], [], True)


def run(aid, res, **params):
    a = ANALYSES[aid]
    return analyses.clean(a.fn(res, validate_params(a.params, params)))


def kvt(out, i=0):
    return {r[0]: r[1] for r in out["tables"][i]["rows"]}


def ar1(n, phi, seed, sd=0.01, mu=0.0):
    r = np.random.default_rng(seed)
    z = sd * r.standard_normal(n)
    x = np.empty(n)
    x[0] = z[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + z[t]
    return x + mu


def ar1_paths(M, n, phi, seed, sd=0.01):
    z = sd * np.random.default_rng(seed).standard_normal((M, n))
    x = np.empty((M, n))
    x[:, 0] = z[:, 0]
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + z[:, t]
    return x


def test_simulators_register_through_simlab_and_runs_are_watermarked():
    assert {"risk_of_ruin_sim", "kelly_sim"} <= set(simlab.SIMULATORS)
    assert {s.id for s in sr.SIMULATORS_EXT} == {"risk_of_ruin_sim", "kelly_sim"}
    for s in sr.SIMULATORS_EXT:
        assert s.needs_dataset is False and s.meta()["accepts_dataset"] is False
    c = TestClient(create_app())
    metas = {m["id"]: m for m in c.get("/api/simlab/simulators").json()}
    assert not metas["kelly_sim"]["needs_dataset"] and "risk_of_ruin_sim" in metas
    small = {"risk_of_ruin_sim": {"n_paths": 200, "n_trades": 50}, "kelly_sim": {"n_paths": 200, "n_bets": 50}}
    for sid in ("risk_of_ruin_sim", "kelly_sim"):
        r = c.post("/api/simlab/run", json={"simulator": sid, "params": small[sid], "seed": 3})
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["watermark"] == "SIMULATION - not market data" and j["result"]["watermark"] == j["watermark"]
        assert j["provenance"][0]["kind"] == "simulation" and j["provenance"][0]["on_real_data"] is False
        assert j["result"]["tables"] and j["result"]["text"]
        again = c.post("/api/simlab/run", json={"simulator": sid, "params": small[sid], "seed": 3}).json()
        assert again["result"]["tables"] == j["result"]["tables"]  # deterministic given the seed
    bad = c.post("/api/simlab/run", json={"simulator": "kelly_sim", "params": {}, "seed": 1, "dataset_id": "ds_x"})
    assert bad.status_code in (400, 422) and "typed parameters only" in bad.text
    noedge = c.post("/api/simlab/run", json={"simulator": "kelly_sim", "params": {"p_win": 0.4, "payout": 1.0}, "seed": 1})
    assert noedge.status_code in (400, 422) and "no edge" in noedge.text


# ------------------------------------------------------------------------------------------------ bootstrap intervals
def iid_gen(rng, n):
    return np.expm1(0.0004 + 0.01 * rng.standard_normal(n))  # simple returns of iid normal log returns


def test_bootstrap_coverage_on_iid_data_with_known_truth():
    ppy, n, B, reps = PPY, 500, 300, 150
    big = iid_gen(np.random.default_rng(99), 3_000_000)
    truth = {"sharpe": big.mean() / big.std() * math.sqrt(ppy), "cagr": math.exp(0.0004 * ppy) - 1.0}
    truth["max_drawdown"] = float(ap.metrics_rows(np.array([iid_gen(np.random.default_rng(5000 + i), n) for i in range(3000)]), ppy)["max_drawdown"].mean())
    hit = {k: 0 for k in truth}
    for s in range(reps):
        r = iid_gen(np.random.default_rng(s), n)
        idx = ap.boot_indices(n, B, "stationary", n ** (1 / 3), np.random.default_rng(1000 + s))
        bs = ap.metrics_rows(r[idx], ppy)
        for k in truth:
            lo, hi = np.quantile(bs[k], [0.05, 0.95])
            hit[k] += lo <= truth[k] <= hi
    cov = {k: v / reps for k, v in hit.items()}
    # nominal 90%, binomial s.e. = 2.5%: demand >= 80% (4 s.e. below). Max drawdown is the weakest metric (stated limitation).
    assert all(c >= 0.80 for c in cov.values()), cov


def test_bootstrap_se_of_sharpe_matches_asymptotic_formula_on_iid_normal():
    n = 4000
    r = 0.0006 + 0.01 * np.random.default_rng(3).standard_normal(n)  # simple returns, normal
    out = run("rb_bootstrap", series(r), input_kind="return", seed=1, n_boot=2000, method="iid")
    row = out["tables"][0]["rows"][0]
    sr_hat = r.mean() / r.std(ddof=1)
    se_true = math.sqrt((1 + 0.5 * sr_hat**2) / n) * math.sqrt(PPY)  # Lo (2002), iid normal
    assert row[4] == pytest.approx(se_true, rel=0.08)
    assert row[1] == pytest.approx(sr_hat * math.sqrt(PPY), rel=1e-12)
    assert row[2] < row[1] < row[3]


def test_block_bootstrap_recovers_ar1_sampling_uncertainty_that_iid_bootstrap_misses():
    phi, n, ppy = 0.6, 1500, PPY
    paths = ar1_paths(3000, n, phi, seed=7, sd=0.01) + 0.0003
    truth_se = metrics_se(paths, ppy)  # Monte-Carlo s.d. of the Sharpe estimator across independent AR(1) samples
    x = ar1(n, phi, seed=11) + 0.0003
    se_block = run("rb_bootstrap", series(x), input_kind="return", seed=2, n_boot=1500, method="stationary", block_length=25.0)["tables"][0]["rows"][0][4]
    se_iid = run("rb_bootstrap", series(x), input_kind="return", seed=2, n_boot=1500, method="iid")["tables"][0]["rows"][0][4]
    assert se_block == pytest.approx(truth_se, rel=0.2)  # one sample path: allow 20% (the estimator of the s.e. itself is noisy)
    assert se_iid < 0.7 * truth_se  # iid bootstrap ignores the autocorrelation and understates the uncertainty (true ratio is 0.5)
    cb = run("rb_bootstrap", series(x), input_kind="return", seed=2, n_boot=1500, method="circular_block", block_length=25.0)["tables"][0]["rows"][0][4]
    assert cb == pytest.approx(truth_se, rel=0.25)


def metrics_se(R, ppy):
    return float(ap.metrics_rows(R, ppy)["sharpe"].std(ddof=1))


def test_psr_dsr_numbers_follow_published_formulas_and_deflate_with_trials():
    r = ar1(1200, 0.0, 4, mu=0.0005)
    out = run("rb_bootstrap", series(r), input_kind="return", n_boot=100, n_trials=1, sr_benchmark=0.0)
    s = kvt(out, 1)
    sr1 = r.mean() / r.std(ddof=1)
    skew, kurt = stats.skew(r, bias=True), stats.kurtosis(r, fisher=False, bias=True)
    psr = stats.norm.cdf(sr1 * math.sqrt(len(r) - 1) / math.sqrt(1 - skew * sr1 + (kurt - 1) / 4 * sr1**2))
    assert s["PSR: P(true Sharpe > 0.0 ann.)"] == pytest.approx(psr, rel=1e-12)
    assert s["Deflated Sharpe ratio (probability the Sharpe beats that max)"] == pytest.approx(psr, rel=1e-12)  # 1 trial: DSR = PSR(0)
    dsr = [kvt(run("rb_bootstrap", series(r), input_kind="return", n_boot=100, n_trials=k, trials_sharpe_std=0.5), 1)
           ["Deflated Sharpe ratio (probability the Sharpe beats that max)"] for k in (1, 10, 100, 1000)]
    assert all(a > b for a, b in zip(dsr, dsr[1:]))  # more trials -> larger expected max -> lower DSR
    # expected max Sharpe against the exact normal order statistic (existing validated code), with the user's typed dispersion
    k100 = kvt(run("rb_bootstrap", series(r), input_kind="return", n_boot=100, n_trials=100, trials_sharpe_std=0.5), 1)
    sd_pp = 0.5 / math.sqrt(PPY)
    assert k100["expected max Sharpe of that many null trials (ann.)"] / math.sqrt(PPY) == pytest.approx(
        sd_pp * val.exact_expected_max_normal(100), rel=0.03)  # Bailey-Lopez de Prado approximation vs exact E[max of 100 N(0,1)]
    assert any("number of strategy variants" in t for t in out["text"])
    # a noise series found as the best of many trials must NOT look significant after deflation
    noise = ar1(1000, 0.0, 8, mu=0.0)
    assert kvt(run("rb_bootstrap", series(noise), input_kind="return", n_boot=100, n_trials=500, trials_sharpe_std=1.0), 1)[
        "Deflated Sharpe ratio (probability the Sharpe beats that max)"] < 0.05


def test_rule_returns_come_from_strategy_module_and_buy_hold_matches_price_returns():
    c = 100 * np.exp(np.cumsum(ar1(600, 0.0, 6, mu=0.0004)))
    sp = ap.strategy_params({"rule": "buy_hold", "rule_params": "", "fee_bps": 5.0, "slippage_bps": 5.0, "allow_short": False, "periods_per_year": 252})
    r, bt = ap.run_rule_returns(c, sp)
    pr = c[1:] / c[:-1] - 1.0
    assert np.allclose(r[2:], pr[1:], atol=1e-12)  # fully invested from the first fill: bar returns equal price returns
    assert r[0] == 0.0 and r[1] < pr[0] + 1e-12  # first fill pays costs
    out = run("rb_bootstrap", series(c), rule="sma_cross", rule_params='{"sma_fast": 10, "sma_slow": 40}', n_boot=200)
    assert any("sma_cross" in t for t in out["text"]) and len(out["tables"][0]["rows"]) == 3
    with pytest.raises(InvalidInputError, match="needs input_kind='price'"):
        run("rb_bootstrap", series(ar1(300, 0, 1)), input_kind="return", rule="sma_cross")
    with pytest.raises(InvalidInputError, match="sma_fast must be smaller"):
        run("rb_bootstrap", series(c), rule="sma_cross", rule_params='{"sma_fast": 60, "sma_slow": 40}')
    with pytest.raises(InvalidInputError, match="unknown parameter"):
        run("rb_bootstrap", series(c), rule="sma_cross", rule_params='{"nonsense": 1}')


# ------------------------------------------------------------------------------------------------ walk-forward
def test_fold_construction_purges_and_embargoes_correctly():
    n = 1000
    folds = ap.make_folds(n, "walk_forward", 5, 0.4, purge=7, embargo=3)
    starts = [te[0] for _, te in folds]
    assert starts[0] == 400 and all(te[-1] + 1 == folds[i + 1][1][0] for i, (_, te) in enumerate(folds[:-1])) and folds[-1][1][-1] == n - 1
    for tr, te in folds:
        assert tr[0] == 0 and tr[-1] == te[0] - 7 - 1  # expanding, never touches the last `purge` bars before the test block
    pk = ap.make_folds(n, "purged_kfold", 5, 0.4, purge=7, embargo=3)
    assert len(pk) == 5
    for tr, te in pk:
        a, b = te[0], te[-1]
        banned = set(range(max(a - 7, 0), min(b + 7 + 3, n - 1) + 1))  # test labels reach `purge` bars ahead, then the embargo
        assert not banned & set(tr.tolist())  # purge before, embargo after
        assert set(tr.tolist()) | banned == set(range(n))  # nothing else removed
        assert len(set(tr.tolist()) & set(te.tolist())) == 0


def wf(c, **kw):
    return run("rb_walkforward", series(c), **kw)


def test_walk_forward_reports_configurations_and_degrades_on_a_random_walk():
    grid = '{"sma_fast": [5, 10, 20], "sma_slow": [50, 100, 150]}'
    deg, oos = [], []
    for seed in range(12):
        c = 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(seed).standard_normal(1500)))
        out = wf(c, grid=grid)
        s = kvt(out)
        assert s["configurations tried (valid)"] == 9 and s["grid combinations skipped as invalid"] == 0 and s["trials used for deflation"] == 9
        deg.append(s["degradation: in-sample minus out-of-sample Sharpe"])
        oos.append(s["pooled out-of-sample Sharpe (ann.)"])
        assert len(out["tables"][1]["rows"]) == 5  # five folds
    deg, oos = np.array(deg), np.array(oos)
    t = deg.mean() / (deg.std(ddof=1) / math.sqrt(len(deg)))
    assert deg.mean() > 0 and t > 2.0  # measured t = 2.9: the in-sample winner is selected on noise, so OOS falls short
    assert abs(oos.mean()) < 3 * oos.std(ddof=1) / math.sqrt(len(oos))  # no real edge exists: OOS Sharpe is not distinguishable from 0
    c = 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(0).standard_normal(1500)))
    out = wf(c, grid='{"sma_fast": [5, 60], "sma_slow": [50, 100]}', prior_trials=20)
    s = kvt(out)
    assert s["configurations tried (valid)"] == 3 and s["grid combinations skipped as invalid"] == 1  # fast=60 >= slow=50 is invalid
    assert s["trials used for deflation"] == 23 and s["prior configurations you say you tried elsewhere"] == 20
    assert any("configurations tried" in t for t in out["text"]) and any("biased upward" in t for t in out["text"])


def test_walk_forward_keeps_edge_when_a_real_trend_exists_and_purged_kfold_runs():
    grid = '{"sma_fast": [2, 3, 5], "sma_slow": [10, 20, 40]}'
    pooled, deg = [], []
    for seed in range(12):
        c = 100 * np.exp(np.cumsum(ar1(2000, 0.5, seed)))  # strongly autocorrelated returns: trend-following has a real edge
        s = kvt(wf(c, grid=grid, purge=10))
        pooled.append(s["pooled out-of-sample Sharpe (ann.)"])
        deg.append(s["degradation: in-sample minus out-of-sample Sharpe"])
    pooled, deg = np.array(pooled), np.array(deg)
    assert pooled.mean() / (pooled.std(ddof=1) / math.sqrt(len(pooled))) > 3  # measured t = 3.7 over these 12 seeds
    assert abs(deg.mean()) < 2.5 * deg.std(ddof=1) / math.sqrt(len(deg))  # a real edge does not degrade out of sample
    out = wf(100 * np.exp(np.cumsum(ar1(2000, 0.5, 1))), grid=grid, scheme="purged_kfold", purge=10, embargo=10)
    assert kvt(out)["folds"] == 5 and any("FUTURE data" in t for t in out["text"])
    with pytest.raises(InvalidInputError, match="grid"):
        wf(100 * np.exp(np.cumsum(ar1(300, 0.0, 1))), grid='{"fee_bps": [1, 2]}')


# ------------------------------------------------------------------------------------------------ trade Monte Carlo
def ruin_returns(p, n=2000, f=0.1):
    """Trades with EXACT win frequency p: +b (so that win multiplier = 1/loss multiplier) or -1; with fraction f the multiplier is 1+f*r."""
    b = (1 / (1 - f) - 1) / f  # 1 + f b = 1/(1-f)
    k = int(round(p * n))
    return np.array([b] * k + [-1.0] * (n - k)), f


def test_trade_mc_ruin_probability_matches_gamblers_ruin():
    p, f, K = 0.55, 0.1, 5
    r, _ = ruin_returns(p, 2000, f)
    ruin_level = 1 - (1 - f) ** K  # floor = 0.9^5: a skip-free walk in log-equity => exact P(ruin) = ((1-p)/p)^K
    out = run("rb_trade_mc", series(r), input_kind="return", source="returns_as_trades", n_paths=6000, n_trades=1500, fraction=f, ruin_level=ruin_level,
              seed=5)
    kvs = kvt(out, 1)
    got = next(v for k, v in kvs.items() if k.startswith("risk of ruin"))
    exact = ((1 - p) / p) ** K
    assert got == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / 6000))
    lo, hi = (float(x) for x in next(v for k, v in kvs.items() if "Wilson" in k).split(" to "))
    assert lo <= exact <= hi
    # terminal log-equity of resampled trades: E ln E_N = N * mean ln(1 + f r) (exact for iid resampling)
    E = ap.simulate_trade_paths(r, 4000, 300, f, 1.0, np.random.default_rng(1))
    g = np.log(E[:, -1])
    assert g.mean() == pytest.approx(300 * np.mean(np.log1p(f * r)), abs=4 * g.std(ddof=1) / math.sqrt(len(g)))
    # fan is ordered and starts at 1
    fan = out["series"][0]["columns"]
    assert all(a <= b + 1e-12 for a, b in zip(fan["p5"], fan["p50"])) and all(a <= b + 1e-12 for a, b in zip(fan["p50"], fan["p95"]))
    assert fan["p50"][0] == 1.0


def test_trade_mc_from_rule_trades_and_small_sample_warning():
    c = 100 * np.exp(np.cumsum(ar1(1500, 0.0, 3, mu=0.0003)))
    out = run("rb_trade_mc", series(c), rule="sma_cross", rule_params='{"sma_fast": 5, "sma_slow": 20}', n_paths=300, seed=2)
    n_tr = kvt(out, 0)["trades"]
    assert n_tr >= 10 and len(out["series"][0]["columns"]["p50"]) == n_tr + 1
    few = np.array([0.05, -0.03, 0.04, -0.02, 0.06, -0.01, 0.02, -0.04, 0.03, 0.01, -0.02, 0.05])
    o2 = run("rb_trade_mc", series(few), input_kind="return", source="returns_as_trades", n_paths=200)
    assert any("fewer than 30 trades" in t for t in o2["text"])  # 12 trades: allowed (>= 10) but flagged as unreliable


# ------------------------------------------------------------------------------------------------ Kelly
def test_kelly_empirical_equals_exact_bernoulli_solution():
    for p, b in ((0.6, 1.0), (0.55, 2.0), (0.4, 3.0)):
        n = 2000
        k = int(round(p * n))
        r = np.array([b] * k + [-1.0] * (n - k))
        exact = (p * b - (1 - p)) / b  # f* = p - q/b for a bet paying b per unit staked
        assert ap.kelly_empirical(r) == pytest.approx(exact, abs=1e-6)
    r = np.array([1.0] * 1200 + [-1.0] * 800)
    out = run("rb_kelly", series(r), input_kind="return", n_boot=300, fraction=0.5)
    s = kvt(out, 0)
    assert s["full Kelly, empirical (maximises mean log growth in YOUR sample)"] == pytest.approx(0.2, abs=1e-6)
    rows = {row[0]: row for row in out["tables"][1]["rows"]}
    g = lambda f: 0.6 * math.log1p(f) + 0.4 * math.log1p(-f)  # noqa: E731
    assert rows["1 x Kelly"][2] == pytest.approx(g(0.2), rel=1e-6)
    assert rows["0.5 x Kelly"][2] == pytest.approx(g(0.1), rel=1e-6)
    assert rows["1 x Kelly"][2] > rows["0.5 x Kelly"][2] > rows["0.25 x Kelly"][2] > 0
    assert any("WARNING: Kelly sizing" in t for t in out["text"])
    # Gaussian small-edge limit f* ~ mu / sigma^2
    x = 0.0008 + 0.01 * np.random.default_rng(1).standard_normal(5000)
    o2 = run("rb_kelly", series(x), input_kind="return", n_boot=200)
    s2 = kvt(o2, 0)
    assert s2["full Kelly, empirical (maximises mean log growth in YOUR sample)"] == pytest.approx(
        s2["full Kelly, Gaussian approximation mean/variance"], rel=0.03)
    # haircut: the lower-bound fraction is smaller and equals (mu - z se)/var
    mu, var = x.mean(), x.var(ddof=1)
    assert s2["estimation-error haircut: lower-bound Kelly using mean - 1.0 s.e."] == pytest.approx((mu - math.sqrt(var / len(x))) / var, rel=1e-9)
    assert s2["haircut ratio (lower-bound / full)"] < 1.0
    # no edge -> Kelly is zero
    o3 = run("rb_kelly", series(-np.abs(x) * 0 - 0.0005 + 0.01 * np.random.default_rng(2).standard_normal(5000)), input_kind="return", n_boot=100)
    assert kvt(o3, 0)["full Kelly, empirical (maximises mean log growth in YOUR sample)"] == 0.0


# ------------------------------------------------------------------------------------------------ simulators
def test_risk_of_ruin_sim_matches_gambler_ruin_and_lundberg_bound():
    p, f, K = 0.55, 0.1, 5
    win_ret = (1 / (1 - f) - 1) / f
    params = validate_params(simlab.SIMULATORS["risk_of_ruin_sim"].params, {
        "p_win": p, "win_return": win_ret, "loss_return": 1.0, "fraction": f, "n_trades": 1500, "n_paths": 8000, "ruin_level": 1 - (1 - f) ** K})
    out = analyses.clean(sr.s_risk_of_ruin(params, 7, None))
    s = kvt(out)
    exact = ((1 - p) / p) ** K
    sim = s["simulated P(equity ever <= (1 - ruin_level) x start) within the horizon"]
    assert sim == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / 8000))
    assert s["Lundberg infinite-horizon upper bound exp(-R L)"] == pytest.approx(exact, rel=1e-6)  # equality for a skip-free walk
    assert s["adjustment coefficient R"] == pytest.approx(math.log(p / (1 - p)) / (-math.log(1 - f)), rel=1e-6)
    # general (non-lattice) case: simulated finite-horizon ruin respects the Lundberg bound
    p2 = validate_params(simlab.SIMULATORS["risk_of_ruin_sim"].params, {"p_win": 0.5, "win_return": 1.5, "loss_return": 1.0, "fraction": 0.2,
                                                                         "n_trades": 800, "n_paths": 6000, "ruin_level": 0.5})
    s2 = kvt(analyses.clean(sr.s_risk_of_ruin(p2, 3, None)))
    sim2 = s2["simulated P(equity ever <= (1 - ruin_level) x start) within the horizon"]
    assert 0 < sim2 <= s2["Lundberg infinite-horizon upper bound exp(-R L)"] + 3 * math.sqrt(sim2 * (1 - sim2) / 6000)
    # zero/negative log-drift -> certain ruin in the limit, flagged
    p3 = validate_params(simlab.SIMULATORS["risk_of_ruin_sim"].params, {"p_win": 0.4, "win_return": 1.0, "loss_return": 1.0, "fraction": 0.1})
    out3 = analyses.clean(sr.s_risk_of_ruin(p3, 1, None))
    assert any("certain" in t for t in out3["text"]) and kvt(out3)["adjustment coefficient R"] is None
    with pytest.raises(InvalidInputError, match="below 1"):
        sr.s_risk_of_ruin(validate_params(simlab.SIMULATORS["risk_of_ruin_sim"].params, {"fraction": 1.0, "loss_return": 1.0}), 0, None)
    assert sr.lundberg_coefficient(0.5, 2.0, 0.5) is None  # zero drift


def test_kelly_sim_closed_form_growth_and_overbetting():
    pw, b = 0.6, 1.0
    assert sr.kelly_fraction(pw, b, 1.0) == pytest.approx(0.2)
    from scipy import optimize
    best = optimize.minimize_scalar(lambda f: -sr.growth_rate(f, pw, b, 1.0), bounds=(0, 0.99), method="bounded", options={"xatol": 1e-10})
    assert best.x == pytest.approx(0.2, abs=1e-6)  # f* maximises g
    # general loss fraction: f* = (p b - q l)/(b l) maximises g
    f2 = sr.kelly_fraction(0.55, 1.5, 0.5)
    for d in (-0.02, 0.02):
        assert sr.growth_rate(f2, 0.55, 1.5, 0.5) > sr.growth_rate(f2 + d, 0.55, 1.5, 0.5)
    params = validate_params(simlab.SIMULATORS["kelly_sim"].params, {"p_win": pw, "payout": b, "n_bets": 400, "n_paths": 6000,
                                                                     "kelly_multiples": "0.25,0.5,1,2,3"})
    out = analyses.clean(sr.s_kelly(params, 4, None))
    rows = {r[0]: r for r in out["tables"][1]["rows"]}
    for r in rows.values():
        assert r[3] == pytest.approx(r[2], abs=4 * r[4] + 1e-12)  # simulated mean log growth per bet matches the closed form within 4 s.e.
    assert rows[1.0][2] > rows[0.5][2] > rows[0.25][2] and rows[1.0][2] > rows[2.0][2]  # more is not better beyond f*
    assert rows[3.0][2] < 0 < rows[0.5][2]  # 3 x Kelly shrinks wealth on average
    assert rows[2.0][2] == pytest.approx(sr.growth_rate(0.4, pw, b, 1.0))
    assert rows[1.0][7] > rows[0.25][7]  # drawdown risk rises with the bet size
    head = kvt(out, 0)
    assert head["fraction at which growth returns to zero (approx. 2 f* for small edges)"] == pytest.approx(0.4, abs=0.03)
    # estimation error: a mis-estimated edge lowers realised growth (overbetting is punished)
    noisy = validate_params(simlab.SIMULATORS["kelly_sim"].params, {"p_win": pw, "payout": b, "n_bets": 400, "n_paths": 6000,
                                                                    "kelly_multiples": "1", "p_estimation_sd": 0.08})
    r1 = analyses.clean(sr.s_kelly(noisy, 4, None))["tables"][1]["rows"][0]
    assert r1[3] < r1[2] - 3 * r1[4]
    # exact expectation by quadrature: E over p_hat ~ N(p, sd) (clipped) of g(f*(p_hat); true p), bettor never shorts
    z, w = np.polynomial.hermite_e.hermegauss(80)
    ph = np.clip(pw + 0.08 * z, 0, 1)
    fh = np.minimum(np.clip((ph * b - (1 - ph)) / b, 0, None), 0.999999)
    exp_g = float(np.sum(w * np.array([sr.growth_rate(f, pw, b, 1.0) for f in fh])) / np.sum(w))
    assert exp_g < sr.growth_rate(0.2, pw, b, 1.0)
    assert r1[3] == pytest.approx(exp_g, abs=4 * r1[4])
    assert any("estimated with error" in t for t in out["text"])
