"""Validation analyses (axiom/app/analyses_validation.py), the session trial log of the strategy tester and the ``qis``
covariance choice. All numbers below are seeded TEST DATA built here, not app content."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import analyses, simlab  # `analyses` first: it must be imported before the packs
from axiom.app import analyses_validation as av
from axiom.app import strategy as st
from axiom.app.analyses import ANALYSES, Resolved, validate_params
from axiom.app.server import create_app
from axiom.app.state import AppState, InsufficientDataError, InvalidInputError, NoDataError
from axiom.backtest import validation as val
from tests.test_indicators import ohlcv_csv

IDS = ["strategy_spa", "sharpe_inference", "var_es_ebacktest", "conformal_volatility"]


def res_of(x, names=None) -> Resolved:
    x = np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    names = names or [f"s{i}" for i in range(x.shape[1])]
    idx = pd.bdate_range("2000-01-03", periods=len(x))
    return Resolved(list(names), pd.DataFrame(x, columns=names, index=idx), [], [], True)


def run(aid: str, res: Resolved, **params):
    a = ANALYSES[aid]
    out = analyses.clean(a.fn(res, validate_params(a.params, {"input_kind": "return", **params})))
    json.dumps(out, allow_nan=False)
    return out


def table(out, start):
    return next(t for t in out["tables"] if t["title"].startswith(start))


def kv(t):
    return {r[0]: r[1] for r in t["rows"]}


def noise(n, k=1, sd=0.01, seed=0):
    return sd * np.random.default_rng(seed).standard_normal((n, k))


# ------------------------------------------------------------------------------------------------ strategy_spa
def test_spa_null_and_alternative():
    R = noise(500, 5, seed=1)
    null = run("strategy_spa", res_of(R), n_boot=999)
    s = kv(table(null, "Is any"))
    assert s["SPA p-value, consistent"] > 0.05 and table(null, "StepM")["rows"] == []
    assert s["SPA p-value, lower"] <= s["SPA p-value, consistent"] <= s["SPA p-value, upper"]
    R[:, 3] += 0.003
    alt = run("strategy_spa", res_of(R), n_boot=999)
    assert kv(table(alt, "Is any"))["SPA p-value, consistent"] < 0.01
    assert table(alt, "StepM")["rows"] == [["s3"]]
    for row in table(alt, "Per column")["rows"]:
        raw, holm, bh, by = row[4:8]
        assert 1 / 1000 <= raw <= bh <= holm <= 1 and by >= bh
    assert any("ONLY the columns supplied" in t for t in alt["text"])


def test_spa_benchmark_excluded_columns_and_block_warning():
    R = noise(300, 3, seed=2)
    R = np.column_stack([R, R[:, 0]])  # a copy of the benchmark: nothing to test
    R[:, 1] = R[:, 0] + 0.002 + noise(300, 1, 0.002, seed=3)[:, 0]
    out = run("strategy_spa", res_of(R, ["bench", "better", "other", "copy"]), benchmark="bench", n_boot=999)
    assert [r[0] for r in table(out, "Excluded")["rows"]] == ["copy"]
    assert [r[0] for r in table(out, "Per column")["rows"]] == ["better", "other"]
    assert ["better"] in table(out, "StepM")["rows"]
    assert not any(t.startswith("WARNING") for t in out["text"])
    short = run("strategy_spa", res_of(R[:100], ["bench", "better", "other", "copy"]), n_boot=999, block_length=10.0)
    assert short["text"][0].startswith("WARNING: only 10.0 blocks")


def test_spa_degenerate():
    with pytest.raises(InvalidInputError, match="not among"):
        run("strategy_spa", res_of(noise(100, 2)), benchmark="zz")
    with pytest.raises(InvalidInputError, match="zero variance"):
        run("strategy_spa", res_of(np.zeros((100, 2))))
    with pytest.raises(InsufficientDataError):
        run("strategy_spa", res_of(noise(40, 2)))


# ------------------------------------------------------------------------------------------------ sharpe_inference
def test_sharpe_iid_closed_form_null_alternative_and_deflation():
    x = noise(1000, seed=4)[:, 0]
    out = run("sharpe_inference", res_of(x))
    s = kv(table(out, "Sharpe ratio"))
    sr = x.mean() / x.std(ddof=1)
    assert s["annualised"] == pytest.approx(sr * math.sqrt(252))
    iid = table(out, "Effect")["rows"][-1]
    assert iid[1] == pytest.approx(math.sqrt((1 + sr**2 / 2) / 1000 * 252))
    assert iid[2] == pytest.approx(math.sqrt(252 / 1000))
    alt = run("sharpe_inference", res_of(x + 0.0015), n_trials=50)
    a, d = kv(table(alt, "Sharpe ratio")), kv(table(alt, "Deflated"))
    assert a["probabilistic Sharpe ratio (PSR)"] > 0.99 > 0.9 > s["probabilistic Sharpe ratio (PSR)"]
    assert a["held / needed"] > 1
    assert d["deflated PSR: confidence that the Sharpe exceeds it"] < a["probabilistic Sharpe ratio (PSR)"]
    assert d["deflated benchmark Sharpe (ann.)"] == pytest.approx(
        val.expected_max_sharpe(50, 1 / 1000) * math.sqrt(252), rel=0.1)
    assert any("evaluated at the benchmark" in t for t in alt["text"])


def test_sharpe_autocorrelation_widens_the_error_and_unreachable_values_are_said():
    e = noise(2000, seed=5)[:, 0]
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.5 * x[t - 1] + e[t]
    rows = table(run("sharpe_inference", res_of(x)), "Effect")["rows"]
    assert rows[0][2] > 1.5 * rows[1][2]
    low = kv(table(run("sharpe_inference", res_of(x - 0.01)), "Sharpe ratio"))
    assert low["minimum track record at 0.05 (observations)"] == "not reached" == low["held / needed"]
    with pytest.raises(InvalidInputError, match="do not vary"):
        run("sharpe_inference", res_of(np.full(100, 0.01)))


# ------------------------------------------------------------------------------------------------ var_es_ebacktest
def rows_of(out):
    return {r[0]: r for r in table(out, "E-backtest")["rows"]}


@pytest.mark.parametrize("method", ["historical", "normal", "ewma"])
def test_ebacktest_null_and_underestimated_risk(method):
    good = rows_of(run("var_es_ebacktest", res_of(noise(1500, seed=6)[:, 0]), method=method))
    assert good["VaR"][-1] == "never" and good["ES"][-1] == "never"
    growing = noise(1500, seed=6)[:, 0] * np.exp(np.arange(1500) / 150)  # risk keeps rising: forecasts lag behind
    bad = rows_of(run("var_es_ebacktest", res_of(growing), method=method, window=500))
    if method != "ewma":  # EWMA follows a trend this smooth closely
        assert bad["VaR"][-1] != "never" and bad["ES"][-1] != "never"


@pytest.mark.parametrize("method", ["historical", "normal", "ewma"])
def test_ebacktest_forecasts_use_the_past_only(method):
    r = noise(700, seed=7)[:, 0]
    other = r.copy()
    other[500:] *= 20
    v, e = av.var_es_forecasts(r, 0.025, method, 250, 0.94)
    v2, e2 = av.var_es_forecasts(other, 0.025, method, 250, 0.94)
    np.testing.assert_allclose(v[:251], v2[:251], rtol=1e-9)  # positions 250..500, the first changed return included
    np.testing.assert_allclose(e[:251], e2[:251], rtol=1e-9)
    a = run("var_es_ebacktest", res_of(r), method=method)["series"][0]["columns"]
    b = run("var_es_ebacktest", res_of(other), method=method)["series"][0]["columns"]
    for k in a:
        np.testing.assert_allclose(a[k][:250], b[k][:250], rtol=1e-9)


def test_ebacktest_infinite_values_are_capped_and_said():
    r = np.zeros(600)
    r[::7] = 0.001  # gains only: VaR = ES = 0 in every window
    r[300] = -0.05  # first such loss: nothing to bet on yet
    out = run("var_es_ebacktest", res_of(r), method="historical")
    assert any("did not move the e-process" in t for t in out["text"])
    r[580] = -0.05  # again, after the first has left the window: VaR = ES = 0 once more
    out = run("var_es_ebacktest", res_of(r), method="historical")
    assert rows_of(out)["ES"][1] == "infinite"
    assert all(v is not None for c in out["series"][0]["columns"].values() for v in c)
    assert max(out["series"][0]["columns"]["log10 e-value, ES"]) == av.LOG10_CAP
    assert any("capped" in t for t in out["text"]) and any("NOT evidence" in t for t in out["text"])
    with pytest.raises(InvalidInputError, match="fewer than one expected"):
        run("var_es_ebacktest", res_of(noise(600)[:, 0]), window=30)
    with pytest.raises(InvalidInputError, match="do not vary"):
        run("var_es_ebacktest", res_of(np.zeros(600)))


# ------------------------------------------------------------------------------------------------ conformal_volatility
def test_conformal_coverage_and_scale():
    r = noise(3000, seed=8)[:, 0]
    r[1500:] *= 3  # a volatility break: long-run coverage must survive it
    out = run("conformal_volatility", res_of(r))
    for row in table(out, "Coverage")["rows"]:
        assert row[1] == pytest.approx(0.9, abs=0.02)
        assert row[2] <= row[3]
        assert 0.03 * 0.7 < row[5] < 0.03 * 3  # true 90% bound of |r| is 1.645 x 0.03 = 0.049
    with pytest.raises(InvalidInputError, match="do not vary"):
        run("conformal_volatility", res_of(np.zeros(400)))
    with pytest.raises(InvalidInputError, match="zero"):
        run("conformal_volatility", res_of(np.r_[np.zeros(150), noise(300)[:, 0]]))


def test_conformal_bounds_use_the_past_only():
    r = noise(900, seed=9)[:, 0]
    full = av.conformal_bounds(r, 0.1, 0.94, 100)
    for m in (300, 650):
        part = av.conformal_bounds(r[:m], 0.1, 0.94, 100)
        for name, o in part.items():
            np.testing.assert_array_equal(o["bound"], full[name]["bound"][: m - 200])
            assert o["next"] == full[name]["bound"][m - 200]  # the "next period" bound is the one later used


def test_conformal_infinite_thresholds_are_marked():
    r = noise(600, seed=10)[:, 0]
    r[200:212] = 0.05 * 3.0 ** np.arange(12)  # a run of misses right after the warm-ups saturates the integrator
    out = run("conformal_volatility", res_of(r), alpha=0.01)
    n_inf = table(out, "Coverage")["rows"][0][4]
    assert n_inf > 0
    assert all(v is not None for v in out["series"][0]["columns"]["bound, PI (fixed-step)"])
    mark = next(s for s in out["series"] if s["title"].startswith("Periods with an infinite"))
    assert sum(mark["columns"]["threshold infinite, PI (fixed-step) (1 = yes)"]) == n_inf
    assert any("infinity" in t for t in out["text"])


# ------------------------------------------------------------------------------------------------ app policy and API
@pytest.mark.parametrize("aid", IDS)
def test_no_data_no_result(aid):
    with pytest.raises(NoDataError):
        analyses.run_analysis(AppState(), aid, {"dataset_id": "ds_x"})


def upload(c, raw, name="x.csv"):
    r = c.post("/api/uploads", files={"file": (name, raw)})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def test_each_analysis_through_the_api_on_an_upload():
    c = TestClient(create_app(), base_url="http://127.0.0.1")
    did = upload(c, ohlcv_csv(400)[1])
    for aid in IDS:
        body = {"dataset_id": did}
        body |= {"columns": ["open", "close"]} if aid == "strategy_spa" else {"column": "close"}
        r = c.post(f"/api/analyses/{aid}/run", json=body)
        assert r.status_code == 200, (aid, r.text)
        assert r.json()["provenance"][-1]["table_sha256"]


# ------------------------------------------------------------------------------------------------ session trial log
def test_session_trials_count_distinct_configurations_and_deflate():
    app = create_app()
    did = upload(TestClient(app, base_url="http://127.0.0.1"), ohlcv_csv(500)[1])
    worker, parent = app.state.axiom, AppState()

    def go(rule="sma_cross", **params):
        body = {"simulator": "strategy_tester", "dataset_id": did, "params": {"rule": rule, **params}}
        raw = json.dumps(simlab.run_simulation(worker, body)).encode()
        records = json.loads(raw)["result"]["strategy"]["trial_records"]
        out = json.loads(st.add_session_trials(parent, raw))
        assert "trial_records" not in out["result"]["strategy"]
        t = out["result"]["tables"][-1]
        assert t["title"] == "Trials this session" and t["session"] is True
        return kv(t), records

    n = "distinct configurations tried on this table"
    one, r1 = go()
    assert one[n] == 1 and one["deflated Sharpe ratio of the best"].startswith("not computed: fewer than 2")
    assert go()[0][n] == 1 and go(rsi_period=7, initial_cash=5.0)[0][n] == 1  # neither changes this rule's returns
    two, r2 = go("momentum")
    assert two[n] == 2
    assert go("momentum")[0] == two  # a re-run changes nothing
    sharpes = [r1[0]["sharpe"], r2[0]["sharpe"]]
    best = max(r1 + r2, key=lambda r: r["sharpe"])
    want = val.deflated_sharpe(best["sharpe"], best["n"], 2, float(np.var(sharpes, ddof=1)), best["skew"], best["kurt"])
    assert two["deflated Sharpe ratio of the best"] == pytest.approx(want["dsr"])
    assert go(fee_bps=50.0)[0][n] == 3
    assert go("momentum", compare_rules=["sma_cross", "macd_cross"])[0][n] >= 4
    never, rec = go("rsi_reversion", rsi_buy=0.0)  # never trades: counted, no Sharpe, no NaN
    assert rec[0]["sharpe"] is None and never[n] > never["with a defined Sharpe ratio"]
    assert st.add_session_trials(parent, b'{"result":{}}') == b'{"result":{}}'


def test_trial_store_is_bounded_and_says_so():
    s = st.TrialStore(max_tables=2, max_trials=2)
    got, new, lower = s.record("a", {"k1": None, "k2": None, "k3": None})
    assert (len(got), new, lower) == (2, 2, True)
    assert s.record("b", {"k1": None})[2] is False
    s.record("c", {"k1": None})
    assert s.record("a", {"k9": None})[1:] == (1, True)  # "a" was dropped: its count starts again, marked as a lower bound


# ------------------------------------------------------------------------------------------------ qis covariance
def test_qis_covariance_choice():
    R = noise(400, 5, seed=11)
    out = run("pf_risk", res_of(R), cov_method="qis")
    assert any("quadratic-inverse" in t for t in out["text"]) and not any("WARNING" in t for t in out["text"])
    assert run("pf_frontier", res_of(R), cov_method="qis", n_points=5)["tables"]
    square = res_of(noise(62, 60, seed=12))
    for aid in ("pf_frontier", "pf_black_litterman"):
        with pytest.raises(InvalidInputError, match="refused: qis"):
            run(aid, square, cov_method="qis")
    assert run("pf_risk", square, cov_method="qis")["text"][0].startswith("WARNING: qis")
    R[:, 2] = 0.01
    with pytest.raises(InvalidInputError, match="columns without variation"):
        run("pf_risk", res_of(R), cov_method="qis")
    assert next(p for p in ANALYSES["pf_risk"].params if p["name"] == "cov_method")["default"] == "lw_constant_corr"
