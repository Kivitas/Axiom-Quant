"""Strategy tester: no look-ahead (prefix invariance), execution/cost/stop accounting against independent hand and loop
references, equity recomputed from fills, metrics recomputed from the equity curve, multiple-testing honesty, labelling.
All price paths are seeded TEST DATA, not app content."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import strategy as st
from axiom.app.analyses import validate_params
from axiom.app.server import create_app
from tests.test_indicators import bars as make_bars
from tests.test_indicators import ohlcv_csv

DEFAULTS = validate_params(st.PARAMS, {})


def params(**kw):
    return {**DEFAULTS, **kw}


def bars_dict(n=500, seed=11):
    o, h, l, c, v = make_bars(n, seed)
    return {"open": o, "high": h, "low": l, "close": c}


def run_rule(b, **kw):
    p = params(**kw)
    idx = pd.RangeIndex(len(b["close"]))
    return st._run_rule(p["rule"], p, b, idx)


def closed_by(bt, m):
    return [t for t in bt.trades if t["closed"] and t["exit_idx"] <= m]


# ------------------------------------------------------------------------------------------------ no look-ahead
@pytest.mark.parametrize("rule", st.RULES)
def test_prefix_invariance_truncating_or_scrambling_the_future_never_changes_the_past(rule):
    b = bars_dict(420, seed=2)
    kw = dict(rule=rule, allow_short=True, stop_loss_pct=4.0, take_profit_pct=6.0, fee_bps=7.0, slippage_bps=3.0,
              sma_fast=5, sma_slow=15, ema_fast=5, ema_slow=15, macd_fast=6, macd_slow=13, macd_signal=4, mom_lookback=20,
              donchian_entry=12, donchian_exit=6, bb_period=12, rsi_period=7, vol_window=10, rsi_buy=40.0, rsi_sell=60.0)
    full, _, _ = run_rule(b, **kw)
    assert len(full.fills) >= 2 or rule in ("buy_hold", "vol_target")
    rng = np.random.default_rng(0)
    for m in (60, 150, 233, 300):
        cut = {k: v[: m + 1] for k, v in b.items()}
        part, _, _ = run_rule(cut, **kw)
        junk = {k: v.copy() for k, v in b.items()}  # same prefix, nonsense future (kept positive and h>=l)
        for k in junk:
            junk[k][m + 1:] = 50 + 100 * rng.random(len(junk[k]) - m - 1)
        junk["high"][m + 1:] = junk["close"][m + 1:] + 5
        junk["low"][m + 1:] = junk["close"][m + 1:] - 5
        alt, _, _ = run_rule(junk, **kw)
        for other in (part, alt):
            assert np.array_equal(full.target[: m + 1], other.target[: m + 1]), (rule, m)
            assert np.array_equal(full.shares[: m + 1], other.shares[: m + 1]), (rule, m)
            assert np.array_equal(full.equity[: m + 1], other.equity[: m + 1]), (rule, m)
            assert [f for f in full.fills if f["idx"] <= m] == [f for f in other.fills if f["idx"] <= m], (rule, m)
            assert closed_by(full, m) == closed_by(other, m), (rule, m)


def test_signal_at_t_trades_at_t_plus_1_open_hand_case():
    o = np.array([10, 10, 20, 30, 40.0])
    c = np.array([10, 15, 25, 35, 45.0])
    tgt = np.array([0, 1, 1, 1, 1.0])  # signal first appears at the close of bar 1
    bt = st.simulate(o, None, None, c, tgt, initial_cash=1000.0, fee_bps=0, slippage_bps=0)
    assert bt.fills == [{"idx": 2, "shares": 1000 / 20, "price": 20.0, "fee": 0.0, "reason": "signal"}]  # bar 2's open, not bar 1
    assert np.allclose(bt.equity, [1000, 1000, 1000 / 20 * 25, 1000 / 20 * 35, 1000 / 20 * 45])


# ------------------------------------------------------------------------------------------------ accounting
def test_costs_hand_case():
    o = np.array([100, 100, 110, 120.0])
    c = np.array([100, 105, 115, 125.0])
    tgt = np.array([1, 0, 0, 0.0])  # buy at bar 1's open, the exit signal (bar 1 close) fills at bar 2's open
    bt = st.simulate(o, None, None, c, tgt, initial_cash=10_000.0, fee_bps=10, slippage_bps=20)
    buy_px = 100 * 1.002
    sh = 10_000 / (100 * 1.002 * 1.001)
    assert bt.fills[0]["price"] == pytest.approx(buy_px) and bt.fills[0]["shares"] == pytest.approx(sh)
    assert bt.fills[0]["fee"] == pytest.approx(sh * buy_px * 0.001)
    sell_px = 110 * (1 - 0.002)
    assert bt.fills[1]["price"] == pytest.approx(sell_px) and bt.fills[1]["shares"] == pytest.approx(-sh)
    cash = 10_000 - sh * buy_px * 1.001 + sh * sell_px * (1 - 0.001)
    assert bt.equity[-1] == pytest.approx(cash) and bt.shares[-1] == 0
    tr = bt.trades[0]
    assert tr["closed"] and tr["pnl"] == pytest.approx(cash - 10_000) and tr["side"] == "long"
    assert tr["pnl"] == pytest.approx(sh * (sell_px - buy_px) - sh * buy_px * 0.001 - sh * sell_px * 0.001)


def test_short_pnl_sign_and_flip_splits_into_two_fills():
    o = np.array([100, 100, 90, 80, 80.0])
    c = np.array([100, 95, 85, 80, 85.0])
    tgt = np.array([-1, 1, 1, 1, 1.0])
    bt = st.simulate(o, None, None, c, tgt, initial_cash=1000.0, fee_bps=0, slippage_bps=0)
    # short 10 shares at 100 (bar 1 open); bar 2 open: flip to long at 90 -> cover 10 (+100 profit), then buy w * E/o
    assert bt.fills[0]["shares"] == pytest.approx(-10.0)
    assert bt.fills[1]["shares"] == pytest.approx(10.0) and bt.fills[1]["price"] == 90.0
    e_open = 1000 + (-10) * (90 - 100)  # cash 2000, shares -10 marked at 90
    assert e_open == 1100
    assert bt.fills[2]["shares"] == pytest.approx(e_open / 90) and bt.fills[2]["idx"] == 2
    short = bt.trades[0]
    assert short["side"] == "short" and short["pnl"] == pytest.approx(100.0) and short["closed"]
    assert bt.trades[1]["side"] == "long" and not bt.trades[1]["closed"]
    assert sum(t["pnl"] for t in bt.trades) == pytest.approx(bt.equity[-1] - 1000)


def test_stop_loss_take_profit_intrabar_gap_and_priority():
    o = np.array([100, 100, 99, 90, 100, 100, 100.0])
    h = np.array([100, 101, 100, 91, 111, 100, 100.0])
    l = np.array([100, 99, 94, 89, 99, 100, 100.0])
    c = np.array([100, 100, 96, 90, 110, 100, 100.0])
    tgt = np.ones(7)
    bt = st.simulate(o, h, l, c, tgt, initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0, take_profit_pct=10.0)
    f = bt.fills
    assert (f[0]["idx"], f[0]["price"]) == (1, 100.0)
    assert (f[1]["idx"], f[1]["price"], f[1]["reason"]) == (2, 95.0, "stop-loss")  # low 94 <= 95 and open 99 > 95: fills at the level
    # blocked: the signal is still long, so no re-entry until the signal changes
    assert len(f) == 2 and bt.shares[-1] == 0
    # gap through the stop: fills at the (worse) open
    o2, h2, l2, c2 = np.array([100, 100, 90.0]), np.array([100, 101, 91.0]), np.array([100, 99, 89.0]), np.array([100, 100, 90.0])
    g = st.simulate(o2, h2, l2, c2, np.ones(3), initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0)
    assert g.fills[1]["price"] == 90.0
    # take-profit with a gap above the level fills at the open; stop wins when both are touched in one bar
    o3, h3, l3, c3 = np.array([100, 100, 120.0]), np.array([100, 101, 125.0]), np.array([100, 99, 119.0]), np.array([100, 100, 121.0])
    t3 = st.simulate(o3, h3, l3, c3, np.ones(3), initial_cash=1000.0, fee_bps=0, slippage_bps=0, take_profit_pct=10.0)
    assert (t3.fills[1]["price"], t3.fills[1]["reason"]) == (120.0, "take-profit")
    o4, h4, l4, c4 = np.array([100, 100, 100.0]), np.array([100, 101, 112.0]), np.array([100, 99, 94.0]), np.array([100, 100, 100.0])
    b4 = st.simulate(o4, h4, l4, c4, np.ones(3), initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0, take_profit_pct=10.0)
    assert b4.fills[1]["reason"] == "stop-loss"


def test_stop_reentry_after_signal_cycle_and_short_stops():
    o = np.array([100, 100, 100, 100, 100, 100, 100.0])
    h = np.array([100, 100, 100, 100, 100, 100, 100.0])
    l = np.array([100, 100, 90, 100, 100, 100, 100.0])
    c = np.array([100, 100, 100, 100, 100, 100, 100.0])
    tgt = np.array([1, 1, 1, 0, 1, 1, 1.0])  # long, stopped out on bar 2, signal drops to 0 (unblocks), then long again
    bt = st.simulate(o, h, l, c, tgt, initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0)
    assert [(f["idx"], f["reason"]) for f in bt.fills] == [(1, "signal"), (2, "stop-loss"), (5, "signal")]
    # short: stop above entry, take-profit below
    o, h, l, c = np.array([100, 100, 100.0]), np.array([100, 101, 106.0]), np.array([100, 99, 99.0]), np.array([100, 100, 100.0])
    s = st.simulate(o, h, l, c, -np.ones(3), initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0)
    assert (s.fills[1]["price"], s.fills[1]["reason"], s.fills[1]["shares"] > 0) == (105.0, "stop-loss", True)


def test_close_only_stops_execute_next_open_never_same_bar():
    c = np.array([100, 100, 90, 92, 92.0])
    bt = st.simulate(c, None, None, c, np.ones(5), initial_cash=1000.0, fee_bps=0, slippage_bps=0, stop_loss_pct=5.0)
    # close 90 breaches the 95 stop on bar 2; the exit happens at bar 3's price (92), not at 95 or 90
    assert [(f["idx"], f["price"], f["reason"]) for f in bt.fills] == [(1, 100.0, "signal"), (3, 92.0, "stop-loss")]


# ------------------------------------------------------------------------------------------------ independent references
def ref_signal_sma(c, fast, slow, allow_short):
    s = pd.Series(c)
    d = (s.rolling(fast).mean() - s.rolling(slow).mean()).to_numpy()
    sig = np.where(np.isnan(d), 0.0, np.sign(d))
    return sig if allow_short else np.maximum(sig, 0.0)


def ref_engine(o, c, sig, e0, fee, slip, frac):
    """Plain-loop reference of the execution model without stops: rebalance to frac*sig only when the signal changes."""
    cash, sh, last, eq = e0, 0.0, 0.0, []
    for t in range(len(c)):
        if t >= 1 and sig[t - 1] != last:
            w = frac * sig[t - 1]
            want = w * (cash + sh * o[t]) / (o[t] * (1 + slip) * (1 + fee))
            pieces = [want - sh]
            if sh * (want - sh) < 0 and abs(want - sh) > abs(sh):
                pieces = [-sh, want]
            for d in pieces:
                px = o[t] * (1 + math.copysign(slip, d))
                cash -= d * px + abs(d) * px * fee
            sh = want
            last = sig[t - 1]
        eq.append(cash + sh * c[t])
    return np.array(eq)


@pytest.mark.parametrize("allow_short", [False, True])
@pytest.mark.parametrize("fee,slip,frac", [(0.0, 0.0, 1.0), (12.0, 8.0, 1.0), (5.0, 5.0, 0.5)])
def test_equity_matches_independent_reference_engine(allow_short, fee, slip, frac):
    b = bars_dict(600, seed=5)
    kw = dict(rule="sma_cross", sma_fast=8, sma_slow=30, allow_short=allow_short, fee_bps=fee, slippage_bps=slip,
              position_fraction=frac, initial_cash=25_000.0)
    bt, _, _ = run_rule(b, **kw)
    ref = ref_engine(b["open"], b["close"], ref_signal_sma(b["close"], 8, 30, allow_short), 25_000.0, fee / 1e4, slip / 1e4, frac)
    assert len(bt.trades) >= 6
    assert np.allclose(bt.equity, ref, rtol=1e-10, atol=1e-8)


def recompute_equity_from_fills(fills, shares_unused, close, e0):
    cash, sh = e0, 0.0
    by_bar: dict[int, list] = {}
    for f in fills:
        by_bar.setdefault(f["idx"], []).append(f)
    eq, pos = [], []
    for t in range(len(close)):
        for f in by_bar.get(t, []):
            cash -= f["shares"] * f["price"] + f["fee"]
            sh += f["shares"]
        eq.append(cash + sh * close[t])
        pos.append(sh)
    return np.array(eq), np.array(pos)


@pytest.mark.parametrize("rule", st.RULES)
def test_equity_recomputed_from_fills_and_trade_pnl_sums_to_equity_change(rule):
    b = bars_dict(500, seed=8)
    bt, _, m = run_rule(b, rule=rule, allow_short=True, stop_loss_pct=6.0, take_profit_pct=9.0, fee_bps=10.0, slippage_bps=5.0,
                        sma_fast=5, sma_slow=20, ema_fast=5, ema_slow=20, mom_lookback=30, bb_period=15, rsi_period=8,
                        rsi_buy=40.0, rsi_sell=60.0, donchian_entry=15, donchian_exit=7, vol_window=15, initial_cash=5_000.0)
    eq, pos = recompute_equity_from_fills(bt.fills, None, b["close"], 5_000.0)
    assert np.allclose(bt.equity, eq, rtol=1e-12, atol=1e-9) and np.allclose(bt.shares, pos, atol=1e-9)
    assert sum(t["pnl"] for t in bt.trades) == pytest.approx(bt.equity[-1] - 5_000.0, rel=1e-9, abs=1e-7)
    assert all(abs(f["price"] - b["open"][f["idx"]]) / b["open"][f["idx"]] < 0.2 for f in bt.fills)  # fills near the bar's open


# ------------------------------------------------------------------------------------------------ rules vs references
def test_sma_cross_positions_follow_independent_signal_with_one_bar_delay():
    b = bars_dict(400, seed=21)
    bt, raw, _ = run_rule(b, rule="sma_cross", sma_fast=5, sma_slow=20, allow_short=True, fee_bps=0.0, slippage_bps=0.0)
    ref = ref_signal_sma(b["close"], 5, 20, True)
    assert np.array_equal(raw, ref)
    held = np.sign(bt.shares)
    assert np.array_equal(held[1:], ref[:-1]) and held[0] == 0


def test_rule_signals_against_first_principles():
    b = bars_dict(300, seed=3)
    c = b["close"]
    p = params(mom_lookback=10)
    mom = st.RULE_DEFS["momentum"].fn(b, p, True)
    assert np.array_equal(mom[:10], np.zeros(10)) and all(mom[t] == np.sign(c[t] / c[t - 10] - 1) for t in range(10, 300))
    # RSI mean reversion: independent state machine on an RSI computed with the Wilder loop
    from tests.test_indicators import ref_rsi

    r = ref_rsi(list(c), 14)
    state, ref = 0.0, []
    for v in r:
        if not math.isnan(v):
            if state > 0 and v >= 50 or state < 0 and v <= 50:
                state = 0.0
            if state == 0.0:
                state = 1.0 if v < 30 else -1.0 if v > 70 else 0.0
        ref.append(state)
    assert np.array_equal(st.RULE_DEFS["rsi_reversion"].fn(b, params(), True), ref)
    assert np.array_equal(st.RULE_DEFS["rsi_reversion"].fn(b, params(), False), np.maximum(ref, 0))
    # Donchian: enter on a close above the *previous* 20-bar high, exit below the previous 10-bar low
    out = st.RULE_DEFS["donchian_breakout"].fn(b, params(), False)
    hi, lo = b["high"], b["low"]
    s = 0.0
    for t in range(21, 300):
        eh, xl = max(hi[t - 20: t]), min(lo[t - 10: t])
        if s > 0 and c[t] < xl:
            s = 0.0
        if s == 0.0 and c[t] > eh:
            s = 1.0
        assert out[t] == s
    # vol_target: weight = clip(target / realised annualised vol, 0, cap), realised from the previous window of returns
    vt = st.RULE_DEFS["vol_target"].fn(b, params(vol_target=0.2, vol_window=20, max_leverage=1.0), False)
    lr = np.diff(np.log(c))
    for t in (25, 100, 299):
        rv = lr[t - 20: t].std(ddof=1) * math.sqrt(252)
        assert vt[t] == pytest.approx(min(1.0, 0.2 / rv))
    assert np.isnan(vt).sum() == 0 and vt[:20].tolist() == [0.0] * 20


def test_buy_hold_equals_closed_form_and_benchmark():
    b = bars_dict(200, seed=4)
    bt, _, m = run_rule(b, rule="buy_hold", fee_bps=0.0, slippage_bps=0.0, initial_cash=1000.0)
    assert bt.equity[0] == 1000 and np.allclose(bt.equity[1:], 1000 * b["close"][1:] / b["open"][1])
    assert m["total_return"] == pytest.approx(b["close"][-1] / b["open"][1] - 1)


def test_no_short_positions_unless_allowed():
    b = bars_dict(400, seed=6)
    for rule in st.RULES:
        bt, _, _ = run_rule(b, rule=rule, allow_short=False, sma_fast=5, sma_slow=20, mom_lookback=20)
        assert (bt.shares >= 0).all() and (bt.target >= 0).all(), rule


# ------------------------------------------------------------------------------------------------ metrics
def test_metrics_recomputed_independently_from_equity():
    b = bars_dict(520, seed=12)
    idx = pd.bdate_range("2020-01-01", periods=520)
    p = params(rule="ema_cross", ema_fast=6, ema_slow=24, fee_bps=4.0, slippage_bps=2.0)
    bt, _, m = st._run_rule("ema_cross", p, b, idx)
    e = pd.Series(bt.equity)
    r = e.pct_change()
    r.iloc[0] = e.iloc[0] / p["initial_cash"] - 1
    years = (idx[-1] - idx[0]).days / 365.25
    assert m["total_return"] == pytest.approx(e.iloc[-1] / p["initial_cash"] - 1)
    assert m["cagr"] == pytest.approx((e.iloc[-1] / p["initial_cash"]) ** (1 / years) - 1)
    assert m["volatility"] == pytest.approx(r.std(ddof=1) * math.sqrt(252))
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    path = np.concatenate([[p["initial_cash"]], bt.equity])
    assert m["max_drawdown"] == pytest.approx(min(path[i] / path[: i + 1].max() - 1 for i in range(len(path))))
    closed = [t for t in bt.trades if t["closed"]]
    assert m["trades_closed"] == len(closed) and m["win_rate"] == pytest.approx(sum(t["pnl"] > 0 for t in closed) / len(closed))
    traded = sum(abs(f["shares"] * f["price"]) for f in bt.fills)
    assert m["turnover"] == pytest.approx(traded / e.mean())
    assert m["time_in_market"] == pytest.approx(np.mean(bt.shares != 0))


def test_holm_known_case_and_bonferroni():
    assert st.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert st.holm([0.5]) == [0.5]
    assert st.holm([0.4, 0.9]) == pytest.approx([0.8, 0.9])
    assert st.holm([None, 0.01]) == [None, pytest.approx(0.02)]


# ------------------------------------------------------------------------------------------------ API
@pytest.fixture()
def api():
    c = TestClient(create_app())
    df, raw = ohlcv_csv(700, seed=17)
    did = c.post("/api/uploads", files={"file": ("bars.csv", raw, "text/csv")}).json()["dataset_id"]
    return c, did, df


def post(c, did, rule="sma_cross", **extra):
    return c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": did, "seed": 1,
                                           "params": {"rule": rule, **extra}})


def test_api_result_shape_labels_and_provenance(api):
    c, did, df = api
    r = post(c, did, "sma_cross", allow_short=True, stop_loss_pct=5)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["watermark"] == "SIMULATION - not market data" and j["result"]["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    assert j["banner"].startswith("simulated trading on real data - no real orders")
    assert j["provenance"][0]["kind"] == "simulation" and j["provenance"][0]["on_real_data"] == {"dataset_ids": [did]}
    assert j["provenance"][1]["kind"] == "upload" and j["provenance"][1]["dataset_id"] == did
    res = j["result"]
    titles = [t["title"] for t in res["tables"]]
    assert titles[0] == "Strategy vs buy-and-hold" and "Trades" in titles and "Fills" in titles
    assert res["tables"][0]["columns"] == ["metric", "strategy", "buy and hold"]
    assert {s["title"] for s in res["series"]} >= {"Equity: strategy vs buy-and-hold", "Drawdown", "Price and trades"}
    eq = next(s for s in res["series"] if s["title"].startswith("Equity"))
    assert len(eq["dates"]) == len(df) == len(eq["columns"]["strategy"]) and eq["dates"][0] == "2020-01-01"
    assert res["markers"] and set(res["markers"][0]) == {"x", "side", "price"} and res["markers"][0]["side"] in ("buy", "sell")
    assert any("not evidence of future performance" in t for t in res["text"])
    assert any("Simulated trading on real data - no real orders" in t for t in res["text"])
    assert [d["id"] for d in c.get("/api/state").json()["datasets"]] == [did]  # the simulation is not a dataset


def test_api_fills_reproduce_equity_series_from_uploaded_prices(api):
    c, did, df = api
    j = post(c, did, "macd_cross", allow_short=True, fee_bps=9, slippage_bps=4, initial_cash=7777).json()["result"]
    fills = next(t for t in j["tables"] if t["title"] == "Fills")["rows"]
    eq = next(s for s in j["series"] if s["title"].startswith("Equity"))["columns"]["strategy"]
    dates = list(df["date"])
    cash, sh, k = 7777.0, 0.0, 0
    for t, d in enumerate(dates):
        while k < len(fills) and fills[k][0] == d:
            cash -= fills[k][1] * fills[k][2] + fills[k][3]
            sh += fills[k][1]
            k += 1
        assert eq[t] == pytest.approx(cash + sh * df["close"].iloc[t], rel=1e-9)
    assert k == len(fills) and len(fills) > 4


def test_api_compare_rules_reports_count_and_multiple_testing(api):
    c, did, _ = api
    r = c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": did,
                                         "params": {"rule": "sma_cross", "compare_rules": ["momentum", "macd_cross", "sma_cross"]}})
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    assert res["strategy"]["n_rules_tried"] == 3 and res["strategy"]["rules_tried"] == ["sma_cross", "momentum", "macd_cross"]
    tab = next(t for t in res["tables"] if t["title"].startswith("Rules compared"))
    assert len(tab["rows"]) == 3 and tab["columns"][-2:] == ["Holm-adjusted p", "Bonferroni-adjusted p"]
    for row in tab["rows"]:
        p, holm, bonf = row[-3:]
        assert holm >= p and bonf == pytest.approx(min(1.0, 3 * p)) and holm <= bonf + 1e-12
    text = " ".join(res["text"])
    assert "3 rules were tried" in text and "Bonferroni" in text and "Holm" in text and "not evidence of future performance" in text
    one = post(c, did).json()["result"]
    assert one["strategy"]["n_rules_tried"] == 1 and "1 rule tried" in " ".join(one["text"])
    bad = c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": did, "params": {"compare_rules": ["nope"]}})
    assert bad.status_code == 422
    assert c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": did,
                                           "params": {"compare_rules": "momentum"}}).status_code == 422


def test_api_listing_validation_and_determinism(api):
    c, did, _ = api
    meta = next(s for s in c.get("/api/simlab/simulators").json() if s["id"] == "strategy_tester")
    assert meta["needs_dataset"] is True and {p["name"] for p in meta["params"]} >= {"rule", "fee_bps", "slippage_bps", "allow_short",
                                                                                     "position_fraction", "stop_loss_pct", "compare_rules"}
    assert next(p for p in meta["params"] if p["name"] == "rule")["choices"] == st.RULES
    assert post(c, did, "sma_cross", sma_fast=50, sma_slow=20).status_code == 422
    assert post(c, did, "nope").status_code == 422
    assert post(c, did, "sma_cross", fee_bps=-1).status_code == 422
    assert post(c, did, "sma_cross", stop_loss_pct=100).status_code == 422
    assert post(c, did, "sma_cross", bogus=1).status_code == 422
    a, b = post(c, did, "rsi_reversion").json()["result"], post(c, did, "rsi_reversion").json()["result"]
    for r in (a, b):  # the session's trial count is state of the server, not part of the computation
        assert sum(bool(t.get("session")) for t in r["tables"]) == 1
        r["tables"] = [t for t in r["tables"] if not t.get("session")]
    assert a == b
    nod = c.post("/api/simlab/run", json={"simulator": "strategy_tester"})
    assert nod.status_code == 422
    assert TestClient(create_app()).post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": "x"}).status_code == 409


def test_api_close_only_and_missing_values_and_short_data():
    c = TestClient(create_app())
    r = np.random.default_rng(1)
    px = 100 * np.exp(np.cumsum(0.01 * r.standard_normal(300)))
    df = pd.DataFrame({"date": pd.bdate_range("2021-01-01", periods=300).strftime("%Y-%m-%d"), "value": px})
    df.loc[40, "value"] = np.nan
    did = c.post("/api/uploads", files={"file": ("v.csv", df.to_csv(index=False).encode(), "text/csv")}).json()["dataset_id"]
    j = post(c, did, "sma_cross", stop_loss_pct=4).json()
    txt = " ".join(j["result"]["text"])
    assert "1 of 300 rows have a missing price" in txt and "No high/low" in txt
    reasons = {t[-1] for t in next(t for t in j["result"]["tables"] if t["title"] == "Trades")["rows"]}
    assert reasons <= {"signal", "stop-loss", "open (marked at last close)"}
    short = pd.DataFrame({"date": pd.bdate_range("2021-01-01", periods=25).strftime("%Y-%m-%d"), "value": px[:25]})
    d2 = c.post("/api/uploads", files={"file": ("s.csv", short.to_csv(index=False).encode(), "text/csv")}).json()["dataset_id"]
    r2 = post(c, d2)
    assert r2.status_code == 422 and r2.json()["error"]["type"] == "InsufficientDataError"


def test_strategy_never_touches_dataset_store_or_randomness():
    import pathlib

    src = pathlib.Path(st.__file__).read_text()
    assert "default_rng" not in src and "np.random" not in src and "add_upload" not in src and "add_provider_result" not in src
