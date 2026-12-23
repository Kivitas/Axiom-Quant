"""Simulation Lab pack ``pairs``: the ``pairs_tester`` simulator (statistical-arbitrage backtest on YOUR two series).

It is *simulated trading on real data - no real orders* (the Simulation Lab adds the watermark and banner).  Input: two
user-supplied series, either two columns of one dataset (``dataset_id`` + ``columns`` [+ ``params.y`` / ``params.x``]) or two
datasets (``dataset_id`` = the first dataset, plus ``series`` = [{dataset_id, column}, {dataset_id, column}], aligned on date;
rows with a missing value in either are dropped and counted).

Execution model (no look-ahead)
* Every bar t the hedge ratio beta_t, intercept and spread z-score z_t are computed from data up to bar t only
  (``rolling_ols``: the trailing window; ``kalman``: the prediction before y_t is seen; the Kalman noise ratio is a parameter and
  the observation variance a running mean of squared innovations).  ``static_full_sample`` is the deliberate exception: it uses
  the whole sample and is flagged LOOK-AHEAD (use it only to see how large the look-ahead bias is).
* A position state in {-1, 0, +1} (+1 = long the spread = long y, short beta x) is set from z_t at the close of bar t:
  enter at |z| > entry_z, exit at |z| < exit_z, optional stop at |z| > stop_z (no re-entry on that side until |z| < exit_z).
* The order executes at the NEXT bar's close (bar t+1, the price column you selected).  Shares are fixed at entry:
  y notional = side x N / (1 + |w|), x notional = -side x w x N / (1 + |w|) with w = beta on log prices and
  w = beta x px / py on raw prices (beta is then shares of x per share of y), N = position_fraction x equity (no leverage
  beyond position_fraction).  Costs: (fee_bps + slippage_bps) of the traded notional on every fill of both legs; optional borrow
  cost on short-leg notional per bar.  No margin calls, dividends, financing of long legs or taxes are modelled.
* Equity_t = cash + shares marked at close t.  Equity at bar t depends only on bars <= t (proved by the prefix-invariance test).

The ``spurious_paths`` block re-runs the whole pipeline on independent random walks (same length and volatility as your two
series, no drift) to show how often cointegration tests and naive regressions find a relationship that does not exist and what
Sharpe ratios the same rule earns from pure noise.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from axiom.app import strategy
from axiom.app.analyses_pairs import HEDGES, _ols, _pick_two, eg_test, hedge_signals
from axiom.app.kernel import (
    PERIODS,
    SEED,
    P,
    Resolved,
    Simulator,
    iso_dates,
    kv_block,
    need_rows,
    resolve_panel,
    series_block,
    table_block,
)
from axiom.app.state import AppState, InvalidInputError

MAX_TRADES_SHOWN = 300


def resolve(state: AppState, body: dict[str, Any]) -> Resolved:
    """Two columns of one dataset (``dataset_id`` + ``columns``) or two datasets (``series`` list)."""
    return resolve_panel(state, body)


def target_states(z: np.ndarray, entry: float, exit_: float, stop: float) -> np.ndarray:
    """Position state decided at the close of each bar from z up to that bar: +1 long spread, -1 short, 0 flat (NaN z -> flat)."""
    out = np.zeros(len(z), dtype=int)
    state, blocked = 0, 0
    for t, zt in enumerate(z):
        if np.isnan(zt):
            out[t] = 0
            continue
        if blocked != 0 and abs(zt) < exit_:
            blocked = 0
        if state == 0:
            if blocked == 0:
                if zt < -entry:
                    state = 1
                elif zt > entry:
                    state = -1
        elif (state == 1 and zt > -exit_) or (state == -1 and zt < exit_):
            state = 0
        elif stop > 0 and abs(zt) > stop:
            blocked, state = state, 0
        out[t] = state
    return out


def simulate_pair(py: np.ndarray, px: np.ndarray, beta: np.ndarray, target: np.ndarray, *, cash0: float, cost: float,
                  borrow_per_bar: float, frac: float, log: bool = True) -> dict[str, Any]:
    """Execute the position states on two price series.  The state set at the close of bar t-1 is filled at the close of bar t.
    Pure function: equity[t] depends on py[:t+1], px[:t+1], beta[:t], target[:t] only."""
    n = len(py)
    eq = np.empty(n)
    cash, sy, sx, pos = cash0, 0.0, 0.0, 0
    trades: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    traded = 0.0
    costs = 0.0
    for t in range(n):
        if t >= 1:
            d = int(target[t - 1])
            if d != pos:
                if pos != 0:
                    notional = abs(sy * py[t]) + abs(sx * px[t])
                    c = cost * notional
                    cash += sy * py[t] + sx * px[t] - c
                    traded += notional
                    costs += c
                    assert cur is not None
                    cur.update({"exit_idx": t, "pnl": cash - cur["cash_before"], "closed": True})
                    trades.append(cur)
                    cur, sy, sx = None, 0.0, 0.0
                if d != 0 and cash > 0:
                    b = float(beta[t - 1])
                    N = frac * cash
                    w = b if log else b * px[t] / py[t]  # raw prices: beta is a SHARE ratio, so dollar weight = beta*px/py
                    ny = d * N / (1.0 + abs(w))
                    nx = -d * w * N / (1.0 + abs(w))
                    c = cost * (abs(ny) + abs(nx))
                    cash += -ny - nx - c
                    traded += abs(ny) + abs(nx)
                    costs += c
                    sy, sx = ny / py[t], nx / px[t]
                    cur = {"side": d, "entry_idx": t, "beta": b, "cash_before": cash + ny + nx + c, "closed": False}
                    pos = d
                else:
                    pos = 0
        if pos != 0 and borrow_per_bar > 0:
            short = max(-sy, 0.0) * py[t] + max(-sx, 0.0) * px[t]
            cash -= borrow_per_bar * short
            costs += borrow_per_bar * short
        eq[t] = cash + sy * py[t] + sx * px[t]
    if cur is not None:
        cur.update({"exit_idx": n - 1, "pnl": eq[-1] - cur["cash_before"], "closed": False})
        trades.append(cur)
    return {"equity": eq, "trades": trades, "traded": traded, "costs": costs}


def run_pipeline(py: np.ndarray, px: np.ndarray, p: dict[str, Any]) -> dict[str, Any]:
    """Hedge signals -> position states -> execution, for price arrays (levels = log or raw prices as ``p['log']`` says)."""
    sy, sx = (np.log(py), np.log(px)) if p["log"] else (py, px)
    h = hedge_signals(sy, sx, p["hedge"], p["window"], p["kalman_q"], p["warmup"])
    tgt = target_states(h["z"], p["entry_z"], p["exit_z"], p["stop_z"])
    sim = simulate_pair(py, px, np.nan_to_num(h["beta"], nan=0.0), tgt, cash0=p["initial_cash"],
                        cost=(p["fee_bps"] + p["slippage_bps"]) / 1e4, borrow_per_bar=p["borrow_bps_annual"] / 1e4 / p["periods_per_year"],
                        frac=p["position_fraction"], log=p["log"])
    sim.update({"hedge": h, "target": tgt})
    return sim


def spurious_demo(py: np.ndarray, px: np.ndarray, p: dict[str, Any], rng: np.random.Generator, n_paths: int,
                  own_sharpe: float | None, years: float) -> list[dict[str, Any]]:
    """Independent random walks with the volatility of the two legs: false-positive rates of cointegration screening and the
    distribution of the strategy's Sharpe ratio on pure noise."""
    n = len(py)
    sig = [float(np.std(np.diff(np.log(v)), ddof=1)) for v in (py, px)]
    n_eg = n_t = n_df = 0
    sharpes, rets = [], []
    for _ in range(n_paths):
        ly = np.log(py[0]) + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, sig[0], n - 1))])
        lx = np.log(px[0]) + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, sig[1], n - 1))])
        e = eg_test(ly, lx[:, None], n_sim=1000)
        n_eg += e["p"] < 0.05
        n_df += e["stat"] < -2.86  # the ordinary Dickey-Fuller 5% value with a constant: wrong for regression residuals
        b, u, cov = _ols(ly, np.column_stack([np.ones(n), lx]))
        n_t += abs(b[1] / math.sqrt(cov[1, 1])) > 1.96
        r = run_pipeline(np.exp(ly), np.exp(lx), p)
        perf = strategy.perf(r["equity"], p["initial_cash"], years, p["periods_per_year"])
        sharpes.append(perf["sharpe"] if perf["sharpe"] is not None else 0.0)
        rets.append(perf["total_return"])
    return [{"n": n_paths, "eg": n_eg, "naive_t": n_t, "naive_df": n_df, "sharpe": np.array(sharpes), "ret": np.array(rets),
             "own_sharpe": own_sharpe}]


def s_pairs_tester(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    assert res is not None
    if not (p["exit_z"] < p["entry_z"]) or (p["stop_z"] > 0 and not p["entry_z"] < p["stop_z"]):
        raise InvalidInputError("thresholds must satisfy exit_z < entry_z < stop_z (stop_z = 0 disables the stop)")
    f = res.frame
    if p["y"] == "" and p["x"] == "" and len(res.names) > 2:
        i, j = 0, 1  # no legs named: the first two selected columns, stated in the output
        notes_extra = [f"y and x not named and {len(res.names)} columns selected: the first two ({res.names[0]!r} as y, "
                       f"{res.names[1]!r} as x) are used; name the legs with params y / x to choose"]
    else:
        i, j = _pick_two(res.names, p["y"], p["x"], ("y", "x"))
        notes_extra = []
    ok = f.notna().all(axis=1).to_numpy() & np.isfinite(f.to_numpy()).all(axis=1)
    notes = list(res.notes) + notes_extra
    if (~ok).any():
        notes.append(f"{int((~ok).sum())} of {len(f)} rows have a missing price in one of the two series and were dropped for this "
                     "simulation (stored data unchanged; the bars on either side of a gap become adjacent)")
    py, px = f.iloc[:, i].to_numpy(float)[ok], f.iloc[:, j].to_numpy(float)[ok]
    if np.any(py <= 0) or np.any(px <= 0):
        raise InvalidInputError("the pairs tester needs strictly positive prices in both series")
    index = f.index[ok]
    n = len(py)
    need_rows(n, max(100, p["window"] + 50, p["warmup"] + 50), "pairs tester")
    names = (res.names[i], res.names[j])
    r = run_pipeline(py, px, p)
    eq, h, trades = r["equity"], r["hedge"], r["trades"]
    years = strategy._years(index, n, p["periods_per_year"])
    m = strategy.perf(eq, p["initial_cash"], years, p["periods_per_year"])
    closed = [t for t in trades if t["closed"]]
    labels = iso_dates(index) or [str(k) for k in range(n)]
    in_mkt = float(np.mean(np.abs(np.concatenate([[0], r["target"][:-1]])) > 0))
    metrics = table_block("Pairs strategy (simulated, net of costs)", ["metric", "value"], [
        ["final equity", m["final_equity"]], ["total return", m["total_return"]], ["CAGR", m["cagr"]],
        ["annualised volatility", m["volatility"]], ["Sharpe ratio (risk-free rate 0)", m["sharpe"]],
        ["maximum drawdown", m["max_drawdown"]], ["round trips closed", len(closed)],
        ["win rate (closed)", (sum(t["pnl"] > 0 for t in closed) / len(closed)) if closed else None],
        ["time in market", in_mkt], ["turnover (traded notional / mean equity)", r["traded"] / float(np.mean(eq)) if float(np.mean(eq)) > 0 else None],
        ["costs paid (fees, slippage, borrow)", r["costs"]], ["bars", n]],
        f"{labels[0]} to {labels[-1]}; hedge = {p['hedge']}; {names[0]} (y) vs {names[1]} (x); costs {p['fee_bps']} bp fee + "
        f"{p['slippage_bps']} bp slippage per fill per leg. The comparison baseline is cash (0 return).")
    trade_rows = [[k + 1, "long spread" if t["side"] > 0 else "short spread", labels[t["entry_idx"]], labels[t["exit_idx"]],
                   t["exit_idx"] - t["entry_idx"], t["beta"], t["pnl"], "closed" if t["closed"] else "open at end (marked, no exit cost)"]
                  for k, t in enumerate(trades[:MAX_TRADES_SHOWN])]
    trades_tab = table_block("Trades", ["#", "side", "entry", "exit", "bars held", "hedge ratio at entry", "net P&L", "status"], trade_rows,
                      f"Entry/exit are fill bars (signal bar + 1). Showing {len(trade_rows)} of {len(trades)}.")
    sy, sx = (np.log(py), np.log(px)) if p["log"] else (py, px)
    e = eg_test(sy, sx[:, None], n_sim=1000)
    chk = kv_block("Cointegration check of the pair (full sample: look-ahead if used to choose the pair)", {
        "Engle-Granger ADF t": e["stat"], "p-value (Monte Carlo)": e["p"], "5% critical value": e["crit"]["5%"],
        "full-sample hedge ratio": float(e["beta"][0])},
        "A pair chosen because this test passed is selected on the outcome: the simulated performance below is conditional on that.")
    tabs = [metrics, chk, trades_tab]
    warn = [
        "SIMULATED TRADING ON REAL DATA - no real orders. Not evidence about future performance.",
        "No look-ahead in rolling_ols / kalman: the hedge ratio, intercept and z-score at bar t use only bars <= t, the order fills at "
        "bar t+1 (prefix-invariance tested). hedge = static_full_sample DOES look ahead (full-sample beta, intercept and spread "
        "volatility) and its results are not achievable."
        + ("  >>> YOU SELECTED static_full_sample: LOOK-AHEAD, results overstate what was tradeable. <<<" if p["hedge"] == "static_full_sample" else ""),
        "Parameters (window, thresholds, the pair itself) were chosen by you, probably after seeing this data: that is look-ahead "
        "in the research process even though the backtest is causal.  Trying many parameter sets or pairs and keeping the best "
        "inflates results (see the noise distribution below).",
        "Shorting is assumed always available at the close price; no margin, no financing of long legs, no dividends, no taxes; "
        "prices are the series you supplied (adjusted or not).",
    ]
    if p["spurious_paths"] > 0:
        rng = np.random.default_rng(seed)
        d = spurious_demo(py, px, p, rng, p["spurious_paths"], m["sharpe"], years)[0]
        k = d["n"]
        se = lambda c: math.sqrt(max(c / k * (1 - c / k), 1e-12) / k)  # noqa: E731
        sh = d["sharpe"]
        own = d["own_sharpe"]
        tabs.append(table_block(
            f"Independent random walks ({k} paths, same length and volatility, zero drift): what 'cointegration' screening finds in noise",
            ["procedure", "share of independent pairs flagged", "binomial s.e.", "correct rate if the test is valid"],
            [["Engle-Granger, Monte-Carlo critical values (5%)", d["eg"] / k, se(d["eg"]), 0.05],
             ["ordinary Dickey-Fuller critical value (-2.86) on regression residuals", d["naive_df"] / k, se(d["naive_df"]), 0.05],
             ["naive regression: |t| of the slope > 1.96 (spurious regression)", d["naive_t"] / k, se(d["naive_t"]), 0.05]],
            "Independent random walks have NO relationship, yet naive procedures call most of them related.  Only the first row is "
            "a valid test; screening many pairs still yields about 5% false pairs at the 5% level."))
        tabs.append(table_block("Same strategy on those independent random walks (pure noise, net of costs)", ["statistic", "value"],
                         [["mean Sharpe", float(sh.mean())], ["5th percentile Sharpe", float(np.percentile(sh, 5))],
                          ["median Sharpe", float(np.percentile(sh, 50))], ["95th percentile Sharpe", float(np.percentile(sh, 95))],
                          ["share of noise paths with positive net return", float(np.mean(d["ret"] > 0))],
                          ["your Sharpe", own],
                          ["share of noise paths with Sharpe >= yours", None if own is None else float(np.mean(sh >= own))]],
                         "If your Sharpe is not clearly in the upper tail of this noise distribution, the result is not distinguishable from "
                         "luck for these parameters (and picking the best of many trials shifts the whole distribution up)."))
    drawdown = eq / np.maximum.accumulate(np.concatenate([[p["initial_cash"]], eq]))[1:] - 1.0
    dated = isinstance(index, pd.DatetimeIndex)

    def sr(title: str, cols: dict[str, Any]) -> dict[str, Any]:
        return series_block(title, cols, labels if dated else None, x=None if dated else list(range(n)), x_label="bar")

    series = [sr("Equity (simulated)", {"equity": eq}), sr("Drawdown", {"drawdown": drawdown}), sr("Hedge ratio", {"beta": h["beta"]}),
              sr("Spread z-score and thresholds", {"z": h["z"], "+entry": np.full(n, p["entry_z"]), "-entry": np.full(n, -p["entry_z"]),
                                                   "+exit": np.full(n, p["exit_z"]), "-exit": np.full(n, -p["exit_z"])})]
    return {"tables": tabs, "series": series, "text": notes + warn}


PARAMS = [
    P("hedge", "str", "rolling_ols", choices=HEDGES, description="static_full_sample LOOKS AHEAD"),
    P("y", "str", "", description="dependent leg column (blank: first of exactly two selected columns)"),
    P("x", "str", "", description="hedge leg column (blank: second of exactly two)"),
    P("log", "bool", True, description="spread on log prices (else raw prices)"),
    P("window", "int", 60, 20, 1000, description="rolling-OLS window"),
    P("kalman_q", "float", 1e-4, 1e-8, 1e-1, description="Kalman state noise as a fraction of observation noise"),
    P("warmup", "int", 30, 10, 500, description="Kalman initialisation bars"),
    P("entry_z", "float", 2.0, 0.5, 6.0), P("exit_z", "float", 0.5, 0.0, 3.0),
    P("stop_z", "float", 4.0, 0.0, 10.0, description="0 disables the stop"),
    P("initial_cash", "float", 100000.0, 1.0, 1e12), P("fee_bps", "float", 5.0, 0.0, 500.0), P("slippage_bps", "float", 2.0, 0.0, 500.0),
    P("borrow_bps_annual", "float", 0.0, 0.0, 5000.0, description="borrow cost on short-leg notional, per year"),
    P("position_fraction", "float", 1.0, 0.01, 1.0, description="gross exposure as a fraction of equity"),
    PERIODS, P("spurious_paths", "int", 100, 0, 500, description="independent random-walk pairs for the false-positive demonstration (0 = off)"),
    SEED,
]

SIMULATORS_EXT: list[Simulator] = [
    Simulator("pairs_tester", "Pairs / stat-arb tester on your data",
              "Backtests a z-score mean-reversion rule on the spread of TWO of your series (two columns of one dataset, or two datasets "
              "via 'series') with rolling-OLS or Kalman hedge ratios (causal), or a full-sample hedge ratio (look-ahead, flagged), "
              "next-bar fills, fees, slippage and borrow cost, and shows what the same rule and cointegration screening do on independent "
              "random walks (false-positive rates, noise Sharpe distribution). Simulated trading on real data - no real orders. "
              "Limits: pair selection and parameters are chosen after seeing the data; no margin/financing; low power of cointegration "
              "tests; results are not evidence about the future.",
              PARAMS, s_pairs_tester, needs_dataset=True, resolver=resolve),
]
