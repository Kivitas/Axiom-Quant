"""Strategy tester: replay a rule over the user's own OHLC(V) series with costs (simulator "strategy_tester").

This is *simulated trading on real data - no real orders*. The output is a simulation, never data, and a backtest on past data
is not evidence of future performance.

Execution model (no look-ahead):
  * a rule produces a target weight w_t (fraction of equity, +long / -short) from bars <= t only (indicators are causal);
  * the order is filled at bar t+1's open (bar t+1's close when the dataset has no open column);
  * a buy pays open*(1+slippage), a sell receives open*(1-slippage); a fee of fee_bps*notional is charged on every fill;
  * target shares = w * equity_at_open / (open * (1 + slippage) * (1 + fee)) (fractional shares; entry costs reserved);
  * stop-loss / take-profit are resting orders at entry*(1 -/+ pct): with high/low they fill intrabar at the level (at the open if
    the bar gaps through it; if both are touched intrabar the stop is assumed first;
    a level already passed at the open fills first); with close-only data they are tested on the
    close and executed at the next bar's open. After a stop-out the rule must change its signal before the position is re-entered;
  * no borrow/financing cost, margin call, dividend or tax is modelled; leverage only via vol_target's max_leverage;
  * equity at close t = cash + shares * close_t. The position held over bar t is the one set by the signal at t-1.
Buy-and-hold uses the same entry bar, costs and position fraction: all rules and the benchmark start after the longest
warm-up among them, and metrics use per-bar equity returns (rf = 0) over that common window.

Session trial log: ``run`` describes every configuration it tried (``result["strategy"]["trial_records"]``: a hash and the
per-period Sharpe moments). The app's PARENT process passes each simulation answer through ``add_session_trials``, which keeps
them per table hash and replaces the records by a "Trials this session" table with a deflated Sharpe ratio. Worker processes
have their own memory, so ``run`` itself keeps nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from axiom.app import indicators as ind
from axiom.app.kernel import PERIODS, P, Resolved, need_rows, series_block, table_block, validate_params
from axiom.app.state import InvalidInputError

RULES = ["buy_hold", "sma_cross", "ema_cross", "rsi_reversion", "bollinger_reversion", "macd_cross", "donchian_breakout",
         "momentum", "vol_target"]
NOT_EVIDENCE = "A backtest on past data is not evidence of future performance."
MAX_TABLE_ROWS = 2000
ALPHA = 0.05

PARAMS: list[dict[str, Any]] = [
    P("rule", "str", "sma_cross", choices=RULES),
    P("initial_cash", "float", 10000.0, 1.0, 1e12),
    P("fee_bps", "float", 5.0, 0.0, 1000.0, description="fee per fill, basis points of traded notional"),
    P("slippage_bps", "float", 5.0, 0.0, 1000.0, description="adverse price slippage per fill, basis points"),
    P("allow_short", "bool", False),
    P("position_fraction", "float", 1.0, 0.01, 1.0, description="fraction of equity allocated at a full signal"),
    P("stop_loss_pct", "float", None, 0.01, 99.99, description="optional stop-loss, percent from entry"),
    P("take_profit_pct", "float", None, 0.01, 1000.0, description="optional take-profit, percent from entry"),
    PERIODS,
    P("sma_fast", "int", 20, 1, 5000), P("sma_slow", "int", 50, 2, 5000),
    P("ema_fast", "int", 12, 1, 5000), P("ema_slow", "int", 26, 2, 5000),
    P("macd_fast", "int", 12, 1, 5000), P("macd_slow", "int", 26, 2, 5000), P("macd_signal", "int", 9, 1, 5000),
    P("rsi_period", "int", 14, 2, 5000), P("rsi_buy", "float", 30.0, 0.0, 100.0), P("rsi_sell", "float", 70.0, 0.0, 100.0),
    P("rsi_exit", "float", 50.0, 0.0, 100.0),
    P("bb_period", "int", 20, 2, 5000), P("bb_k", "float", 2.0, 0.1, 10.0),
    P("donchian_entry", "int", 20, 2, 5000), P("donchian_exit", "int", 10, 1, 5000),
    P("mom_lookback", "int", 126, 1, 5000),
    P("vol_target", "float", 0.10, 0.001, 5.0, description="annualised volatility target (vol_target rule)"),
    P("vol_window", "int", 20, 2, 5000), P("max_leverage", "float", 1.0, 0.1, 3.0),
    P("rebalance_band", "float", 0.1, 0.0, 1.0, description="vol_target: rebalance only when the weight moves by this much"),
]
LIST_PARAMS = {"compare_rules": RULES}


# ------------------------------------------------------------------------------------------------ rules (causal signals)
Bars = dict[str, np.ndarray]


def _sgn(x: np.ndarray) -> np.ndarray:
    return np.sign(np.nan_to_num(x, nan=0.0))


def _state_machine(n: int, step: Callable[[int, float], float], allow_short: bool) -> np.ndarray:
    out, state = np.zeros(n), 0.0
    for t in range(n):
        state = step(t, state)
        if not allow_short and state < 0:
            state = 0.0
        out[t] = state
    return out


def sig_buy_hold(b: Bars, p: dict[str, Any]) -> np.ndarray:
    return np.ones(len(b["close"]))


def sig_sma_cross(b: Bars, p: dict[str, Any]) -> np.ndarray:
    return _sgn(ind.sma(b["close"], p["sma_fast"]) - ind.sma(b["close"], p["sma_slow"]))


def sig_ema_cross(b: Bars, p: dict[str, Any]) -> np.ndarray:
    return _sgn(ind.ema(b["close"], p["ema_fast"]) - ind.ema(b["close"], p["ema_slow"]))


def sig_macd_cross(b: Bars, p: dict[str, Any]) -> np.ndarray:
    line, sig, _ = ind.macd(b["close"], p["macd_fast"], p["macd_slow"], p["macd_signal"])
    return _sgn(line - sig)


def sig_momentum(b: Bars, p: dict[str, Any]) -> np.ndarray:
    c, L = b["close"], p["mom_lookback"]
    out = np.zeros(len(c))
    out[L:] = np.sign(c[L:] / c[:-L] - 1.0)
    return out


def sig_vol_target(b: Bars, p: dict[str, Any]) -> np.ndarray:
    rv = ind.rolling_vol(b["close"], p["vol_window"], p["periods_per_year"])
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(rv > 0, p["vol_target"] / rv, 0.0)
    return np.clip(np.nan_to_num(w, nan=0.0, posinf=0.0), 0.0, p["max_leverage"])


def _rsi_rule(b: Bars, p: dict[str, Any], short: bool) -> np.ndarray:
    r = ind.rsi(b["close"], p["rsi_period"])

    def step(t: int, s: float) -> float:
        v = r[t]
        if not np.isfinite(v):
            return s
        if s > 0 and v >= p["rsi_exit"]:
            s = 0.0
        elif s < 0 and v <= p["rsi_exit"]:
            s = 0.0
        if s == 0.0:
            s = 1.0 if v < p["rsi_buy"] else -1.0 if v > p["rsi_sell"] else 0.0
        return s

    return _state_machine(len(r), step, short)


def _boll_rule(b: Bars, p: dict[str, Any], short: bool) -> np.ndarray:
    c = b["close"]
    up, mid, lo = ind.bollinger(c, p["bb_period"], p["bb_k"])

    def step(t: int, s: float) -> float:
        if not np.isfinite(mid[t]):
            return s
        if s > 0 and c[t] >= mid[t]:
            s = 0.0
        elif s < 0 and c[t] <= mid[t]:
            s = 0.0
        if s == 0.0:
            s = 1.0 if c[t] < lo[t] else -1.0 if c[t] > up[t] else 0.0
        return s

    return _state_machine(len(c), step, short)


def _donchian_rule(b: Bars, p: dict[str, Any], short: bool) -> np.ndarray:
    c = b["close"]
    hi, lo = b.get("high", c), b.get("low", c)
    prior = lambda a: np.concatenate([[np.nan], a[:-1]])  # noqa: E731  (channels end at t-1: the breakout bar is not in them)
    en_hi, en_lo = prior(ind.donchian(hi, lo, p["donchian_entry"])[0]), prior(ind.donchian(hi, lo, p["donchian_entry"])[2])
    ex_hi, ex_lo = prior(ind.donchian(hi, lo, p["donchian_exit"])[0]), prior(ind.donchian(hi, lo, p["donchian_exit"])[2])

    def step(t: int, s: float) -> float:
        if not np.isfinite(en_hi[t]) or not np.isfinite(ex_hi[t]):
            return s
        if s > 0 and c[t] < ex_lo[t]:
            s = 0.0
        elif s < 0 and c[t] > ex_hi[t]:
            s = 0.0
        if s == 0.0:
            s = 1.0 if c[t] > en_hi[t] else -1.0 if c[t] < en_lo[t] else 0.0
        return s

    return _state_machine(len(c), step, short)


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    fn: Callable[[Bars, dict[str, Any], bool], np.ndarray]
    warmup: Callable[[dict[str, Any]], int]
    stateful_short: bool = False  # rule handles allow_short itself (otherwise negative values are clipped to 0)


def _wrap(f: Callable[[Bars, dict[str, Any]], np.ndarray]) -> Callable[[Bars, dict[str, Any], bool], np.ndarray]:
    return lambda b, p, short: f(b, p) if short else np.maximum(f(b, p), 0.0)


RULE_DEFS: dict[str, Rule] = {r.id: r for r in [
    Rule("buy_hold", "Buy and hold", _wrap(sig_buy_hold), lambda p: 1),
    Rule("sma_cross", "SMA crossover", _wrap(sig_sma_cross), lambda p: p["sma_slow"]),
    Rule("ema_cross", "EMA crossover", _wrap(sig_ema_cross), lambda p: p["ema_slow"]),
    Rule("rsi_reversion", "RSI mean reversion", _rsi_rule, lambda p: p["rsi_period"] + 1),
    Rule("bollinger_reversion", "Bollinger mean reversion", _boll_rule, lambda p: p["bb_period"]),
    Rule("macd_cross", "MACD signal-line cross", _wrap(sig_macd_cross), lambda p: p["macd_slow"] + p["macd_signal"]),
    Rule("donchian_breakout", "Donchian channel breakout", _donchian_rule, lambda p: max(p["donchian_entry"], p["donchian_exit"]) + 1),
    Rule("momentum", "Time-series momentum", _wrap(sig_momentum), lambda p: p["mom_lookback"] + 1),
    Rule("vol_target", "Volatility targeting (long)", lambda b, p, short: sig_vol_target(b, p), lambda p: p["vol_window"] + 1),
]}


def check_params(p: dict[str, Any]) -> None:
    if p["sma_fast"] >= p["sma_slow"]:
        raise InvalidInputError("sma_fast must be smaller than sma_slow")
    if p["ema_fast"] >= p["ema_slow"]:
        raise InvalidInputError("ema_fast must be smaller than ema_slow")
    if p["macd_fast"] >= p["macd_slow"]:
        raise InvalidInputError("macd_fast must be smaller than macd_slow")
    if not p["rsi_buy"] < p["rsi_exit"] < p["rsi_sell"]:
        raise InvalidInputError("rsi thresholds must satisfy rsi_buy < rsi_exit < rsi_sell")
    if p["donchian_exit"] > p["donchian_entry"]:
        raise InvalidInputError("donchian_exit must be <= donchian_entry")


# ------------------------------------------------------------------------------------------------ execution engine
@dataclass
class Backtest:
    equity: np.ndarray
    shares: np.ndarray  # shares held at each bar's close
    target: np.ndarray  # target weight set by the signal at each bar's close (executes next bar)
    fills: list[dict[str, Any]] = field(default_factory=list)
    trades: list[dict[str, Any]] = field(default_factory=list)
    initial_cash: float = 0.0


class _Book:
    """Cash, shares, fills and round-trip trades with average-cost accounting."""

    def __init__(self, cash: float, fee: float, slip: float):
        self.cash, self.sh, self.fee, self.slip = cash, 0.0, fee, slip
        self.fills: list[dict[str, Any]] = []
        self.trades: list[dict[str, Any]] = []
        self.cur: dict[str, Any] | None = None

    def trade(self, t: int, delta: float, ref: float, reason: str) -> None:
        if delta == 0.0:
            return
        d_sign = 1.0 if delta > 0 else -1.0
        px = ref * (1.0 + d_sign * self.slip)
        parts = [-self.sh, delta + self.sh] if self.sh * delta < 0 and abs(delta) > abs(self.sh) else [delta]
        for k, d in enumerate(parts):
            fee = abs(d) * px * self.fee
            self.cash -= d * px + fee
            self.fills.append({"idx": t, "shares": d, "price": px, "fee": fee, "reason": reason})
            self._account(t, d, px, fee, reason)
            self.sh = 0.0 if (k == 0 and len(parts) == 2) else self.sh + d

    def _account(self, t: int, d: float, px: float, fee: float, reason: str) -> None:
        cur, s = self.cur, math.copysign(1.0, d)
        if cur is None or self.sh == 0.0:
            self.cur = {"side": s, "entry_idx": t, "avg": px, "qty": abs(d), "maxq": abs(d), "realized": 0.0, "fees": fee,
                        "notional": abs(d) * px, "exit_val": 0.0, "exit_qty": 0.0}
        elif s == cur["side"]:
            tot = cur["qty"] + abs(d)
            cur["avg"] = (cur["avg"] * cur["qty"] + px * abs(d)) / tot
            cur["qty"], cur["maxq"] = tot, max(cur["maxq"], tot)
            cur["fees"] += fee
            cur["notional"] += abs(d) * px
        else:
            cur["realized"] += cur["side"] * (px - cur["avg"]) * abs(d)
            cur["qty"] -= abs(d)
            cur["fees"] += fee
            cur["exit_val"] += px * abs(d)
            cur["exit_qty"] += abs(d)
            if cur["qty"] <= 1e-12 * max(1.0, cur["maxq"]):
                self._finish(t, True, reason)

    def _finish(self, t: int, closed: bool, reason: str, mark: float | None = None) -> None:
        c = self.cur
        assert c is not None
        realized = c["realized"] + (0.0 if closed else c["side"] * (mark - c["avg"]) * c["qty"])  # type: ignore[operator]
        pnl = realized - c["fees"]
        exit_px = c["exit_val"] / c["exit_qty"] if closed else mark
        self.trades.append({
            "side": "long" if c["side"] > 0 else "short", "entry_idx": c["entry_idx"], "entry_price": c["avg"], "exit_idx": t,
            "exit_price": exit_px, "shares": c["maxq"], "pnl": pnl, "return": pnl / c["notional"] if c["notional"] else None,
            "fees": c["fees"], "reason": reason if closed else "open (marked at last close)", "closed": closed})
        self.cur = None


def simulate(o: np.ndarray, h: np.ndarray | None, l: np.ndarray | None, c: np.ndarray, target: np.ndarray, *,
             initial_cash: float, fee_bps: float, slippage_bps: float, stop_loss_pct: float | None = None,
             take_profit_pct: float | None = None, band: float = 0.0) -> Backtest:
    """Run target weights (set at each bar's close) through the execution model in the module docstring.

    ``h``/``l`` None means close-only stops. Pure function of its inputs; bar t's state depends on bars <= t only.
    """
    n = len(c)
    fee, slip = fee_bps / 1e4, slippage_bps / 1e4
    stop = None if stop_loss_pct is None else stop_loss_pct / 100.0
    tp = None if take_profit_pct is None else take_profit_pct / 100.0
    book = _Book(initial_cash, fee, slip)
    eq, shs = np.empty(n), np.empty(n)
    cur_w, blocked, pend_exit = 0.0, 0.0, None
    for t in range(n):
        if pend_exit is not None:
            if book.sh != 0.0:
                blocked = math.copysign(1.0, book.sh)
                book.trade(t, -book.sh, o[t], pend_exit)
                cur_w = 0.0
            pend_exit = None
        elif t >= 1:
            tgt = float(target[t - 1])
            if blocked != 0.0:
                if np.sign(tgt) != blocked:
                    blocked = 0.0
                else:
                    tgt = 0.0
            diff = abs(tgt - cur_w)
            if diff > 1e-12 and (band <= 0.0 or np.sign(tgt) != np.sign(cur_w) or tgt == 0.0 or diff >= band):
                equity_open = book.cash + book.sh * o[t]
                denom = o[t] * (1.0 + slip) * (1.0 + fee)
                want = tgt * max(equity_open, 0.0) / denom if denom > 0 else 0.0
                book.trade(t, want - book.sh, o[t], "signal")
                cur_w = tgt
        if book.sh != 0.0 and (stop is not None or tp is not None) and book.cur is not None:
            side, e = math.copysign(1.0, book.sh), book.cur["avg"]
            s_lv = None if stop is None else e * (1.0 - side * stop)
            t_lv = None if tp is None else e * (1.0 + side * tp)
            if h is not None and l is not None:
                lo_hit, hi_hit = l[t], h[t]
                stop_hit = s_lv is not None and ((lo_hit <= s_lv) if side > 0 else (hi_hit >= s_lv))
                tp_hit = t_lv is not None and ((hi_hit >= t_lv) if side > 0 else (lo_hit <= t_lv))
                px, why = None, ""
                # a level already passed at the open fills there, before anything later in the bar
                if t_lv is not None and ((o[t] >= t_lv) if side > 0 else (o[t] <= t_lv)):
                    px, why = o[t], "take-profit"
                elif stop_hit:
                    px, why = (min(o[t], s_lv) if side > 0 else max(o[t], s_lv)), "stop-loss"  # type: ignore[type-var,arg-type]
                elif tp_hit:
                    px, why = (max(o[t], t_lv) if side > 0 else min(o[t], t_lv)), "take-profit"  # type: ignore[type-var,arg-type]
                if px is not None:
                    blocked = side
                    book.trade(t, -book.sh, float(px), why)
                    cur_w = 0.0
            else:
                if s_lv is not None and ((c[t] <= s_lv) if side > 0 else (c[t] >= s_lv)):
                    pend_exit = "stop-loss"
                elif t_lv is not None and ((c[t] >= t_lv) if side > 0 else (c[t] <= t_lv)):
                    pend_exit = "take-profit"
        eq[t] = book.cash + book.sh * c[t]
        shs[t] = book.sh
    if book.cur is not None:
        book._finish(n - 1, False, "", mark=float(c[-1]))
    return Backtest(eq, shs, np.asarray(target, float), book.fills, book.trades, initial_cash)


# ------------------------------------------------------------------------------------------------ metrics
def _years(index: pd.Index, n: int, ppy: int) -> float:
    if isinstance(index, pd.DatetimeIndex) and n > 1:
        return max((index[-1] - index[0]).days, 1) / 365.25
    return n / ppy


def perf(equity: np.ndarray, e0: float, years: float, ppy: int) -> dict[str, float | None]:
    prev = np.concatenate([[e0], equity[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = equity / prev - 1.0
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else float("nan")
    path = np.concatenate([[e0], equity])
    dd = path / np.maximum.accumulate(path) - 1.0
    final = float(equity[-1])
    return {
        "final_equity": final,
        "total_return": final / e0 - 1.0,
        "cagr": (final / e0) ** (1.0 / years) - 1.0 if years > 0 and final > 0 else None,
        "volatility": sd * math.sqrt(ppy) if np.isfinite(sd) else None,
        "sharpe": float(np.mean(r)) / sd * math.sqrt(ppy) if np.isfinite(sd) and sd > 0 else None,
        "max_drawdown": float(dd.min()),
        "mean_r": float(np.mean(r)), "sd_r": sd, "n": float(len(r)),
    }


def _summ(bt: Backtest, c: np.ndarray, years: float, ppy: int) -> dict[str, Any]:
    m = perf(bt.equity, bt.initial_cash, years, ppy)
    closed = [t for t in bt.trades if t["closed"]]
    notional = sum(abs(f["shares"]) * f["price"] for f in bt.fills)
    m.update({
        "trades_closed": len(closed),
        "win_rate": (sum(t["pnl"] > 0 for t in closed) / len(closed)) if closed else None,
        "turnover": notional / float(np.mean(bt.equity)) if np.mean(bt.equity) > 0 else None,
        "turnover_per_year": notional / float(np.mean(bt.equity)) / years if years > 0 and np.mean(bt.equity) > 0 else None,
        "time_in_market": float(np.mean(bt.shares != 0.0)),
    })
    return m


def _p_two_sided(mean_r: float, sd_r: float, n: float) -> float | None:
    if not (sd_r > 0 and np.isfinite(sd_r)):
        return None
    t = mean_r / (sd_r / math.sqrt(n))
    return math.erfc(abs(t) / math.sqrt(2.0))  # normal approximation, ignores autocorrelation


def holm(pvals: list[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values (None stays None and is not counted as a rejection candidate but still as a test)."""
    k = len(pvals)
    order = sorted((i for i, p in enumerate(pvals) if p is not None), key=lambda i: pvals[i])  # type: ignore[arg-type,return-value]
    out: list[float | None] = [None] * k
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (k - rank) * pvals[i]))  # type: ignore[operator]
        out[i] = run
    return out


# ------------------------------------------------------------------------------------------------ session trial log
MAX_TRIAL_TABLES = 100
MAX_TRIALS = 2000  # per table
_TRIAL_PARAMS = {"sma_cross": ("sma_fast", "sma_slow"), "ema_cross": ("ema_fast", "ema_slow"),
                 "macd_cross": ("macd_fast", "macd_slow", "macd_signal"),
                 "rsi_reversion": ("rsi_period", "rsi_buy", "rsi_sell", "rsi_exit"), "bollinger_reversion": ("bb_period", "bb_k"),
                 "donchian_breakout": ("donchian_entry", "donchian_exit"), "momentum": ("mom_lookback",),
                 "vol_target": ("vol_target", "vol_window", "max_leverage", "rebalance_band", "periods_per_year"), "buy_hold": ()}


def trial_key(rule: str, params: dict[str, Any], column: str) -> str:
    """Hash of what determines a configuration's returns: price column, rule, that rule's parameters, costs, sizing, stops."""
    names = ["fee_bps", "slippage_bps", "position_fraction", "stop_loss_pct", "take_profit_pct", *_TRIAL_PARAMS[rule]]
    if rule not in ("buy_hold", "vol_target"):
        names.append("allow_short")
    spec = {"rule": rule, "column": column, **{n: params[n] for n in names}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _sharpe_numbers(bt: Backtest, start: int) -> tuple[float, int, float, float] | None:
    """(per-period Sharpe, observations, skewness, kurtosis) over the evaluation window; None if it has no Sharpe."""
    from axiom.backtest.validation import sharpe_moments

    lo = start + 1 if start > 0 else 0
    eq = bt.equity[lo:]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = eq / np.concatenate([[bt.initial_cash], eq[:-1]]) - 1.0
    if len(r) < 3 or not np.isfinite(r).all() or not np.std(r, ddof=1) > 0:
        return None
    m = sharpe_moments(r)
    return (m["sr"], m["n"], m["skew"], m["kurt"]) if all(math.isfinite(v) for v in m.values()) else None


class TrialStore:
    """Configurations tried per table in this server session: only hashes and Sharpe numbers, bounded in both directions.

    A full table takes no new entries and the least recently used table is dropped, and both make the count a lower bound.
    """

    def __init__(self, max_tables: int = MAX_TRIAL_TABLES, max_trials: int = MAX_TRIALS) -> None:
        self.max_tables, self.max_trials = max_tables, max_trials
        self._tables: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._evicted = False

    def record(self, table: str, trials: dict[str, tuple | None]) -> tuple[dict[str, tuple | None], int, bool]:
        """Add ``trials`` (key -> Sharpe numbers); returns (all trials of the table, how many were new, is a lower bound).
        A known key keeps one entry, with the latest numbers."""
        with self._lock:
            entry = self._tables.pop(table, None) or {"trials": {}, "full": False}
            self._tables[table] = entry
            while len(self._tables) > self.max_tables:
                self._tables.popitem(last=False)
                self._evicted = True
            new = 0
            for key, numbers in trials.items():
                if key not in entry["trials"]:
                    if len(entry["trials"]) >= self.max_trials:
                        entry["full"] = True
                        continue
                    new += 1
                entry["trials"][key] = numbers
            return dict(entry["trials"]), new, entry["full"] or self._evicted


_STORE_LOCK = threading.Lock()


def trial_store(state: Any) -> TrialStore:
    """The session's store, kept on the app state (created on first use)."""
    with _STORE_LOCK:
        if getattr(state, "trials", None) is None:
            state.trials = TrialStore()
        return state.trials


def session_table(trials: dict[str, tuple | None], lower_bound: bool, current: dict[str, str],
                  periods_per_year: int) -> dict[str, Any]:
    """The "Trials this session" table. ``current``: key -> rule name of the configurations of this run."""
    from axiom.backtest.validation import deflated_sharpe

    n = len(trials)
    have = {k: v for k, v in trials.items() if v is not None}
    rows: list[list[Any]] = [["distinct configurations tried on this table", f"at least {n}" if lower_bound else n],
                             ["with a defined Sharpe ratio", len(have)]]
    why = ""
    if len(have) < 2:
        why = ("fewer than 2 configurations with a defined Sharpe ratio, so the spread of Sharpe across trials cannot be "
               "estimated")
    else:
        sharpes = np.array([v[0] for v in have.values()])
        var = float(np.var(sharpes, ddof=1))
        if np.ptp(sharpes) <= 1e-12 * max(1.0, float(np.abs(sharpes).max())):
            why = "all trials have the same Sharpe ratio, so the spread across trials is zero and deflation would do nothing"
    if not why:
        key = max(have, key=lambda k: have[k][0])
        sr, obs, skew, kurt = have[key]
        d = deflated_sharpe(sr, obs, n, var, skew, kurt)
        which = f"{current[key]} (in this run)" if key in current else f"one from an earlier run (configuration {key[:8]})"
        rows += [["best configuration", which], ["its Sharpe ratio (ann.)", sr * math.sqrt(periods_per_year)],
                 ["spread of Sharpe across trials (ann. s.d.)", math.sqrt(var * periods_per_year)],
                 ["expected best Sharpe if all trials had none (ann.)", d["sr0"] * math.sqrt(periods_per_year)]]
        if math.isfinite(d["dsr"]):
            rows.append(["deflated Sharpe ratio of the best", d["dsr"]])
        else:
            why = "the skewness and kurtosis of the best configuration give no positive variance"
    if why:
        rows.append(["deflated Sharpe ratio of the best", f"not computed: {why}"])
    note = ("Deflated Sharpe (Bailey and Lopez de Prado): confidence that the best Sharpe exceeds what the luckiest of this many "
            "worthless trials would show; the variance across trials is that of the session's own trial Sharpes. Rough: the "
            "trials are correlated (which makes the count too high and can make the spread too small), a few trials estimate "
            "the spread badly, evaluation windows differ with warm-up, and anything tried outside this server session is not "
            "counted. A re-run of the same configuration does not raise the count.")
    return {**table_block("Trials this session", ["name", "value"], rows, note), "session": True}


def add_session_trials(state: Any, raw: bytes) -> bytes:
    """Record the trials of a simulation answer (JSON bytes) in ``state`` and add the table; other answers pass unchanged.
    Call it in the process that owns ``state``."""
    if b'"trial_records"' not in raw:
        return raw
    out = json.loads(raw)
    result = out.get("result") or {}
    records = (result.get("strategy") or {}).pop("trial_records", None)
    table = next((p.get("table_sha256") for p in out.get("provenance", []) if p.get("table_sha256")), None)
    if not records or not table:
        return raw
    trials = {t["key"]: None if t["sharpe"] is None else (t["sharpe"], t["n"], t["skew"], t["kurt"]) for t in records}
    all_trials, _, lower = trial_store(state).record(table, trials)
    result["tables"].append(session_table(all_trials, lower, {t["key"]: t["rule"] for t in records},
                                          records[0]["periods_per_year"]))
    return json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


# ------------------------------------------------------------------------------------------------ simulator entry point
def _prepare(res: Resolved) -> tuple[Bars, pd.Index, list[str]]:
    f = res.frame
    notes = list(res.notes)
    cols = [k for k in ("open", "high", "low", "close") if k in f.columns]
    ok = np.ones(len(f), bool)
    for k in cols:
        v = f[k].to_numpy(float)
        ok &= np.isfinite(v)
    if (f[cols].to_numpy(float)[ok] <= 0).any():
        raise InvalidInputError("the strategy tester needs strictly positive prices")
    if (~ok).any():
        notes.append(f"{int((~ok).sum())} of {len(f)} rows have a missing price and were dropped for this simulation "
                     "(stored dataset unchanged; the bars on either side of a gap become adjacent)")
    f = f[ok]
    bars = {k: f[k].to_numpy(float) for k in f.columns if k != "volume"}
    return bars, f.index, notes


def _run_rule(rule: str, params: dict[str, Any], bars: Bars, index: pd.Index,
              start: int = 0) -> tuple[Backtest, np.ndarray, dict[str, Any]]:
    """``start``: first bar whose signal may trade (fills from start+1); metrics cover the bars from there on."""
    c = bars["close"]
    o = bars.get("open", c)
    hl = ("high" in bars and "low" in bars)
    rd = RULE_DEFS[rule]
    raw = rd.fn(bars, params, bool(params["allow_short"]))
    tgt = params["position_fraction"] * raw
    tgt[:start] = 0.0
    bt = simulate(o, bars.get("high") if hl else None, bars.get("low") if hl else None, c, tgt,
                  initial_cash=params["initial_cash"], fee_bps=params["fee_bps"], slippage_bps=params["slippage_bps"],
                  stop_loss_pct=params["stop_loss_pct"], take_profit_pct=params["take_profit_pct"],
                  band=params["rebalance_band"] if rule == "vol_target" else 0.0)
    lo = start + 1 if start > 0 else 0
    window = Backtest(bt.equity[lo:], bt.shares[lo:], bt.target[lo:], bt.fills, bt.trades, bt.initial_cash)
    idx = index[max(lo - 1, 0):]
    years = _years(idx, len(c) - lo, params["periods_per_year"])
    return bt, raw, _summ(window, c[lo:], years, params["periods_per_year"])


def run(res: Resolved, params: dict[str, Any]) -> dict[str, Any]:
    """Build the full result for ``params`` (validated against ``PARAMS``; may carry ``compare_rules``)."""
    params = dict(params)
    compare = list(params.pop("compare_rules", None) or [])
    check_params(params)
    bars, index, notes = _prepare(res)
    n = len(bars["close"])
    rule = params["rule"]
    tried = list(dict.fromkeys([rule] + compare))
    for r in tried:
        rp = params if r == rule else {**params, **validate_params(PARAMS, {})}  # other rules: default rule parameters
        need_rows(n, max(30, RULE_DEFS[r].warmup(rp) + 10), f"rule {r!r}")
    labels = ind.x_labels(index)
    c = bars["close"]


    # compare table (other rules use their default rule parameters; same costs, stops and sizing)
    rule_params = {r: params if r == rule else {**validate_params(PARAMS, {}), **{k: params[k] for k in (
        "initial_cash", "fee_bps", "slippage_bps", "allow_short", "position_fraction", "stop_loss_pct", "take_profit_pct",
        "periods_per_year")}, "rule": r} for r in tried}
    # every rule and the benchmark share one evaluation window: from the last warm-up to finish
    start = max(RULE_DEFS[r].warmup(rule_params[r]) for r in tried) - 1
    bt, raw, m = _run_rule(rule, params, bars, index, start)
    bh_params = {**params, "stop_loss_pct": None, "take_profit_pct": None, "allow_short": False}
    bh, _, bm = _run_rule("buy_hold", bh_params, bars, index, start)
    rows, per_rule = [], {}
    for r in tried:
        if r == rule:
            per_rule[r] = (bt, m)
        else:
            b2, _, m2 = _run_rule(r, rule_params[r], bars, index, start)
            per_rule[r] = (b2, m2)
    pvals = [_p_two_sided(per_rule[r][1]["mean_r"], per_rule[r][1]["sd_r"], per_rule[r][1]["n"]) for r in tried]
    adj = holm(pvals)
    k = len(tried)
    records = []
    for r in tried:
        numbers = _sharpe_numbers(per_rule[r][0], start)
        records.append({"key": trial_key(r, rule_params[r], res.names[0]), "rule": r,
                        "periods_per_year": params["periods_per_year"],
                        **dict(zip(("sharpe", "n", "skew", "kurt"), numbers or (None, None, None, None)))})
    for r, pv, ah in zip(tried, pvals, adj):
        mm = per_rule[r][1]
        rows.append([r + (" (selected)" if r == rule else ""), mm["total_return"], mm["cagr"], mm["sharpe"], mm["max_drawdown"],
                     mm["trades_closed"], pv, ah, None if pv is None else min(1.0, pv * k)])

    def row(name: str, key: str) -> list[Any]:
        return [name, m[key], bm[key]]

    metrics = table_block("Strategy vs buy-and-hold", ["metric", "strategy", "buy and hold"], [
        row("final equity", "final_equity"), row("total return", "total_return"), row("CAGR", "cagr"),
        row("annualised volatility", "volatility"), row("Sharpe ratio (risk-free rate 0)", "sharpe"),
        row("maximum drawdown", "max_drawdown"), row("closed trades", "trades_closed"), row("win rate (closed trades)", "win_rate"),
        row("turnover (traded notional / average equity)", "turnover"), row("turnover per year", "turnover_per_year"),
        row("time in market", "time_in_market")],
        f"{n} bars; {labels[0]} to {labels[-1]}; costs {params['fee_bps']} bp fee + {params['slippage_bps']} bp slippage per fill. "
        "Buy-and-hold uses the same entry bar, costs and position fraction. "
        f"Metrics for all rules cover the bars from {labels[start + 1 if start > 0 else 0]}, after the longest warm-up.")

    def trade_rows(trades: list[dict[str, Any]]) -> list[list[Any]]:
        return [[i + 1, t["side"], labels[t["entry_idx"]], t["entry_price"], labels[t["exit_idx"]], t["exit_price"], t["shares"],
                 t["pnl"], t["return"], t["exit_idx"] - t["entry_idx"], t["reason"]] for i, t in enumerate(trades[:MAX_TABLE_ROWS])]

    trades_tab = table_block("Trades", ["#", "side", "entry date", "entry price", "exit date", "exit price", "shares", "net P&L",
                                 "net return on entry notional", "bars held", "exit reason"], trade_rows(bt.trades),
                      "P&L is net of fees and slippage. An open position is marked at the last close and shows no exit cost."
                      + (f" Showing the first {MAX_TABLE_ROWS} of {len(bt.trades)}." if len(bt.trades) > MAX_TABLE_ROWS else ""))
    fills_tab = table_block("Fills", ["date", "shares (+buy / -sell)", "price (after slippage)", "fee", "reason"],
                     [[labels[f["idx"]], f["shares"], f["price"], f["fee"], f["reason"]] for f in bt.fills[:MAX_TABLE_ROWS]],
                     "Every order, filled at the bar's open. Equity(t) = initial cash - sum(shares*price + fee) + shares held * close(t).")
    markers = [{"x": labels[f["idx"]], "side": "buy" if f["shares"] > 0 else "sell", "price": f["price"]} for f in bt.fills[:MAX_TABLE_ROWS]]

    peak = np.maximum.accumulate(np.concatenate([[bt.initial_cash], bt.equity]))[1:]
    peak_b = np.maximum.accumulate(np.concatenate([[bh.initial_cash], bh.equity]))[1:]
    series = [
        series_block("Equity: strategy vs buy-and-hold", {"strategy": bt.equity, "buy and hold": bh.equity}, dates=labels),
        series_block("Drawdown", {"strategy": bt.equity / peak - 1.0, "buy and hold": bh.equity / peak_b - 1.0}, dates=labels),
        series_block("Exposure (position value / equity)", {
            "exposure": np.where(bt.equity > 0, bt.shares * c / np.where(bt.equity > 0, bt.equity, 1.0), np.nan)
        }, dates=labels),
        {**series_block("Price and trades", {"close": c}, dates=labels), "markers": markers, "raw_data": True},
    ]
    tables = [metrics, trades_tab, fills_tab]
    if k > 1:
        tables.insert(1, table_block("Rules compared (same data, same costs)", [
            "rule", "total return", "CAGR", "Sharpe", "max drawdown", "closed trades", "p-value (approx.)", "Holm-adjusted p",
            "Bonferroni-adjusted p"], rows, f"{k} rules tried. p-value: two-sided normal approximation for 'mean per-bar return = 0'; "
            "it ignores autocorrelation and fat tails and is only a rough screen."))
        series.insert(1, series_block("Equity by rule", {r: per_rule[r][0].equity for r in tried}, dates=labels))

    text = ["Simulated trading on real data - no real orders.", NOT_EVIDENCE,
            "Signals use data through bar t; orders fill at bar t+1's open (close if the dataset has no open). "
            + ("High/low are used for stop and take-profit fills." if "high" in bars else
               "No high/low: stops are tested on the close and executed at the next bar's open."),
            "Not modelled: borrow or financing cost, margin calls, taxes, dividends, market impact, partial fills."]
    if k > 1:
        text.append(f"{k} rules were tried here ({', '.join(tried)}); the best of {k} looks better than a single pre-specified rule "
                    f"by chance alone. Multiple-testing note: Bonferroni threshold = {ALPHA}/{k} = {ALPHA / k:.4g}; Holm and Bonferroni "
                    "adjusted p-values are in the table. Rules and parameters you tried before this run are not in these p-values and "
                    "also inflate the selection bias (see the trials of this session, if shown).")
    else:
        text.append("1 rule tried here. Any rules or parameters you tried before this run also count toward selection bias (see the "
                    "trials of this session, if shown); use compare_rules to see the multiple-testing adjustment.")
    if m["total_return"] <= bm["total_return"]:
        text.append("In this sample the strategy did not beat buy-and-hold on total return.")
    if m["sharpe"] is not None and bm["sharpe"] is not None and m["sharpe"] <= bm["sharpe"]:
        text.append("In this sample the strategy did not beat buy-and-hold on Sharpe ratio.")
    if len(bt.trades) < 10:
        text.append(f"Only {len(bt.trades)} trade(s): win rate and other trade statistics are not reliable.")
    if params["position_fraction"] * (params["max_leverage"] if rule == "vol_target" else 1.0) > 1.0:
        text.append("Weights above 1 use leverage that is assumed free of financing cost.")
    text += notes
    return {"tables": tables, "series": series, "markers": markers, "text": text,
            "strategy": {"rule": rule, "rules_tried": tried, "n_rules_tried": k,
                         "multiple_testing": {"method": "Bonferroni / Holm on an approximate normal p-value", "alpha": ALPHA,
                                              "bonferroni_threshold": ALPHA / k},
                         "trial_records": records}}


def resolve(state: Any, body: dict[str, Any]) -> Resolved:
    return ind.load_bars(state, body)


def s_strategy_tester(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    assert res is not None
    return run(res, p)
