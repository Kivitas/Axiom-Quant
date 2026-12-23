"""Bar replay and manual paper trading on the user's own dataset (docs/APP_API.md addendum 2026-11-27).

Nothing here creates data. A replay *reveals* the bars of a dataset the user already loaded, one after another, and lets the user
place simulated orders; it is simulated trading on real data - no real orders.

Look-ahead rules (enforced and tested):
* A replay session holds the full price arrays server-side but sends the client only bars ``0..cursor``. Every response is built
  from arrays sliced at ``cursor + 1``; there is no endpoint that returns a bar beyond the cursor, and the cursor only moves forward.
* An order placed while bar ``b`` is the last revealed bar fills at the **open of bar b+1** (the close of b+1 if the dataset has no
  open column), after slippage. It never fills at a price of bar ``b`` or earlier, and an order placed at the last bar stays pending.
* The portfolio state at the cursor is a pure function of ``open[:cursor+1]``, ``close[:cursor+1]`` and the orders; the scorer
  (``manual_replay``) replays the same order list through the same function.

Costs (fee in basis points of notional, slippage in basis points against the trader) are typed by the user. Not modelled: borrow or
financing cost, margin calls, taxes, dividends, market impact, partial fills. Shorting is off unless the user turns it on; with it on
there is no margin model (cash may go negative).
"""

from __future__ import annotations

import datetime as dt
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

from axiom.app import indicators, limits, strategy
from axiom.app.kernel import CODE_VERSION, PERIODS, P, Resolved, clean, dataset_provenance, series_block, table_block
from axiom.app.state import AppState, InsufficientDataError, InvalidInputError

REAL_MARK = "SIMULATED ON REAL DATA - no real orders"
SIM_MARK = "SIMULATION - not market data"
SIDES = ("buy", "sell", "close")
MAX_ORDERS = 2000
MAX_ORDER_CHARS = 60000
MAX_SESSIONS = 20
MAX_STEP = 500
MAX_QTY = 1e12


# ------------------------------------------------------------------------------------------------ orders
@dataclass(frozen=True)
class Order:
    bar: int  # index of the last revealed bar when the order was placed (the order fills at bar + 1)
    side: str  # buy | sell | close
    qty: float | None  # shares; None for close


def parse_orders(text: str) -> list[Order]:
    """``"12:buy:10;40:sell:5;55:close"`` -> orders. Strict: any malformed item raises InvalidInputError."""
    if not isinstance(text, str):
        raise InvalidInputError("orders must be a string like '12:buy:10;40:close'")
    if len(text) > MAX_ORDER_CHARS:
        raise InvalidInputError(f"orders string is too long (max {MAX_ORDER_CHARS} characters)")
    out: list[Order] = []
    for item in (x.strip() for x in text.split(";")):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) not in (2, 3):
            raise InvalidInputError(f"bad order {item!r}: expected bar:side[:qty]")
        try:
            bar = int(parts[0])
        except ValueError:
            raise InvalidInputError(f"bad order {item!r}: bar must be an integer") from None
        side = parts[1].strip().lower()
        if bar < 0 or side not in SIDES:
            raise InvalidInputError(f"bad order {item!r}: bar >= 0 and side in {list(SIDES)}")
        qty: float | None = None
        if side == "close":
            if len(parts) == 3:
                raise InvalidInputError(f"bad order {item!r}: close takes no quantity")
        else:
            if len(parts) != 3:
                raise InvalidInputError(f"bad order {item!r}: {side} needs a quantity")
            try:
                qty = float(parts[2])
            except ValueError:
                raise InvalidInputError(f"bad order {item!r}: quantity must be a number") from None
            if not math.isfinite(qty) or not 0 < qty <= MAX_QTY:
                raise InvalidInputError(f"bad order {item!r}: quantity must be > 0 and <= {MAX_QTY:g}")
        out.append(Order(bar, side, qty))
    if len(out) > MAX_ORDERS:
        raise InvalidInputError(f"too many orders (max {MAX_ORDERS})")
    if any(b.bar < a.bar for a, b in zip(out, out[1:])):
        raise InvalidInputError("orders must be listed in the order they were placed (bar numbers never decrease)")
    return out


def format_orders(orders: list[Order]) -> str:
    return ";".join(f"{o.bar}:{o.side}" + ("" if o.qty is None else f":{o.qty!r}") for o in orders)


# ------------------------------------------------------------------------------------------------ the replay engine
def play(o: Any, c: Any, orders: list[Order], *, start: int, upto: int, initial_cash: float, fee_bps: float,
         slippage_bps: float, allow_short: bool) -> dict[str, Any]:
    """Run ``orders`` over bars ``start..upto`` using ONLY ``o[:upto+1]`` and ``c[:upto+1]`` (later bars are never read).

    Returns the order records, equity per bar (index 0 = bar ``start`` = initial cash), shares per bar, the book and last state.
    """
    if not 0 <= start < upto:
        raise InvalidInputError("need start_bar < end_bar")
    o = np.asarray(o, float)[: upto + 1]
    c = np.asarray(c, float)[: upto + 1]
    if len(o) != upto + 1 or len(c) != upto + 1:
        raise InvalidInputError("end_bar is beyond the dataset")
    for od in orders:
        if od.bar < start:
            raise InvalidInputError(f"order placed at bar {od.bar} is before the start bar {start}")
        if od.bar > upto:
            raise InvalidInputError(f"order placed at bar {od.bar} is after the end bar {upto}")
    book = strategy._Book(float(initial_cash), fee_bps / 1e4, slippage_bps / 1e4)
    rec: list[dict[str, Any]] = [
        {"id": k + 1, "bar": od.bar, "side": od.side, "qty": od.qty, "status": "pending", "fill_bar": None, "fill_price": None,
         "fee": None, "reason": "waiting for the next bar" if od.bar < upto else "no next bar yet"}
        for k, od in enumerate(orders)]
    by_bar: dict[int, list[int]] = {}
    for k, od in enumerate(orders):
        by_bar.setdefault(od.bar, []).append(k)
    n = upto - start + 1
    eq = np.full(n, np.nan)
    shs = np.zeros(n)
    eq[0] = initial_cash
    slip, fee = slippage_bps / 1e4, fee_bps / 1e4
    for t in range(start + 1, upto + 1):
        for k in by_bar.get(t - 1, []):
            od, r = orders[k], rec[k]
            ref = float(o[t])
            if not math.isfinite(ref) or ref <= 0:
                r.update(status="rejected", reason="no usable price at the fill bar")
                continue
            reason = None
            if od.side == "buy":
                delta = float(od.qty)  # type: ignore[arg-type]
                need = delta * ref * (1 + slip) * (1 + fee)
                if not allow_short and need > book.cash + 1e-9 * max(1.0, abs(book.cash)):
                    reason = f"insufficient cash: need {need:.2f}, have {book.cash:.2f}"
            elif od.side == "sell":
                delta = -float(od.qty)  # type: ignore[arg-type]
                if abs(delta + book.sh) <= 1e-9 * max(1.0, abs(book.sh)):
                    delta = -book.sh  # selling the whole position
                elif not allow_short and -delta > book.sh:
                    reason = "sell quantity exceeds the position and shorting is off"
            else:
                delta = -book.sh
                if book.sh == 0.0:
                    reason = "no open position to close"
            if reason is not None:
                r.update(status="rejected", reason=reason)
                continue
            before = len(book.fills)
            book.trade(t, delta, ref, "manual " + od.side)
            made = book.fills[before:]
            r.update(status="filled", fill_bar=t, fill_price=made[0]["price"], fee=sum(f["fee"] for f in made),
                     reason="filled at the next bar's open, after slippage")
        eq[t - start] = book.cash + book.sh * c[t]
        shs[t - start] = book.sh
    return {"orders": rec, "equity": eq, "shares": shs, "book": book, "start": start, "upto": upto}


def _state(res: dict[str, Any], c: np.ndarray, labels: list[str], total: int) -> dict[str, Any]:
    book, start, upto = res["book"], res["start"], res["upto"]
    closed = [t for t in book.trades if t["closed"]]
    cur = book.cur
    last = float(c[upto])
    avg = cur["avg"] if cur is not None and book.sh != 0.0 else None
    return {
        "cursor": upto, "date": labels[upto], "last_close": last, "cash": book.cash, "shares": book.sh, "avg_price": avg,
        "position_value": book.sh * last, "equity": book.cash + book.sh * last,
        "unrealized_pnl": (book.sh * (last - avg)) if avg is not None else 0.0,
        "realized_pnl": float(sum(t["pnl"] for t in closed)), "fees_paid": float(sum(f["fee"] for f in book.fills)),
        "closed_trades": len(closed), "bars_total": total, "start": start,
        "orders": [{**r, "placed_at": labels[r["bar"]], "fill_date": labels[r["fill_bar"]] if r["fill_bar"] is not None else None}
                   for r in res["orders"]],
        "markers": [{"x": labels[f["idx"]], "side": "buy" if f["shares"] > 0 else "sell", "price": f["price"]} for f in book.fills],
        "equity_series": [None if not math.isfinite(v) else float(v) for v in res["equity"]],
    }


# ------------------------------------------------------------------------------------------------ sessions (cursor-gated)
def _bars_payload(frame: Any, labels: list[str], lo: int, hi: int) -> dict[str, Any]:
    """Series for bars ``lo..hi`` inclusive. The only function that turns stored prices into a client payload."""
    sub = frame.iloc[lo: hi + 1]
    return {"dates": labels[lo: hi + 1], "columns": {k: [None if not math.isfinite(v) else float(v) for v in sub[k].to_numpy(float)]
                                                      for k in sub.columns}}


class ReplaySession:
    def __init__(self, rid: str, res: Resolved, start: int, costs: dict[str, Any]):
        self.id = rid
        self.res = res
        self.frame = res.frame
        self.labels = indicators.x_labels(res.frame.index)
        self.o = res.frame["open"].to_numpy(float) if "open" in res.frame.columns else res.frame["close"].to_numpy(float)
        self.c = res.frame["close"].to_numpy(float)
        self.total = len(self.c)
        self.start = start
        self.cursor = start
        self.costs = costs
        self.orders: list[Order] = []
        self.created = dt.datetime.now(dt.timezone.utc).isoformat()
        self.lock = threading.Lock()

    def state(self) -> dict[str, Any]:
        cur = self.cursor
        if cur <= self.start:  # nothing has been played yet: initial cash, orders (if any) pending
            res = {"orders": [{"id": k + 1, "bar": od.bar, "side": od.side, "qty": od.qty, "status": "pending", "fill_bar": None,
                               "fill_price": None, "fee": None, "reason": "no next bar yet"} for k, od in enumerate(self.orders)],
                   "equity": np.array([self.costs["initial_cash"]]), "shares": np.zeros(1), "start": self.start, "upto": cur,
                   "book": strategy._Book(self.costs["initial_cash"], 0.0, 0.0)}
        else:
            res = play(self.o, self.c, self.orders, start=self.start, upto=cur, **self.costs)
        st = _state(res, self.c, self.labels, self.total)
        st["orders_string"] = format_orders(self.orders)
        st["finished"] = cur >= self.total - 1
        return st

    def bars(self, lo: int, hi: int) -> dict[str, Any]:
        hi = min(hi, self.cursor)  # structural guard: never beyond the cursor
        return _bars_payload(self.frame, self.labels, lo, hi)


class ReplayManager:
    def __init__(self) -> None:
        self._s: OrderedDict[str, ReplaySession] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, rid: str) -> ReplaySession:
        with self._lock:
            s = self._s.get(rid) if isinstance(rid, str) else None
        if s is None:
            raise InvalidInputError(f"no replay session {rid!r} (sessions live in server memory only; start a new replay)")
        return s

    def start(self, state: AppState, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise InvalidInputError("request body must be a JSON object")
        unknown = sorted(set(body) - {"dataset_id", "column", "start", "initial_cash", "fee_bps", "slippage_bps", "allow_short"})
        if unknown:
            raise InvalidInputError(f"unknown field(s): {', '.join(map(str, unknown))}")
        res = indicators.load_bars(state, body)
        n = len(res.frame)
        limits.check_size("replay", n, 1, {}, False)
        if n < 3:
            raise InsufficientDataError("replay needs at least 3 bars")
        for k in ("open", "close"):
            if k in res.frame.columns:
                v = res.frame[k].to_numpy(float)
                if not np.isfinite(v).all():
                    raise InvalidInputError(f"the {k} column has missing values; replay needs complete price bars "
                                            "(nothing is filled for you)")
                if (v <= 0).any():
                    raise InvalidInputError(f"the {k} column has values at or below zero; replay needs strictly positive prices")
        start = body.get("start", min(n - 2, 30))
        if isinstance(start, bool) or not isinstance(start, int) or not 1 <= start <= n - 2:
            raise InvalidInputError(f"start must be an integer bar number between 1 and {n - 2}")
        costs = _costs(body)
        sess = ReplaySession("rs_" + uuid.uuid4().hex[:12], res, start, costs)
        with self._lock:
            self._s[sess.id] = sess
            while len(self._s) > MAX_SESSIONS:
                self._s.popitem(last=False)
        return self._reply(sess, with_bars=True)

    def step(self, rid: str, body: Any) -> dict[str, Any]:
        s = self.get(rid)
        k = (body or {}).get("n", 1) if isinstance(body, dict) else 1
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_STEP:
            raise InvalidInputError(f"n must be an integer from 1 to {MAX_STEP}")
        with s.lock:
            prev = s.cursor
            s.cursor = min(s.cursor + k, s.total - 1)
            out = self._reply(s, with_bars=False)
            out["new_bars"] = s.bars(prev + 1, s.cursor)
            out["new_from"] = prev + 1
        return out

    def order(self, rid: str, body: Any) -> dict[str, Any]:
        s = self.get(rid)
        if not isinstance(body, dict):
            raise InvalidInputError("request body must be a JSON object")
        side = body.get("side")
        if side not in SIDES:
            raise InvalidInputError(f"side must be one of {list(SIDES)}")
        qty = body.get("qty")
        if side == "close":
            if isinstance(qty, bool) or qty not in (None, 0):
                raise InvalidInputError("close takes no quantity")
            qty = None
        else:
            if isinstance(qty, bool) or not isinstance(qty, (int, float)) or not math.isfinite(float(qty)) or not 0 < float(qty) <= MAX_QTY:
                raise InvalidInputError(f"qty must be a number > 0 and <= {MAX_QTY:g}")
            qty = float(qty)
        with s.lock:
            if s.cursor >= s.total - 1:
                raise InvalidInputError("the replay is at its last bar: an order would have no next bar to fill on")
            if len(s.orders) >= MAX_ORDERS:
                raise InvalidInputError(f"too many orders (max {MAX_ORDERS})")
            s.orders.append(Order(s.cursor, side, qty))
            return self._reply(s, with_bars=False)

    def delete(self, rid: str) -> None:
        with self._lock:
            self._s.pop(rid, None)

    def _reply(self, s: ReplaySession, with_bars: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "replay_id": s.id, "dataset_id": s.res.datasets[0].id, "cursor": s.cursor, "total_bars": s.total, "start": s.start,
            "costs": s.costs, "state": s.state(), "watermark": SIM_MARK, "watermark_secondary": REAL_MARK, "banner": REAL_MARK,
            "provenance": [dataset_provenance(s.res.datasets[0]), {
                "kind": "simulation", "simulator": "manual_replay", "params": s.costs, "seed": 0, "watermark": SIM_MARK,
                "on_real_data": {"dataset_ids": [s.res.datasets[0].id]}, "code_version": CODE_VERSION}],
            "notes": s.res.notes}
        if with_bars:
            out["series"] = s.bars(0, s.cursor)
        return clean(out)


def _costs(body: dict[str, Any]) -> dict[str, Any]:
    def num(k: str, default: float, lo: float, hi: float) -> float:
        v = body.get(k, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not lo <= float(v) <= hi:
            raise InvalidInputError(f"{k} must be a number between {lo:g} and {hi:g}")
        return float(v)

    allow = body.get("allow_short", False)
    if not isinstance(allow, bool):
        raise InvalidInputError("allow_short must be true or false")
    return {"initial_cash": num("initial_cash", 10000.0, 1.0, 1e12), "fee_bps": num("fee_bps", 1.0, 0.0, 1000.0),
            "slippage_bps": num("slippage_bps", 1.0, 0.0, 1000.0), "allow_short": allow}


# ------------------------------------------------------------------------------------------------ the 'manual_replay' simulator
PARAMS = [
    P("orders", "str", "", description="your orders, in the order placed: bar:side[:qty] separated by ';' (side buy|sell|close)"),
    P("start_bar", "int", 30, 1, 10**7, description="the bar the replay started at (first bar an order could be placed on)"),
    P("end_bar", "int", -1, -1, 10**7, description="last bar replayed; -1 = the last bar of the dataset"),
    P("initial_cash", "float", 10000.0, 1.0, 1e12), P("fee_bps", "float", 1.0, 0.0, 1000.0), P("slippage_bps", "float", 1.0, 0.0, 1000.0),
    P("allow_short", "bool", False), PERIODS,
]


def s_manual_replay(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    assert res is not None
    f = res.frame
    n_all = len(f)
    start = p["start_bar"]
    end = n_all - 1 if p["end_bar"] == -1 else p["end_bar"]
    if not 1 <= start < end <= n_all - 1:
        raise InvalidInputError(f"need 1 <= start_bar < end_bar <= {n_all - 1} (dataset has {n_all} bars)")
    orders = parse_orders(p["orders"])
    # Only bars 0..end are ever read: slice first, so later bars cannot influence anything.
    f = f.iloc[: end + 1]
    labels = indicators.x_labels(f.index)
    c = f["close"].to_numpy(float)
    o = f["open"].to_numpy(float) if "open" in f.columns else c
    for k, v in (("close", c), ("open", o)):
        w = v[start: end + 1]
        if not np.isfinite(w).all() or (w <= 0).any():
            raise InvalidInputError(f"the {k} prices in bars {start}..{end} must all be present and positive")
    costs = {"initial_cash": p["initial_cash"], "fee_bps": p["fee_bps"], "slippage_bps": p["slippage_bps"], "allow_short": p["allow_short"]}
    r = play(o, c, orders, start=start, upto=end, **costs)
    book = r["book"]
    if book.cur is not None:
        book._finish(end, False, "", mark=float(c[end]))
    win = slice(start + 1, end + 1)
    eq = r["equity"][1:]
    shs = r["shares"][1:]
    ppy = p["periods_per_year"]
    index = f.index[start: end + 1]
    years = strategy._years(index, end - start + 1, ppy)
    bt = strategy.Backtest(eq, shs, np.zeros(len(eq)), book.fills, book.trades, p["initial_cash"])
    m = strategy._summ(bt, c[win], years, ppy)
    # buy-and-hold over the same window: all cash into the open of the first fillable bar, same costs
    bh = strategy._Book(p["initial_cash"], costs["fee_bps"] / 1e4, costs["slippage_bps"] / 1e4)
    slip, fee = costs["slippage_bps"] / 1e4, costs["fee_bps"] / 1e4
    bh.trade(start + 1, p["initial_cash"] / (o[start + 1] * (1 + slip) * (1 + fee)), float(o[start + 1]), "buy and hold")
    bh_eq = np.array([bh.cash + bh.sh * c[t] for t in range(start + 1, end + 1)])
    if bh.cur is not None:
        bh._finish(end, False, "", mark=float(c[end]))
    bbt = strategy.Backtest(bh_eq, np.full(len(bh_eq), bh.sh), np.zeros(len(bh_eq)), bh.fills, bh.trades, p["initial_cash"])
    bm = strategy._summ(bbt, c[win], years, ppy)

    def row(name: str, key: str) -> list[Any]:
        return [name, m[key], bm[key]]

    n_bars = end - start
    metrics = table_block("Metrics: session vs buy-and-hold", ["metric", "your session", "buy and hold"], [
        row("final equity", "final_equity"), row("total return", "total_return"), row("CAGR", "cagr"),
        row("annualised volatility", "volatility"), row("Sharpe ratio (risk-free rate 0)", "sharpe"),
        row("maximum drawdown", "max_drawdown"), row("closed trades", "trades_closed"), row("win rate (closed trades)", "win_rate"),
        row("turnover (traded notional / average equity)", "turnover"), row("time in market", "time_in_market")],
        f"{n_bars} bars replayed ({labels[start]} to {labels[end]}); costs {costs['fee_bps']} bp fee + {costs['slippage_bps']} bp slippage "
        "per fill. Buy-and-hold enters at the open of the first replayed bar with the same costs.")
    tl = [labels[i] for i in range(len(labels))]
    trade_rows = [[i + 1, t["side"], tl[t["entry_idx"]], t["entry_price"], tl[t["exit_idx"]], t["exit_price"], t["shares"], t["pnl"],
                   t["return"], t["exit_idx"] - t["entry_idx"], t["reason"]] for i, t in enumerate(book.trades[:2000])]
    trades_tab = table_block("Trades", ["#", "side", "entry date", "entry price", "exit date", "exit price", "shares", "net P&L",
                                 "net return on entry notional", "bars held", "exit reason"], trade_rows,
                      "P&L is net of fees and slippage. An open position is marked at the last replayed close and shows no exit cost.")
    log_rows = [[x["id"], tl[x["bar"]], x["side"], x["qty"], x["status"], tl[x["fill_bar"]] if x["fill_bar"] is not None else None,
                 x["fill_price"], x["fee"], x["reason"]] for x in r["orders"]]
    log_tab = table_block("Order log", ["#", "placed at bar", "side", "shares", "status", "filled at bar", "fill price", "fee", "note"], log_rows,
                   "Orders fill at the open of the bar after they were placed (close if the dataset has no open), after slippage.")
    markers = [{"x": tl[fl["idx"]], "side": "buy" if fl["shares"] > 0 else "sell", "price": fl["price"]} for fl in book.fills]
    dates = tl[start: end + 1]
    full_eq = r["equity"]
    peak = np.maximum.accumulate(full_eq)
    full_bh = np.concatenate([[p["initial_cash"]], bh_eq])
    peak_b = np.maximum.accumulate(full_bh)
    price_cols = {k: f[k].to_numpy(float)[start: end + 1] for k in ("open", "high", "low", "close", "volume") if k in f.columns}
    series = [
        series_block("Equity: your session vs buy-and-hold", {"your session": full_eq, "buy and hold": full_bh}, dates=dates),
        series_block("Drawdown", {"your session": full_eq / peak - 1.0, "buy and hold": full_bh / peak_b - 1.0}, dates=dates),
        {**series_block("Price and trades", price_cols, dates=dates), "markers": markers, "raw_data": True},
    ]
    n_rej = sum(x["status"] == "rejected" for x in r["orders"])
    n_pend = sum(x["status"] == "pending" for x in r["orders"])
    text = [
        "Simulated trading on real data - no real orders.", strategy.NOT_EVIDENCE,
        "Orders fill at the open of the bar after they were placed (no same-bar fills); the scorer reads bars 0.." + str(end) + " only.",
        "Not modelled: borrow or financing cost, margin calls, taxes, dividends, market impact, partial fills."
        + (" Shorting is on without any margin model: cash can go negative." if costs["allow_short"] else ""),
        f"{len(orders)} order(s) placed: {sum(x['status'] == 'filled' for x in r['orders'])} filled, {n_rej} rejected, {n_pend} pending "
        "(placed on the last bar or waiting for a bar that was not replayed).",
        "Manual decisions made while watching a replay are not evidence of skill: a handful of trades says little, and a replay of "
        "data you have seen before is not a fair test.",
    ]
    if len(book.trades) < 10:
        text.append(f"Only {len(book.trades)} trade(s): win rate and other trade statistics are not reliable.")
    if m["total_return"] <= bm["total_return"]:
        text.append("In this session you did not beat buy-and-hold on total return.")
    text += res.notes
    return {"tables": [metrics, trades_tab, log_tab], "series": series, "markers": markers, "text": text,
            "session": {"start_bar": start, "end_bar": end, "orders": format_orders(orders), "orders_total": len(orders)}}


__all__ = ["Order", "parse_orders", "format_orders", "play", "ReplayManager", "s_manual_replay", "PARAMS", "REAL_MARK"]
