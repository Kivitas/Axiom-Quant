"""Slow, obviously-correct reference limit-order-book engine (the oracle for the Rust engine).

Same semantics as ``engine/src/book.rs`` (documented there): price-time priority, fills at the
resting order's price, GTC/IOC/FOK/market/post-only, cancel, replace (in-place size reduction at an
unchanged price keeps priority; otherwise cancel/replace goes to the back of the queue), no self-trade
prevention, ids unique among live orders, rejects with codes, a global output sequence number.

Deliberately naive: the book is a plain list of resting orders and every match is a linear scan for the
best (price, arrival) order; nothing is cached. Complexity is O(book) per fill; this is a test oracle,
not an engine. All quantities here come from simulated/generated streams.
"""

from __future__ import annotations

from typing import Any

I64_MIN, I64_MAX = -(2**63), 2**63 - 1
U64_MAX = 2**64 - 1
MAX_QTY = 1 << 30


def _is_int(v: Any, lo: int, hi: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


class ReferenceEngine:
    def __init__(self, capacity: int = 1 << 18, ticks: int = 1 << 16) -> None:
        self.capacity = capacity
        self.ticks = ticks
        self.resting: list[dict] = []  # each: id, side, price, qty, arrival
        self.seq = 0
        self.arrival = 0
        self.out: list[dict] = []

    # ------------------------------------------------------------------ output
    def _emit(self, ev: str, **kw: Any) -> None:
        self.seq += 1
        self.out.append({"seq": self.seq, "ev": ev, **kw})

    def _reject(self, id_: int, code: str) -> None:
        self._emit("reject", id=id_, code=code)

    # ------------------------------------------------------------------ helpers
    def _find(self, id_: int) -> dict | None:
        for o in self.resting:
            if o["id"] == id_:
                return o
        return None

    def _price_ok(self, p: int) -> bool:
        return 1 <= p < self.ticks

    def _crossing(self, side: str, limit: int | None) -> list[dict]:
        """Resting orders an incoming `side` order with `limit` (None = market) may trade with, best first."""
        if side == "B":
            c = [o for o in self.resting if o["side"] == "S" and (limit is None or o["price"] <= limit)]
            return sorted(c, key=lambda o: (o["price"], o["arrival"]))
        c = [o for o in self.resting if o["side"] == "B" and (limit is None or o["price"] >= limit)]
        return sorted(c, key=lambda o: (-o["price"], o["arrival"]))

    def _match(self, taker: int, side: str, limit: int | None, qty: int) -> int:
        rem = qty
        while rem > 0:
            cands = self._crossing(side, limit)
            if not cands:
                break
            m = cands[0]
            fill = min(rem, m["qty"])
            m["qty"] -= fill
            rem -= fill
            self._emit(
                "fill", taker=taker, maker=m["id"], side=side, price=m["price"], qty=fill, maker_left=m["qty"]
            )
            if m["qty"] == 0:
                self.resting.remove(m)
        return rem

    def _rest(self, id_: int, side: str, price: int, qty: int) -> None:
        self.arrival += 1
        self.resting.append({"id": id_, "side": side, "price": price, "qty": qty, "arrival": self.arrival})

    def _limit_core(self, id_: int, side: str, price: int, qty: int, tif: str) -> None:
        if tif == "FOK" and sum(o["qty"] for o in self._crossing(side, price)) < qty:
            self._emit("cancel", id=id_, qty=qty, reason="fok")
            return
        rem = self._match(id_, side, price, qty)
        if rem == 0:
            return
        if tif == "GTC":
            self._rest(id_, side, price, rem)
        else:  # IOC (FOK cannot reach here with rem > 0)
            self._emit("cancel", id=id_, qty=rem, reason="ioc" if tif == "IOC" else "fok")

    # ------------------------------------------------------------------ commands
    def _limit(self, id_: int, side: str, price: int, qty: int, tif: str, post_only: bool) -> None:
        if not 1 <= qty <= MAX_QTY:
            return self._reject(id_, "BAD_QTY")
        if not self._price_ok(price):
            return self._reject(id_, "BAD_PRICE")
        if self._find(id_) is not None:
            return self._reject(id_, "DUP_ID")
        if post_only and self._crossing(side, price):
            return self._reject(id_, "POST_ONLY_CROSS")
        if len(self.resting) >= self.capacity:
            return self._reject(id_, "POOL_FULL")
        self._emit("ack", id=id_, side=side, price=price, qty=qty)
        self._limit_core(id_, side, price, qty, tif)

    def _market(self, id_: int, side: str, qty: int) -> None:
        if not 1 <= qty <= MAX_QTY:
            return self._reject(id_, "BAD_QTY")
        if self._find(id_) is not None:
            return self._reject(id_, "DUP_ID")
        self._emit("ack", id=id_, side=side, price=0, qty=qty)
        rem = self._match(id_, side, None, qty)
        if rem > 0:
            self._emit("cancel", id=id_, qty=rem, reason="mkt")

    def _cancel(self, id_: int) -> None:
        o = self._find(id_)
        if o is None:
            return self._reject(id_, "UNKNOWN_ID")
        self.resting.remove(o)
        self._emit("cancel", id=id_, qty=o["qty"], reason="user")

    def _replace(self, id_: int, price: int, qty: int) -> None:
        o = self._find(id_)
        if o is None:
            return self._reject(id_, "UNKNOWN_ID")
        if not 1 <= qty <= MAX_QTY:
            return self._reject(id_, "BAD_QTY")
        if not self._price_ok(price):
            return self._reject(id_, "BAD_PRICE")
        if price == o["price"] and qty <= o["qty"]:
            delta = o["qty"] - qty
            o["qty"] = qty
            self._emit("reduce", id=id_, delta=delta, leaves=qty)
            return
        self.resting.remove(o)
        self._emit("cancel", id=id_, qty=o["qty"], reason="replace")
        self._emit("ack", id=id_, side=o["side"], price=price, qty=qty)
        self._limit_core(id_, o["side"], price, qty, "GTC")

    def snapshot(self) -> dict:
        def side(s: str) -> list:
            orders = [o for o in self.resting if o["side"] == s]
            prices = sorted({o["price"] for o in orders}, reverse=(s == "B"))
            return [
                [p, [[o["id"], o["qty"]] for o in sorted(orders, key=lambda o: o["arrival"]) if o["price"] == p]]
                for p in prices
            ]

        return {"bids": side("B"), "asks": side("S")}

    # ------------------------------------------------------------------ dispatch
    def process(self, ev: dict) -> None:
        """Process one input event dict (same schema as the JSONL input of the Rust CLI)."""
        raw_id = ev.get("id")
        id_ok = _is_int(raw_id, 0, U64_MAX)
        bad_id = raw_id if id_ok else 0
        op = ev.get("op")
        if not isinstance(op, str):
            return self._reject(bad_id, "BAD_INPUT")
        if op == "snapshot":
            self._emit("snap", **self.snapshot())
            return
        if not id_ok:
            return self._reject(0, "BAD_INPUT")
        side = ev.get("side")
        if op == "limit":
            tif = ev.get("tif", "GTC")
            po = ev.get("post_only", False)
            if (
                side not in ("B", "S")
                or not _is_int(ev.get("price"), I64_MIN, I64_MAX)
                or not _is_int(ev.get("qty"), I64_MIN, I64_MAX)
                or tif not in ("GTC", "IOC", "FOK")
                or not isinstance(po, bool)
            ):
                return self._reject(bad_id, "BAD_INPUT")
            return self._limit(raw_id, side, ev["price"], ev["qty"], tif, po)
        if op == "market":
            if side not in ("B", "S") or not _is_int(ev.get("qty"), I64_MIN, I64_MAX):
                return self._reject(bad_id, "BAD_INPUT")
            return self._market(raw_id, side, ev["qty"])
        if op == "cancel":
            return self._cancel(raw_id)
        if op == "replace":
            if not _is_int(ev.get("price"), I64_MIN, I64_MAX) or not _is_int(ev.get("qty"), I64_MIN, I64_MAX):
                return self._reject(bad_id, "BAD_INPUT")
            return self._replace(raw_id, ev["price"], ev["qty"])
        return self._reject(bad_id, "BAD_INPUT")


def run(events: list[dict], capacity: int = 1 << 18, ticks: int = 1 << 16) -> list[dict]:
    """Run the reference engine over input event dicts; returns the output event dicts."""
    eng = ReferenceEngine(capacity, ticks)
    for ev in events:
        eng.process(ev)
    return eng.out
