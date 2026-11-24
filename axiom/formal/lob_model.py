"""Executable specification of a one-instrument price-time-priority limit order book (the object that ``lob_smt`` verifies).

Rules (this docstring IS the specification):
  * Orders have integer price >= 1 and integer quantity >= 1.  Every event consumes the next sequence number (``nxt``) whether
    or not anything rests; a resting order keeps the sequence number of the event that created it (its time stamp).
  * Events:  ("limit", side, price, qty, tif)  tif = "GTC" (rest the leftover) or "IOC" (cancel the leftover);
             ("market", side, qty)  = IOC with no price limit;   ("cancel", target_seq)  removes the resting order with that seq.
  * An incoming order matches against the best opposite price while it CROSSES (buy: ask <= limit; sell: bid >= limit; a market
    order always crosses).  Best = best price first (price priority), then oldest first within a price (FIFO time priority).
  * A fill executes at the RESTING order's price, for min(taker remaining, maker remaining) (partial fills).  The maker keeps
    its place with the reduced quantity.
  * Leftover of a GTC limit order rests (if the side has a free slot; ``capacity`` models the bounded book of the SMT model and a
    full side REJECTS the leftover, which is reported as cancelled).  Leftover of IOC / market orders is cancelled.
  * Self-trade prevention is IGNORED (no owner ids): an order may trade with an earlier order of the same participant.
  * One instrument, no fees, no tick/lot rounding beyond integrality, no order modification, no hidden/iceberg orders.

``Book(mutation=...)`` implements deliberately broken variants (MUTATIONS) for mutation testing; ``violations`` is an independent
checker of the safety invariants I0..I7 on (pre-state, event, post-state, result) and is also what the SMT model is proved against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MUTATIONS = ("fill_at_incoming_price", "lifo_in_level", "locked_book_allowed", "ioc_remainder_rests", "double_count_fill",
             "skip_price_priority", "partial_off_by_one", "ignore_limit")
INVARIANTS = ("I0", "I1", "I2", "I3", "I4", "I5", "I6", "I7")
DESCRIPTIONS = {
    "I0": "well-formed: distinct sequence numbers, seq < nxt, prices/quantities in bounds",
    "I1": "book not crossed (best bid < best ask)",
    "I2": "quantity conservation (incoming = fills + rested + cancelled; book total moves by exactly fills/rested/cancelled)",
    "I3": "every fill is at the resting order's price and within the incoming limit",
    "I4": "price priority (no fill at a worse price while a better resting price had quantity left)",
    "I5": "time priority (no fill while an older order at the same price had quantity left)",
    "I6": "no negative quantities; fills > 0 and <= both orders' remaining quantity",
    "I7": "IOC / market orders never rest",
}


@dataclass
class Order:
    side: str
    price: int
    qty: int
    seq: int


@dataclass
class Fill:
    taker: int
    maker: int
    price: int
    qty: int


@dataclass
class Result:
    fills: list[Fill] = field(default_factory=list)
    rested: int = 0
    cancelled: int = 0


class Book:
    def __init__(self, capacity: int | None = None, mutation: str | None = None):
        if mutation is not None and mutation not in MUTATIONS:
            raise ValueError(mutation)
        self.capacity, self.mut, self.nxt = capacity, mutation, 0
        self.bids: list[Order] = []
        self.asks: list[Order] = []

    # ------------------------------------------------------------------------------------------------ snapshots
    def snapshot(self) -> dict:
        key = lambda o: (o.price, o.seq, o.qty)  # noqa: E731
        return {"bids": sorted(map(key, self.bids)), "asks": sorted(map(key, self.asks)), "nxt": self.nxt}

    @classmethod
    def from_snapshot(cls, snap: dict, capacity=None, mutation=None) -> Book:
        b = cls(capacity, mutation)
        b.nxt = snap["nxt"]
        b.bids = [Order("B", p, q, s) for p, s, q in snap["bids"]]
        b.asks = [Order("S", p, q, s) for p, s, q in snap["asks"]]
        return b

    # ------------------------------------------------------------------------------------------------ matching
    def apply(self, ev: tuple) -> Result:
        seq, self.nxt, res = self.nxt, self.nxt + 1, Result()
        if ev[0] == "cancel":
            for side in (self.bids, self.asks):
                for o in side:
                    if o.seq == ev[1] and o.qty != 0:
                        res.cancelled = o.qty
                        side.remove(o)
                        return res
            return res
        buy = ev[1] == "B"
        if ev[0] == "market":
            limit, qty, tif = None, ev[2], "MKT"
        else:
            limit, qty, tif = ev[2], ev[3], ev[4]
        m = self.mut
        opp, own = (self.asks, self.bids) if buy else (self.bids, self.asks)

        def crosses(p: int) -> bool:
            if limit is None or m == "ignore_limit":
                return True
            if m == "locked_book_allowed":  # strict comparison: an equal price does NOT match and rests -> locked book
                return p < limit if buy else p > limit
            return p <= limit if buy else p >= limit

        def rank(o: Order):
            price_key = o.price if buy else -o.price
            if m == "skip_price_priority":
                return (o.seq,)
            return (price_key, -o.seq if m == "lifo_in_level" else o.seq)

        rem = qty
        while rem > 0:
            cand = [o for o in opp if o.qty > 0 and crosses(o.price)]
            if not cand:
                break
            mk = min(cand, key=rank)
            f = min(rem, mk.qty)
            price = limit if (m == "fill_at_incoming_price" and limit is not None) else mk.price
            res.fills.append(Fill(seq, mk.seq, price, f))
            mk.qty -= f + (1 if m == "partial_off_by_one" else 0)
            rem -= 2 * f if m == "double_count_fill" else f
            if mk.qty == 0:
                opp.remove(mk)
        rests_ok = tif == "GTC" or (m == "ioc_remainder_rests" and tif == "IOC")
        if rem > 0 and rests_ok and (self.capacity is None or len([o for o in own if o.qty != 0]) < self.capacity):
            own.append(Order("B" if buy else "S", limit, rem, seq))
            res.rested = rem
        elif rem > 0:
            res.cancelled = rem
        return res


# ====================================================================================================== invariant checker
def _total(s: dict) -> int:
    return sum(q for _, _, q in s["bids"]) + sum(q for _, _, q in s["asks"])


def violations(pre: dict, ev: tuple, post: dict, res: Result, bounds: tuple[int, int] | None = None) -> set[str]:
    """Return the set of violated invariants (empty = all hold) for one step.  ``bounds`` = (max price, max qty) for I0."""
    v: set[str] = set()
    live = [(p, s, q, "B") for p, s, q in post["bids"] if q > 0] + [(p, s, q, "S") for p, s, q in post["asks"] if q > 0]
    seqs = [s for _, s, _, _ in live]
    if len(set(seqs)) != len(seqs) or any(s >= post["nxt"] for s in seqs) or (
            bounds and any(not (1 <= p <= bounds[0]) or q > bounds[1] for p, _, q, _ in live)):
        v.add("I0")
    bids = [p for p, _, q, sd in live if sd == "B"]
    asks = [p for p, _, q, sd in live if sd == "S"]
    if bids and asks and max(bids) >= min(asks):
        v.add("I1")
    if any(q < 0 for _, _, q in post["bids"] + post["asks"]):
        v.add("I6")
    fsum = sum(f.qty for f in res.fills)
    if ev[0] == "cancel":
        if _total(post) != _total(pre) - res.cancelled or res.fills or res.rested:
            v.add("I2")
        return v
    qty = ev[2] if ev[0] == "market" else ev[3]
    buy = ev[1] == "B"
    limit = None if ev[0] == "market" else ev[2]
    if qty != fsum + res.rested + res.cancelled or _total(post) != _total(pre) - fsum + res.rested:
        v.add("I2")
    opp_pre = {s: (p, q) for p, s, q in (pre["asks"] if buy else pre["bids"])}
    left = {s: q for s, (_, q) in opp_pre.items()}  # remaining quantity per resting order at the time of each fill
    taker_left = qty
    better = (lambda a, b: a < b) if buy else (lambda a, b: a > b)  # noqa: E731
    for f in res.fills:
        mp = opp_pre.get(f.maker)
        if mp is None or f.price != mp[0] or (limit is not None and (f.price > limit if buy else f.price < limit)):
            v.add("I3")
        for s, (p, _) in opp_pre.items():
            if left[s] > 0 and better(p, f.price):
                v.add("I4")
            if left[s] > 0 and p == f.price and s < f.maker:
                v.add("I5")
        if f.qty <= 0 or f.qty > left.get(f.maker, 0) or f.qty > taker_left:
            v.add("I6")
        left[f.maker] = left.get(f.maker, 0) - f.qty
        taker_left -= f.qty
    if ev[0] in ("market",) or (ev[0] == "limit" and ev[4] == "IOC"):
        if res.rested or any(s == pre["nxt"] for s in seqs):
            v.add("I7")
    return v
