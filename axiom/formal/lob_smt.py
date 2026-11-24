"""Z3 verification of the SPECIFICATION of a price-time-priority limit order book (``axiom.formal.lob_model``), bounded in size.

Model: a book with k resting-order slots per side (a slot with qty 0 is empty), integer prices in [1, P], quantities in [0, QMAX],
sequence numbers as time stamps, and ONE event per step: GTC limit, IOC limit, market, or cancel-by-seq.  The matching loop is
unrolled k times (each iteration either exhausts the chosen maker or the taker, so k iterations suffice).  A leftover that finds
no free slot is rejected (reported as cancelled).  Both sides are handled by one encoding (buy = Bool).

PROVED (each as "negation is UNSAT", Z3 int/LIA encoding; sizes in the benchmark record):
  ONE-STEP INDUCTIVENESS (``prove_step``):  Inv(S) /\\ S --e--> S'  =>  I0(S') /\\ I1(S') /\\ I2..I7(step), where
    Inv(S) = well-formed (bounds, distinct seqs < nxt, qty >= 0) /\\ I1 (not crossed).  I0 (well-formedness) and I1 (not crossed)
    are STATE invariants and are therefore inductive for the bounded model; I2..I7 are STEP properties: they are proved for every
    step from every state satisfying Inv (unreachable ones included, which makes the claim stronger than needed).
    I2 conservation, I3 fills at the resting price and inside the limit, I4 price priority, I5 time priority, I6 non-negative
    quantities and fills <= both remaining quantities, I7 IOC/market never rest.  The definitions are written against the REPORTED
    fills, independently of how the transition computes them (see ``props``).
  BOUNDED MODEL CHECKING (``bmc``):  from the EMPTY book, for every sequence of up to N events (all kinds, all prices/quantities
    in range, all cancel targets), I0..I7 hold after every event.
  BIT-VECTORS (``prove_bv``):  the same step with 32-bit unsigned quantities and unconstrained values: per-order conservation
    (BV_CONS) and the running depth counter (BV_DEPTH); see their docstrings for the exact finding.

NOT COVERED (nothing here proves them): unbounded depth/size (k, P, QMAX, N are small constants; a proof for k=3 says nothing
about k=4 other than by the scaling table's own entries); sequences longer than N beyond the inductive argument (which covers any
length but only for states satisfying Inv within the bounded model); concurrency; fees, tick sizes, modification, hidden orders,
self-trade rules; sell-side mirror proofs are done by the same encoding (side is a variable), not by a symmetry argument; and above
all the Rust engine and any other implementation: ONLY THE SPECIFICATION is proven, and the link between the spec and Python
``lob_model`` is by construction + a differential test (``tests/test_lob_formal.py``), not a verified compiler.  Timeouts are
reported as ``unknown``, never as proved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import z3

from axiom.formal.lob_model import INVARIANTS, MUTATIONS, Book, violations

KINDS = {"GTC": 0, "IOC": 1, "MKT": 2, "CANCEL": 3}


# ------------------------------------------------------------------------------------------------ sort-generic helpers
def _bv(x) -> bool:
    return z3.is_bv(x)


def cst(sort, n: int):
    return z3.BitVecVal(n, sort.size()) if z3.is_bv_sort(sort) else z3.IntVal(n)


def lt(a, b):
    return z3.ULT(a, b) if _bv(a) else a < b


def le(a, b):
    return z3.ULE(a, b) if _bv(a) else a <= b


def pick(conds, vals, default):
    """First-match select (the conds are mutually exclusive where used)."""
    out = default
    for c, v in reversed(list(zip(conds, vals, strict=True))):
        out = z3.If(c, v, out)
    return out


@dataclass(frozen=True)
class Cfg:
    k: int = 3
    P: int = 4
    QMAX: int = 3
    bv: bool = False
    qbits: int = 32
    pbits: int = 6  # bit-vector price / sequence width (only quantities are overflow-relevant in the BV proofs)
    kinds: tuple = (0, 1, 2, 3)
    wrap: int = 0  # integer model of unsigned machine arithmetic: every quantity update is taken mod ``wrap`` (0 = exact)

    @property
    def qs(self):
        return z3.BitVecSort(self.qbits) if self.bv else z3.IntSort()

    @property
    def ps(self):
        return z3.BitVecSort(self.pbits) if self.bv else z3.IntSort()

    @property
    def ss(self):
        return z3.BitVecSort(self.pbits) if self.bv else z3.IntSort()


@dataclass
class State:
    bp: list
    bq: list
    bt: list
    ap: list
    aq: list
    at: list
    nxt: object

    def flat(self):
        return self.bp + self.bq + self.bt + self.ap + self.aq + self.at + [self.nxt]


@dataclass
class Event:
    kind: object
    buy: object
    price: object
    qty: object
    target: object


def fresh_state(tag: str, c: Cfg) -> State:
    v = lambda sort, n: [z3.Const(f"{tag}_{n}{i}", sort) for i in range(c.k)]  # noqa: E731
    return State(v(c.ps, "bp"), v(c.qs, "bq"), v(c.ss, "bt"), v(c.ps, "ap"), v(c.qs, "aq"), v(c.ss, "at"), z3.Const(f"{tag}_nxt", c.ss))


def empty_state(c: Cfg) -> State:
    z = lambda s: [cst(s, 0)] * c.k  # noqa: E731
    return State(z(c.ps), z(c.qs), z(c.ss), z(c.ps), z(c.qs), z(c.ss), cst(c.ss, 0))


def fresh_event(tag: str, c: Cfg) -> Event:
    return Event(z3.Int(f"{tag}_kind"), z3.Bool(f"{tag}_buy"), z3.Const(f"{tag}_px", c.ps), z3.Const(f"{tag}_qty", c.qs),
                 z3.Const(f"{tag}_tgt", c.ss))


def event_ok(e: Event, c: Cfg):
    """Input domain: kind among c.kinds, price in [1,P], qty in [1,QMAX] (integer model only)."""
    ks = z3.Or(*[e.kind == k for k in c.kinds])
    if c.bv:
        return ks
    return z3.And(ks, e.price >= 1, e.price <= c.P, e.qty >= 1, e.qty <= c.QMAX)


def _active(q):
    return z3.UGT(q, 0) if _bv(q) else q > 0


def wf(S: State, c: Cfg):
    """State invariant Inv (I0 + I1): bounds, non-negative qty, distinct seqs < nxt, not crossed."""
    parts = []
    sides = [(S.bp, S.bq, S.bt), (S.ap, S.aq, S.at)]
    slots = []
    for p, q, t in sides:
        for i in range(c.k):
            a = _active(q[i])
            slots.append((a, t[i]))
            parts += [q[i] >= 0, q[i] <= c.QMAX, z3.Implies(a, z3.And(p[i] >= 1, p[i] <= c.P, t[i] >= 0, t[i] < S.nxt))]
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            parts.append(z3.Implies(z3.And(slots[i][0], slots[j][0]), slots[i][1] != slots[j][1]))
    for i in range(c.k):
        for j in range(c.k):
            parts.append(z3.Implies(z3.And(_active(S.bq[i]), _active(S.aq[j])), S.bp[i] < S.ap[j]))
    return z3.And(*parts, S.nxt >= 0)


# ------------------------------------------------------------------------------------------------ the transition relation
def step(S: State, e: Event, c: Cfg, mut: str | None = None, free_select: str | None = None):
    """One event.  Returns (S', out) with out = {fills: [(valid, seq, price, qty)], rested, cancelled, seq, opp (pre view)}.

    ``mut`` injects one of lob_model.MUTATIONS (the same bug as in the Python spec variant).  ``free_select`` (a name prefix) replaces
    the priority/crossing logic by a NON-DETERMINISTIC choice of any non-empty maker (an over-approximation: used only by the 32-bit
    quantity proofs, which then hold for every matching order, so they do not depend on price/time priority at all)."""
    if mut is not None and mut not in MUTATIONS:  # a mistyped mutant name must never silently run the CORRECT spec
        raise ValueError(f"unknown mutation {mut!r}; expected one of {sorted(MUTATIONS)}")
    k, qs = c.k, c.qs
    z, one = cst(qs, 0), cst(qs, 1)
    buy = e.buy
    is_c, is_m, is_i, is_g = e.kind == 3, e.kind == 2, e.kind == 1, e.kind == 0
    op = [z3.If(buy, S.ap[i], S.bp[i]) for i in range(k)]
    oq0 = [z3.If(buy, S.aq[i], S.bq[i]) for i in range(k)]
    ot = [z3.If(buy, S.at[i], S.bt[i]) for i in range(k)]
    oq = list(oq0)
    better = lambda a, b: z3.If(buy, lt(a, b), lt(b, a))  # noqa: E731

    def crosses(p):
        if mut == "ignore_limit":
            return z3.BoolVal(True)
        if mut == "locked_book_allowed":
            lim = z3.If(buy, lt(p, e.price), lt(e.price, p))
        else:
            lim = z3.If(buy, le(p, e.price), le(e.price, p))
        return z3.Or(is_m, lim)

    def before(i, j):
        same = op[i] == op[j]
        if mut == "skip_price_priority":
            return lt(ot[i], ot[j])
        return z3.Or(better(op[i], op[j]), z3.And(same, lt(ot[j], ot[i]) if mut == "lifo_in_level" else lt(ot[i], ot[j])))

    wr = (lambda x: x % c.wrap) if c.wrap else (lambda x: x)  # noqa: E731
    rem = z3.If(is_c, z, e.qty)
    fills, extra = [], []
    for _ in range(k):
        elig = [z3.And(_active(oq[i]), crosses(op[i]), _active(rem)) for i in range(k)]
        if free_select:
            elig = [z3.And(_active(oq[i]), _active(rem)) for i in range(k)]
            sel = [z3.Bool(f"{free_select}_{len(fills)}_{i}") for i in range(k)]
            extra.extend([z3.Implies(sel[i], elig[i]) for i in range(k)])
            extra.extend([z3.Not(z3.And(sel[i], sel[j])) for i in range(k) for j in range(i)])
        else:
            sel = [z3.And(elig[i], *[z3.Implies(elig[j], before(i, j)) for j in range(k) if j != i]) for i in range(k)]
        fq = [z3.If(le(rem, oq[i]), rem, oq[i]) for i in range(k)]
        fprice = [op[i] if not (mut == "fill_at_incoming_price") else z3.If(is_m, op[i], e.price) for i in range(k)]
        valid = z3.Or(*sel)
        f_qty, f_price, f_seq = pick(sel, fq, z), pick(sel, fprice, cst(c.ps, 0)), pick(sel, ot, cst(c.ss, 0))
        fills.append((valid, f_seq, f_price, f_qty))
        oq = [z3.If(sel[i], wr(oq[i] - fq[i] - (one if mut == "partial_off_by_one" else z)), oq[i]) for i in range(k)]
        rem = wr(rem - f_qty - (f_qty if mut == "double_count_fill" else z))
    # leftover: rest (GTC, or IOC under the ioc_remainder_rests bug) if a slot is free, else cancel it
    own_q = [z3.If(buy, S.bq[i], S.aq[i]) for i in range(k)]
    own_p = [z3.If(buy, S.bp[i], S.ap[i]) for i in range(k)]
    own_t = [z3.If(buy, S.bt[i], S.at[i]) for i in range(k)]
    free = [own_q[i] == 0 for i in range(k)]
    rest_kind = z3.Or(is_g, z3.And(is_i, z3.BoolVal(mut == "ioc_remainder_rests")))
    wants = z3.And(z3.Not(is_c), rest_kind, _active(rem))
    place = [z3.And(wants, free[i], *[z3.Not(free[j]) for j in range(i)]) for i in range(k)]
    rested = z3.If(z3.Or(*place), rem, z)
    cancelled = z3.If(z3.And(z3.Not(is_c), _active(rem), z3.Not(z3.Or(*place))), rem, z)
    own_q2 = [z3.If(place[i], rem, own_q[i]) for i in range(k)]
    own_p2 = [z3.If(place[i], e.price, own_p[i]) for i in range(k)]
    own_t2 = [z3.If(place[i], S.nxt, own_t[i]) for i in range(k)]
    bq = [z3.If(buy, own_q2[i], oq[i]) for i in range(k)]
    aq = [z3.If(buy, oq[i], own_q2[i]) for i in range(k)]
    bp = [z3.If(buy, own_p2[i], S.bp[i]) for i in range(k)]
    ap = [z3.If(buy, S.ap[i], own_p2[i]) for i in range(k)]
    bt = [z3.If(buy, own_t2[i], S.bt[i]) for i in range(k)]
    at = [z3.If(buy, S.at[i], own_t2[i]) for i in range(k)]
    # cancel-by-seq acts on the pre-state slots (the matching part is a no-op for a cancel event)
    hb = [z3.And(is_c, S.bq[i] != 0, S.bt[i] == e.target) for i in range(k)]
    ha = [z3.And(is_c, S.aq[i] != 0, S.at[i] == e.target) for i in range(k)]
    cancelled = cancelled + pick(hb + ha, S.bq + S.aq, z)
    bq = [z3.If(hb[i], z, bq[i]) for i in range(k)]
    aq = [z3.If(ha[i], z, aq[i]) for i in range(k)]
    S2 = State(bp, bq, bt, ap, aq, at, S.nxt + cst(c.ss, 1))
    out = {"fills": fills, "rested": rested, "cancelled": cancelled, "seq": S.nxt, "extra": extra, "op": op, "oq": oq0, "ot": ot}
    return S2, out


# ------------------------------------------------------------------------------------------------ the properties
def props(S: State, e: Event, S2: State, out: dict, c: Cfg) -> dict:
    """The invariants I0..I7 as formulas over (pre-state, event, post-state, reported fills).  Integer model."""
    k = c.k
    op, oq, ot, fills = out["op"], out["oq"], out["ot"], out["fills"]
    buy, is_c = e.buy, e.kind == 3
    better = lambda a, b: z3.If(buy, a < b, b < a)  # noqa: E731
    P = {}
    P["I0"] = wf_post(S2, c)
    P["I1"] = z3.And(*[z3.Implies(z3.And(S2.bq[i] > 0, S2.aq[j] > 0), S2.bp[i] < S2.ap[j]) for i in range(k) for j in range(k)])
    tot = lambda s: sum(s.bq + s.aq, z3.IntVal(0))  # noqa: E731
    fsum = sum((f[3] for f in fills), z3.IntVal(0))
    P["I2"] = z3.If(is_c, z3.And(tot(S2) == tot(S) - out["cancelled"], fsum == 0, out["rested"] == 0),
                    z3.And(e.qty == fsum + out["rested"] + out["cancelled"], tot(S2) == tot(S) - fsum + out["rested"]))
    i3, i4, i5, i6 = [], [], [], []
    taker_left = z3.If(is_c, z3.IntVal(0), e.qty)
    done = [z3.IntVal(0)] * k  # per opposite slot: quantity already reported filled before this fill
    for valid, fseq, fprice, fqty in fills:
        in_book = z3.Or(*[z3.And(oq[i] > 0, ot[i] == fseq, op[i] == fprice) for i in range(k)])
        limit_ok = z3.Or(e.kind == 2, z3.If(buy, fprice <= e.price, fprice >= e.price))
        i3.append(z3.Implies(valid, z3.And(in_book, limit_ok)))
        left = [oq[i] - done[i] for i in range(k)]
        i4.append(z3.Implies(valid, z3.And(*[z3.Not(z3.And(left[i] > 0, better(op[i], fprice))) for i in range(k)])))
        i5.append(z3.Implies(valid, z3.And(*[z3.Not(z3.And(left[i] > 0, op[i] == fprice, ot[i] < fseq)) for i in range(k)])))
        mk_left = z3.Or(*[z3.And(ot[i] == fseq, oq[i] > 0, fqty <= left[i]) for i in range(k)])
        i6.append(z3.Implies(valid, z3.And(fqty > 0, fqty <= taker_left, mk_left)))
        done = [done[i] + z3.If(z3.And(valid, ot[i] == fseq), fqty, 0) for i in range(k)]
        taker_left = taker_left - z3.If(valid, fqty, 0)
    P["I3"], P["I4"], P["I5"] = z3.And(*i3), z3.And(*i4), z3.And(*i5)
    P["I6"] = z3.And(*i6, *[q >= 0 for q in S2.bq + S2.aq])
    nr = z3.And(out["rested"] == 0, *[z3.Not(z3.And(S2.bq[i] > 0, S2.bt[i] == S.nxt)) for i in range(k)],
                *[z3.Not(z3.And(S2.aq[i] > 0, S2.at[i] == S.nxt)) for i in range(k)])
    P["I7"] = z3.Implies(z3.Or(e.kind == 1, e.kind == 2), nr)
    return P


def wf_post(S: State, c: Cfg):
    """I0 on the post-state = the well-formedness part of Inv (without the not-crossed clause, which is I1)."""
    parts = []
    slots = []
    for p, q, t in ((S.bp, S.bq, S.bt), (S.ap, S.aq, S.at)):
        for i in range(c.k):
            a = q[i] > 0
            slots.append((a, t[i]))
            parts += [q[i] <= c.QMAX, z3.Implies(a, z3.And(p[i] >= 1, p[i] <= c.P, t[i] >= 0, t[i] < S.nxt))]
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            parts.append(z3.Implies(z3.And(slots[i][0], slots[j][0]), slots[i][1] != slots[j][1]))
    return z3.And(*parts)


def _dag(exprs) -> int:
    seen, stack = set(), list(exprs)
    while stack:
        x = stack.pop()
        if x.get_id() in seen:
            continue
        seen.add(x.get_id())
        stack.extend(x.children())
    return len(seen)


def _run(s: z3.Solver, timeout_ms: int, threads: int = 1) -> tuple[str, float, z3.ModelRef | None, str | None]:
    s.set("timeout", timeout_ms)
    t0 = time.perf_counter()
    r = s.check()
    dt = time.perf_counter() - t0
    if r == z3.unsat:
        return "proved", dt, None, None
    if r == z3.sat:
        return "counterexample", dt, s.model(), None
    return "unknown", dt, None, s.reason_unknown()


# ------------------------------------------------------------------------------------------------ one-step induction
def prove_step(c: Cfg, names=INVARIANTS, mutation: str | None = None, timeout_ms: int = 60000) -> list[dict]:
    """Inv(S) /\\ event /\\ step  =>  property, for each property separately (one solver call each)."""
    S, e = fresh_state("s", c), fresh_event("e", c)
    S2, out = step(S, e, c, mutation)
    P = props(S, e, S2, out, c)
    nodes = _dag([wf(S, c), event_ok(e, c)] + list(P.values()))
    res = []
    for n in names:
        s = z3.Solver()
        s.add(wf(S, c), event_ok(e, c), z3.Not(P[n]))
        r, dt, m, why = _run(s, timeout_ms)
        d = {"k": c.k, "property": n, "mutation": mutation, "result": r, "seconds": dt, "dag_nodes": nodes}
        if m is not None:
            d["pre"], d["event"] = decode_state(m, S, c), decode_event(m, e)
        if why:
            d["reason"] = why
        res.append(d)
    return res


# ------------------------------------------------------------------------------------------------ bounded model checking
def bmc(c: Cfg, n_events: int, mutation: str | None = None, timeout_ms: int = 120000) -> dict:
    """From the empty book: is there a sequence of <= n_events events after which some invariant I0..I7 fails?  unsat = none."""
    states = [empty_state(c)] + [fresh_state(f"b{n}", c) for n in range(1, n_events + 1)]
    evs = [fresh_event(f"v{n}", c) for n in range(n_events)]
    s = z3.Solver()
    allp, viol = [], []
    for n in range(n_events):
        s.add(event_ok(evs[n], c))
        S2, out = step(states[n], evs[n], c, mutation)
        s.add(*[a == b for a, b in zip(states[n + 1].flat(), S2.flat(), strict=True)])
        P = props(states[n], evs[n], states[n + 1], out, c)
        allp.append(P)
        viol.append(z3.Not(z3.And(*P.values())))
    s.add(z3.Or(*viol))
    r, dt, m, why = _run(s, timeout_ms)
    d = {"k": c.k, "N": n_events, "mutation": mutation, "result": r, "seconds": dt, "dag_nodes": _dag(s.assertions()), "P": c.P,
         "QMAX": c.QMAX}
    if why:
        d["reason"] = why
    if m is not None:
        seq = [decode_event(m, e) for e in evs]
        d["events"] = seq
        d["violated"] = [[nm for nm, f in P.items() if not z3.is_true(m.eval(f, model_completion=True))] for P in allp]
    return d


# ------------------------------------------------------------------------------------------------ decoding
def _val(m, x):
    return m.eval(x, model_completion=True).as_long()


def decode_event(m, e: Event) -> tuple:
    kind, buy = _val(m, e.kind), z3.is_true(m.eval(e.buy, model_completion=True))
    side, px, q = ("B" if buy else "S"), _val(m, e.price), _val(m, e.qty)
    if kind == 3:
        return ("cancel", _val(m, e.target))
    if kind == 2:
        return ("market", side, q)
    return ("limit", side, px, q, "GTC" if kind == 0 else "IOC")


def decode_state(m, S: State, c: Cfg) -> dict:
    g = lambda ps, qs, ts: sorted((_val(m, ps[i]), _val(m, ts[i]), _val(m, qs[i])) for i in range(c.k) if _val(m, qs[i]) != 0)  # noqa: E731
    return {"bids": g(S.bp, S.bq, S.bt), "asks": g(S.ap, S.aq, S.at), "nxt": _val(m, S.nxt)}


# ------------------------------------------------------------------------------------------------ 32-bit bit-vector version
def prove_bv(which: str, precondition: bool, c: Cfg | None = None, timeout_ms: int = 60000) -> dict:
    """32-bit unsigned quantities (prices/seqs 6-bit, see Cfg.pbits), values NOT bounded.  One step, k slots per side.

    BV_CONS   per-order conservation: widen every quantity to qbits+4 bits and require  Q = sum(fills) + rested + cancelled  and
              book total moves by exactly -fills + rested - cancelled(cancel events).  The step only SUBTRACTS (fill <= both
              remainders) or moves a leftover <= Q, so no precondition is expected to be needed beyond Inv's  'sum of resting
              quantities on each side fits in the sum width' being implied by zero-extension (reported either way by the solver).
    BV_DEPTH  a per-side running DEPTH counter (what real engines keep for cheap depth queries / risk checks) updated in 32-bit:
              depth_opp' = depth_opp - sum(fills), depth_own' = depth_own + rested.  Claim: depth' still equals the true sum of
              the slots.  Needs the precondition  sum(own resting) + Q <= 2^32 - 1  (``precondition=True`` adds exactly that, in
              wide arithmetic); without it Z3 finds an overflow counterexample.
    """
    c = c or Cfg(k=3, bv=True)
    c = Cfg(k=c.k, bv=True, qbits=c.qbits, pbits=c.pbits, kinds=(0, 1, 2))
    S, e = fresh_state("s", c), fresh_event("e", c)
    S2, out = step(S, e, c, free_select="sel")
    W = c.qbits + 4
    w = lambda x: z3.ZeroExt(4, x)  # noqa: E731
    tot = lambda qs: sum((w(q) for q in qs), z3.BitVecVal(0, W))  # noqa: E731
    fsum = sum((w(f[3]) for f in out["fills"]), z3.BitVecVal(0, W))
    s = z3.SolverFor("QF_BV") if False else z3.Solver()
    s.add(*out["extra"], z3.Or(e.kind == 0, e.kind == 1, e.kind == 2), z3.UGT(e.qty, 0))
    if which == "BV_CONS":
        goal = z3.And(w(e.qty) == fsum + w(out["rested"]) + w(out["cancelled"]),
                      tot(S2.bq + S2.aq) == tot(S.bq + S.aq) - fsum + w(out["rested"]))
    elif which == "BV_DEPTH":
        db, da = z3.BitVec("depth_b", c.qbits), z3.BitVec("depth_a", c.qbits)
        s.add(w(db) == tot(S.bq), w(da) == tot(S.aq))  # pre: counters equal the true sums
        f32 = sum((f[3] for f in out["fills"]), z3.BitVecVal(0, c.qbits))
        db2 = z3.If(e.buy, db + out["rested"], db - f32)  # 32-bit arithmetic, may wrap
        da2 = z3.If(e.buy, da - f32, da + out["rested"])
        goal = z3.And(w(db2) == tot(S2.bq), w(da2) == tot(S2.aq))
        if precondition:
            own = z3.If(e.buy, tot(S.bq), tot(S.aq))
            s.add(z3.ULE(own + w(e.qty), z3.BitVecVal(2**c.qbits - 1, W)))
    else:
        raise KeyError(which)
    s.add(z3.Not(goal))
    r, dt, m, why = _run(s, timeout_ms)
    d = {"property": which, "precondition": precondition, "result": r, "seconds": dt, "qbits": c.qbits, "k": c.k,
         "dag_nodes": _dag(s.assertions())}
    if m is not None:
        d["example"] = {"event": decode_event(m, e), "pre": decode_state(m, S, c)}
    return d


def prove_u32(which: str, precondition: bool, c: Cfg | None = None, timeout_ms: int = 60000) -> dict:
    """The same two 32-bit claims as ``prove_bv`` in an INTEGER encoding of unsigned machine arithmetic (every quantity update is
    taken mod 2^32 for U32_DEPTH; U32_CONS is exact-integer plus the no-underflow argument below, quantities in [0, 2^32 - 1]).  Bit-blasting the 32-bit chain times out (see the
    benchmark's ``bv_bitblast`` rows), the integer-mod encoding does not.  Full transition relation (priority included), k slots."""
    c = c or Cfg(k=3)
    M = 2**32
    c = Cfg(k=c.k, P=c.P, QMAX=M - 1, kinds=(0, 1, 2), wrap=M if which == "U32_DEPTH" else 0)
    S, e = fresh_state("s", c), fresh_event("e", c)
    S2, out = step(S, e, c)
    P = props(S, e, S2, out, c)
    tot = lambda qs: sum(qs, z3.IntVal(0))  # noqa: E731
    s = z3.Solver()
    s.add(wf(S, c), event_ok(e, c))
    if which == "U32_CONS":
        # exact-integer proof of I2 and I6 for quantities in [0, 2^32-1].  I6 (fill <= both remainders) means every machine
        # subtraction in the step has minuend >= subtrahend and the only addition is leftover <= Q <= 2^32-1, so the mod-2^32
        # machine semantics coincide with the exact semantics: no wrap is possible (the mod-encoded query is too slow for Z3).
        goal = z3.And(P["I2"], P["I6"])
    elif which == "U32_DEPTH":
        db, da = z3.Int("depth_b"), z3.Int("depth_a")
        s.add(db == tot(S.bq), da == tot(S.aq))  # pre: counters equal the true sums (so they are < 2^32 only if the sums are)
        s.add(db >= 0, db < M, da >= 0, da < M)
        fs = sum((f[3] for f in out["fills"]), z3.IntVal(0))
        db2 = z3.If(e.buy, (db + out["rested"]) % M, (db - fs) % M)
        da2 = z3.If(e.buy, (da - fs) % M, (da + out["rested"]) % M)
        goal = z3.And(db2 == tot(S2.bq), da2 == tot(S2.aq))
        if precondition:
            s.add(z3.If(e.buy, tot(S.bq), tot(S.aq)) + e.qty <= M - 1)
    else:
        raise KeyError(which)
    s.add(*out["extra"], z3.Not(goal))
    r, dt, m, why = _run(s, timeout_ms)
    d = {"property": which, "precondition": precondition, "result": r, "seconds": dt, "k": c.k, "dag_nodes": _dag(s.assertions())}
    if m is not None:
        d["example"] = {"event": decode_event(m, e), "pre": decode_state(m, S, c)}
    return d


# ------------------------------------------------------------------------------------------------ replay / differential check
def replay(events: list, mutation: str | None, c: Cfg, snapshot: dict | None = None) -> list[dict]:
    """Run ``events`` on the executable spec (with ``mutation``, capacity c.k), starting from the empty book or ``snapshot``,
    and return per step the invariants violated (checked by the independent ``lob_model.violations``)."""
    b = Book(c.k, mutation) if snapshot is None else Book.from_snapshot(snapshot, c.k, mutation)
    rows = []
    for ev in events:
        pre = b.snapshot()
        r = b.apply(ev)
        rows.append({"event": ev, "violated": sorted(violations(pre, ev, b.snapshot(), r, bounds=(c.P, c.QMAX)))})
    return rows


def concrete_step(snap: dict, ev: tuple, c: Cfg, mut: str | None = None) -> tuple[dict, list, int, int]:
    """Evaluate the SMT transition on a CONCRETE state/event (z3.simplify) -> (post snapshot, fills, rested, cancelled).
    Used to check the encoding against the Python spec (differential test)."""
    k = c.k
    pad = lambda xs, v: xs + [v] * (k - len(xs))  # noqa: E731
    b, a = snap["bids"], snap["asks"]
    S = State(pad([IntV(p) for p, _, _ in b], IntV(0)), pad([IntV(q) for _, _, q in b], IntV(0)), pad([IntV(t) for _, t, _ in b], IntV(0)),
              pad([IntV(p) for p, _, _ in a], IntV(0)), pad([IntV(q) for _, _, q in a], IntV(0)), pad([IntV(t) for _, t, _ in a], IntV(0)),
              IntV(snap["nxt"]))
    if ev[0] == "cancel":
        e = Event(IntV(3), z3.BoolVal(True), IntV(1), IntV(1), IntV(ev[1]))
    elif ev[0] == "market":
        e = Event(IntV(2), z3.BoolVal(ev[1] == "B"), IntV(1), IntV(ev[2]), IntV(0))
    else:
        e = Event(IntV(0 if ev[4] == "GTC" else 1), z3.BoolVal(ev[1] == "B"), IntV(ev[2]), IntV(ev[3]), IntV(0))
    S2, out = step(S, e, c, mut)
    g = lambda x: z3.simplify(x).as_long()  # noqa: E731
    mk = lambda ps, qs, ts: sorted((g(ps[i]), g(ts[i]), g(qs[i])) for i in range(k) if g(qs[i]) != 0)  # noqa: E731
    post = {"bids": mk(S2.bp, S2.bq, S2.bt), "asks": mk(S2.ap, S2.aq, S2.at), "nxt": g(S2.nxt)}
    fills = [(g(f[1]), g(f[2]), g(f[3])) for f in out["fills"] if z3.is_true(z3.simplify(f[0]))]
    return post, fills, g(out["rested"]), g(out["cancelled"])


def IntV(n: int):  # noqa: N802
    return z3.IntVal(n)


__all__ = ["Cfg", "KINDS", "MUTATIONS", "INVARIANTS", "step", "props", "prove_step", "bmc", "prove_bv", "prove_u32", "replay", "concrete_step", "wf", "fresh_state"]
