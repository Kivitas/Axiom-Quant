"""Tests for the executable LOB specification (Hypothesis on the spec itself) and for the Z3 verification (lob_smt)."""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom.formal import lob_model as M

PMAX, QMAX = 6, 5
SET = settings(max_examples=300, deadline=None, database=None, suppress_health_check=list(HealthCheck))


def _events(max_len=12):
    side = st.sampled_from(["B", "S"])
    px, qty = st.integers(1, PMAX), st.integers(1, QMAX)
    limit = st.builds(lambda s, p, q, t: ("limit", s, p, q, t), side, px, qty, st.sampled_from(["GTC", "GTC", "IOC"]))
    market = st.builds(lambda s, q: ("market", s, q), side, qty)
    cancel = st.builds(lambda t: ("cancel", t), st.integers(0, max_len))
    return st.lists(st.one_of(limit, limit, limit, market, cancel), max_size=max_len)


def run(events, mutation=None, capacity=None):
    b = M.Book(capacity, mutation)
    trace = []
    for ev in events:
        pre = b.snapshot()
        r = b.apply(ev)
        trace.append((pre, ev, b.snapshot(), r))
    return b, trace


# ------------------------------------------------------------------------------------------------ known answers
def test_price_priority_and_resting_price():
    b = M.Book()
    b.apply(("limit", "S", 12, 5, "GTC"))  # seq 0
    b.apply(("limit", "S", 10, 3, "GTC"))  # seq 1 (better price, later)
    r = b.apply(("limit", "B", 11, 4, "GTC"))  # seq 2: crosses only the 10
    assert [(f.maker, f.price, f.qty) for f in r.fills] == [
        (1, 10, 3)
    ]  # fills at the RESTING price 10, not the limit 11
    assert r.rested == 1 and b.snapshot()["bids"] == [(11, 2, 1)] and b.snapshot()["asks"] == [(12, 0, 5)]


def test_fifo_within_level_partial_fill_and_ioc():
    b = M.Book()
    b.apply(("limit", "B", 5, 2, "GTC"))  # 0
    b.apply(("limit", "B", 5, 4, "GTC"))  # 1
    r = b.apply(("limit", "S", 5, 3, "IOC"))  # 2: takes 2 from #0 then 1 from #1; nothing left
    assert [(f.maker, f.qty) for f in r.fills] == [(0, 2), (1, 1)] and r.rested == 0 and r.cancelled == 0
    assert b.snapshot()["bids"] == [(5, 1, 3)]
    r = b.apply(("market", "S", 10))  # eats the remaining 3, cancels the other 7
    assert sum(f.qty for f in r.fills) == 3 and r.cancelled == 7 and b.snapshot()["bids"] == []
    r = b.apply(("limit", "S", 4, 2, "IOC"))  # empty book: IOC leftover cancelled
    assert r.cancelled == 2 and not b.asks


def test_cancel_and_capacity_reject():
    b = M.Book(capacity=1)
    b.apply(("limit", "B", 3, 2, "GTC"))
    r = b.apply(("limit", "B", 2, 4, "GTC"))  # side full -> rejected, counted as cancelled
    assert r.cancelled == 4 and r.rested == 0
    assert b.apply(("cancel", 0)).cancelled == 2 and b.apply(("cancel", 0)).cancelled == 0  # second cancel is a no-op


def test_locked_prices_match_not_rest():
    b = M.Book()
    b.apply(("limit", "S", 4, 1, "GTC"))
    r = b.apply(("limit", "B", 4, 1, "GTC"))
    assert len(r.fills) == 1 and not b.bids and not b.asks


# ------------------------------------------------------------------------------------------------ invariants on the spec
@SET
@given(_events())
def test_all_invariants_hold_on_spec(events):
    _, tr = run(events, capacity=None)
    for pre, ev, post, r in tr:
        assert M.violations(pre, ev, post, r, bounds=(PMAX, 10**6)) == set()


@SET
@given(_events(), st.integers(1, 3))
def test_invariants_with_capacity(events, cap):
    _, tr = run(events, capacity=cap)
    for pre, ev, post, r in tr:
        assert M.violations(pre, ev, post, r) == set()
        assert len(post["bids"]) <= cap and len(post["asks"]) <= cap


@SET
@given(_events())
def test_never_crossed_and_nonnegative(events):
    b, tr = run(events)
    for _, _, post, _ in tr:
        if post["bids"] and post["asks"]:
            assert max(p for p, _, _ in post["bids"]) < min(p for p, _, _ in post["asks"])
        assert all(q > 0 for _, _, q in post["bids"] + post["asks"])


@SET
@given(_events())
def test_quantity_conservation_global(events):
    """submitted = filled(taker side) + resting + cancelled over the whole stream (each unit filled leaves BOTH sides once)."""
    b, tr = run(events)
    submitted = sum(e[2] if e[0] == "market" else e[3] for _, e, _, _ in tr if e[0] != "cancel")
    filled = sum(f.qty for *_, r in tr for f in r.fills)
    cancelled = sum(r.cancelled for *_, r in tr)
    resting = sum(q for _, _, q in tr[-1][2]["bids"] + tr[-1][2]["asks"]) if tr else 0
    rested = sum(r.rested for *_, r in tr)
    cancel_events = sum(r.cancelled for _, e, _, r in tr if e[0] == "cancel")
    taker_cancel = cancelled - cancel_events
    assert submitted == filled + rested + taker_cancel
    assert rested == filled + cancel_events + resting


@SET
@given(_events())
def test_fills_at_resting_price_and_fifo(events):
    _, tr = run(events)
    for pre, ev, _post, r in tr:
        if ev[0] == "cancel":
            continue
        pre_orders = {s: p for p, s, _ in pre["bids"] + pre["asks"]}
        for f in r.fills:
            assert f.price == pre_orders[f.maker]
        # within one step, makers at one price appear in increasing seq order
        by_price: dict[int, list[int]] = {}
        for f in r.fills:
            by_price.setdefault(f.price, []).append(f.maker)
        for ms in by_price.values():
            assert ms == sorted(ms)


@SET
@given(_events())
def test_determinism(events):
    a, ta = run(events, capacity=3)
    b, tb = run(events, capacity=3)
    assert a.snapshot() == b.snapshot()
    assert [(f.maker, f.price, f.qty) for *_, r in ta for f in r.fills] == [
        (f.maker, f.price, f.qty) for *_, r in tb for f in r.fills
    ]


def test_mutants_are_caught_by_checker_on_a_hand_example():
    ev = [("limit", "S", 5, 2, "GTC"), ("limit", "S", 5, 2, "GTC"), ("limit", "B", 5, 3, "GTC")]
    _, tr = run(ev, mutation="lifo_in_level")
    assert any("I5" in M.violations(*t) for t in tr)
    _, tr = run([("limit", "S", 5, 2, "GTC"), ("limit", "B", 6, 1, "GTC")], mutation="fill_at_incoming_price")
    assert any("I3" in M.violations(*t) for t in tr)
    _, tr = run([("limit", "S", 5, 2, "GTC"), ("limit", "B", 5, 1, "GTC")], mutation="locked_book_allowed")
    assert any("I1" in M.violations(*t) for t in tr)
    with pytest.raises(ValueError):
        M.Book(mutation="nope")


# ====================================================================================================== Z3 side
import random  # noqa: E402

from axiom.formal import lob_smt as S  # noqa: E402


def _rand_events(rng, n, pmax=4, qmax=3):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.15:
            out.append(("cancel", rng.randint(0, n)))
        elif r < 0.3:
            out.append(("market", rng.choice("BS"), rng.randint(1, qmax)))
        else:
            out.append(
                (
                    "limit",
                    rng.choice("BS"),
                    rng.randint(1, pmax),
                    rng.randint(1, qmax),
                    rng.choice(["GTC", "GTC", "IOC"]),
                )
            )
    return out


@pytest.mark.parametrize("mut", [None, *M.MUTATIONS])
def test_smt_encoding_matches_python_spec(mut):
    """Differential test: the Z3 transition relation evaluated on concrete states == the Python spec (with the same mutation)."""
    c = S.Cfg(k=3)
    rng = random.Random(7)
    for _ in range(6):
        b = M.Book(c.k, mut)
        for ev in _rand_events(rng, 6):
            snap = b.snapshot()
            r = b.apply(ev)
            post, fills, rested, cancelled = S.concrete_step(snap, ev, c, mut)
            assert post == b.snapshot()
            assert fills == [(f.maker, f.price, f.qty) for f in r.fills]
            assert (rested, cancelled) == (r.rested, r.cancelled)


def test_one_step_invariants_inductive():
    for k in (1, 2):
        res = S.prove_step(S.Cfg(k=k), timeout_ms=60000)
        assert all(r["result"] == "proved" for r in res), res


def test_bmc_empty_book_proved_and_non_vacuous():
    d = S.bmc(S.Cfg(k=2), 3, None, timeout_ms=60000)
    assert d["result"] == "proved"
    # non-vacuity: the correct model CAN fill and rest (a fill is satisfiable), so 'proved' is not an empty-domain artefact
    c = S.Cfg(k=2)
    st0, e = S.empty_state(c), S.fresh_event("v", c)
    s1, o1 = S.step(st0, e, c)
    import z3

    sv = z3.Solver()
    sv.add(S.event_ok(e, c))
    assert sv.check(o1["rested"] > 0) == z3.sat


@pytest.mark.parametrize("mut", M.MUTATIONS)
def test_every_mutant_has_z3_counterexample_that_replays(mut):
    c = S.Cfg(k=2)
    d = S.bmc(c, 3, mut, timeout_ms=60000)
    assert d["result"] == "counterexample", d
    rows = S.replay(d["events"], mut, c)
    bad = {v for r in rows for v in r["violated"]}
    assert bad, (mut, d["events"])  # replay on the executable (mutated) spec confirms a real violation
    z3_bad = {v for step_v in d["violated"] for v in step_v}
    assert bad & z3_bad  # the independent Python checker agrees with Z3 on at least one violated invariant
    assert not any(
        r["violated"] for r in S.replay(d["events"], None, c)
    )  # the correct spec is clean on the same events


def test_u32_findings():
    assert S.prove_u32("U32_CONS", False, S.Cfg(k=2))["result"] == "proved"
    d = S.prove_u32("U32_DEPTH", False, S.Cfg(k=2))
    assert d["result"] == "counterexample"  # unconstrained 32-bit depth counter overflows
    assert S.prove_u32("U32_DEPTH", True, S.Cfg(k=2))["result"] == "proved"  # with sum(own)+Q <= 2^32-1
    assert S.prove_bv("BV_DEPTH", False, S.Cfg(k=2, bv=True, qbits=32), timeout_ms=30000)["result"] == "counterexample"


def test_unknown_mutation_name_is_rejected_not_silently_ignored():
    import pytest

    from axiom.formal import lob_smt as S

    with pytest.raises(ValueError):
        S.bmc(S.Cfg(k=2), 1, "lifo_within_level")  # mistyped on purpose (the real name is lifo_in_level)
