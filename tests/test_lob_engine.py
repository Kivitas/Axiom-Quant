"""Tests for the Rust LOB engine (engine/), its Python oracle and the order-flow generator.

* reference.py: hand-derived scenarios (independent of the Rust code).
* Differential tests: the Rust CLI and the pure-Python reference must produce IDENTICAL output lines
  (fills, acks, cancels, rejects, sequence numbers, full book snapshots with FIFO order) on Hypothesis-generated
  streams, adversarial streams and Hawkes-driven streams. Skipped (with a reason) if cargo is unavailable.
* Mutation check (slow): engines built with deliberate bugs must be caught by the differential test.
All data is simulated.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom.lob import reference, replay
from axiom.lob.flow import FLOW_LABEL, FlowParams, generate_flow, with_snapshots

CAP, TICKS = 64, 512


def lim(id_, side, price, qty, tif="GTC", post_only=False):
    e = {"op": "limit", "id": id_, "side": side, "price": price, "qty": qty}
    if tif != "GTC":
        e["tif"] = tif
    if post_only:
        e["post_only"] = True
    return e


# ------------------------------------------------------------------ reference oracle: hand-derived cases
def test_reference_fifo_partial_fill_maker_price():
    out = reference.run(
        [lim(1, "S", 101, 5), lim(2, "S", 101, 5), lim(3, "S", 102, 5), lim(9, "B", 103, 8), {"op": "snapshot"}],
        CAP,
        TICKS,
    )
    fills = [e for e in out if e["ev"] == "fill"]
    assert [(f["maker"], f["price"], f["qty"], f["maker_left"]) for f in fills] == [(1, 101, 5, 0), (2, 101, 3, 2)]
    assert out[-1]["asks"] == [[101, [[2, 2]]], [102, [[3, 5]]]] and out[-1]["bids"] == []
    assert [e["seq"] for e in out] == list(range(1, len(out) + 1))


def test_reference_replace_priority_rules():
    out = reference.run(
        [
            lim(1, "B", 100, 10),
            lim(2, "B", 100, 10),
            {"op": "replace", "id": 1, "price": 100, "qty": 4},
            {"op": "snapshot"},
            {"op": "replace", "id": 1, "price": 100, "qty": 5},
            {"op": "snapshot"},
        ],
        CAP,
        TICKS,
    )
    snaps = [e for e in out if e["ev"] == "snap"]
    assert snaps[0]["bids"] == [[100, [[1, 4], [2, 10]]]]  # reduce keeps priority
    assert snaps[1]["bids"] == [[100, [[2, 10], [1, 5]]]]  # increase loses priority
    assert any(e["ev"] == "reduce" and e["delta"] == 6 for e in out)


def test_reference_fok_ioc_postonly_rejects():
    out = reference.run(
        [
            lim(1, "S", 101, 5),
            lim(2, "B", 101, 6, "FOK"),
            lim(3, "B", 101, 1, post_only=True),
            lim(1, "B", 50, 1),
            {"op": "cancel", "id": 77},
            lim(4, "B", 0, 1),
            lim(5, "B", 5, 0),
            lim(6, "B", 101, 9, "IOC"),
        ],
        CAP,
        TICKS,
    )
    codes = [e["code"] for e in out if e["ev"] == "reject"]
    assert codes == ["POST_ONLY_CROSS", "DUP_ID", "UNKNOWN_ID", "BAD_PRICE", "BAD_QTY"]
    assert {"ev": "cancel", "id": 2, "qty": 6, "reason": "fok"} in [
        {k: v for k, v in e.items() if k != "seq"} for e in out
    ]
    ioc = [e for e in out if e["ev"] == "cancel" and e["id"] == 6]
    assert ioc[0]["qty"] == 4 and ioc[0]["reason"] == "ioc"


# ------------------------------------------------------------------ Rust differential
@pytest.fixture(scope="module")
def rust():
    try:
        return replay.binary()
    except replay.EngineUnavailable as exc:  # clear reason, not a silent pass
        pytest.skip(f"Rust engine unavailable (cargo missing or build failed): {exc}")


def diff(events, cap=CAP, ticks=TICKS, bin_path=None):
    return replay.run_events(events, cap, ticks, bin_path), reference.run(events, cap, ticks)


def first_mismatch(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    return (len(a), None, None) if len(a) != len(b) else None


@st.composite
def event(draw):
    id_ = draw(st.integers(1, 30))
    side = draw(st.sampled_from(["B", "S"]))
    price = draw(st.one_of(st.integers(95, 105), st.sampled_from([0, -4, 1, TICKS - 1, TICKS, 10**12])))
    qty = draw(st.one_of(st.integers(1, 12), st.sampled_from([0, -1, 1 << 30, (1 << 30) + 1])))
    kind = draw(st.integers(0, 99))
    if kind < 42:
        tif = draw(st.sampled_from(["GTC", "GTC", "GTC", "IOC", "FOK"]))
        return lim(id_, side, price, qty, tif, draw(st.booleans()) and draw(st.booleans()))
    if kind < 55:
        return {"op": "market", "id": id_, "side": side, "qty": qty}
    if kind < 75:
        return {"op": "cancel", "id": id_}
    if kind < 95:
        return {"op": "replace", "id": id_, "price": price, "qty": qty}
    return {"op": "snapshot"}


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(event(), min_size=1, max_size=120))
def test_differential_random_streams(rust, evs):
    evs = [*evs, {"op": "snapshot"}]
    a, b = diff(evs)
    assert a == b, first_mismatch(a, b)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(event(), min_size=20, max_size=150))
def test_differential_tiny_pool(rust, evs):
    # POOL_FULL path (capacity 4)
    evs = [*evs, {"op": "snapshot"}]
    a, b = diff(evs, cap=4)
    assert a == b, first_mismatch(a, b)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_differential_hawkes_flow(rust, seed):
    evs, meta = generate_flow(2500, seed)
    evs = with_snapshots(evs, 150)
    a, b = diff(evs, 4096, 4096)
    assert a == b, first_mismatch(a, b)
    kinds = {e["ev"] for e in a}
    assert {"ack", "fill", "cancel", "reject", "snap"} <= kinds
    assert meta["synthetic"] is True


def test_differential_adversarial_values_and_types(rust):
    bad = [
        {"op": "limit", "id": 1, "side": "B", "price": 10**30, "qty": 1},  # beyond i64
        {"op": "limit", "id": 2, "side": "B", "price": 100.5, "qty": 1},  # float
        {"op": "limit", "id": 3, "side": "B", "price": 100, "qty": True},  # bool is not an int
        {"op": "limit", "id": 4, "side": "B", "price": "100", "qty": 1},  # quoted number
        {"op": "limit", "id": 5, "side": "X", "price": 100, "qty": 1},
        {"op": "limit", "id": 6, "side": "B", "price": 100, "qty": 1, "tif": "gtc"},
        {"op": "limit", "id": 7, "side": "B", "price": 100, "qty": 1, "post_only": "yes"},
        {"op": "limit", "id": None, "side": "B", "price": 100, "qty": 1},
        {"op": "limit", "id": -1, "side": "B", "price": 100, "qty": 1},
        {"op": "limit", "id": 2**64, "side": "B", "price": 100, "qty": 1},
        {"op": "limit", "id": 2**64 - 1, "side": "B", "price": 100, "qty": 1},  # valid: max u64 id
        {"op": "limit", "side": "B", "price": 100, "qty": 1},  # missing id
        {"op": "limit", "id": 8, "side": "B", "price": 100},  # missing qty
        {"op": "market", "id": 9, "side": "S", "qty": -(2**63)},
        {"op": "market", "id": 9, "side": "S", "qty": 2**63},
        {"op": "cancel"},
        {"op": "cancel", "id": 12345678901234},
        {"op": "replace", "id": 2**64 - 1, "price": 100, "qty": 0},
        {"op": "replace", "id": 2**64 - 1, "price": 2**63 - 1, "qty": 1},
        {"op": "bogus", "id": 1},
        {"op": None},
        {"id": 3},
        {"op": "snapshot", "id": "zzz"},
        {"op": "limit", "id": 10, "side": "S", "price": 100, "qty": 1, "t": 1.5e-5, "note": "unknown keys are ignored"},
    ]
    a, b = diff([*bad, {"op": "snapshot"}])
    assert a == b, first_mismatch(a, b)
    assert sum(e["ev"] == "reject" for e in a) >= 20


def test_rust_cli_handles_garbage_lines(rust):
    import subprocess

    inp = 'not json\n{"op":\n{"op":"limit","id":1,"side":"B","price":100,"qty":2}\n\n{"op":"cancel","id":1,"x":[1]}\n[]\n{"op":"snapshot"}\n'
    r = subprocess.run([str(rust), "--capacity", "8", "--ticks", "512"], input=inp, capture_output=True, text=True)
    assert r.returncode == 0
    out = [json.loads(x) for x in r.stdout.splitlines()]
    assert [e["ev"] for e in out] == ["reject", "reject", "ack", "reject", "reject", "snap"]
    assert out[-1]["bids"] == [[100, [[1, 2]]]]


def test_scalar_and_avx2_engines_agree(rust):
    evs, _ = generate_flow(3000, 7, FlowParams(seed_levels=30))
    evs = with_snapshots(evs, 250)
    a = replay.run_events(evs, 4096, 4096)
    b = replay.run_events(evs, 4096, 4096, scalar=True)
    assert a == b


def test_replay_fails_loudly_without_cargo(monkeypatch, tmp_path):
    monkeypatch.setattr(replay.shutil, "which", lambda _name: None)
    monkeypatch.setattr(replay.Path, "home", classmethod(lambda cls: tmp_path))
    with pytest.raises(replay.EngineUnavailable, match="cargo"):
        replay.find_cargo()


# ------------------------------------------------------------------ mutation check (slow: builds 5 mutant binaries)
MUTANTS = ["mutant_fifo", "mutant_lock", "mutant_ioc", "mutant_prio", "mutant_price"]


@pytest.mark.slow
@pytest.mark.parametrize("mutant", MUTANTS)
def test_differential_catches_mutants(rust, mutant):
    exe = replay.build(release=True, features=mutant, target_dir=replay.ENGINE_DIR / "target" / f"mut_{mutant}")
    caught = False
    for seed in range(4):
        evs, _ = generate_flow(1500, seed)
        evs = with_snapshots(evs, 100)
        a = replay.run_events(evs, 4096, 4096, bin_path=exe)
        if a != reference.run(evs, 4096, 4096):
            caught = True
            break
    assert caught, f"differential test failed to catch {mutant}"


# ------------------------------------------------------------------ flow generator
def test_flow_is_reproducible_labelled_and_valid():
    e1, m1 = generate_flow(800, 5)
    e2, m2 = generate_flow(800, 5)
    assert e1 == e2 and m1 == m2
    assert m1["synthetic"] is True and m1["label"] == FLOW_LABEL
    ts = [e["t"] for e in e1]
    assert ts == sorted(ts)
    ids = [e["id"] for e in e1 if e["op"] in ("limit", "market")]
    assert len(ids) == len(set(ids))
    assert generate_flow(800, 6)[0] != e1


def test_flow_hawkes_burstiness_and_mix():
    p = FlowParams()
    evs, meta = generate_flow(20000, 3, p)
    arr = [e for e in evs if e["t"] > 0]
    n = len(arr)
    # mix: multinomial standard errors (4 sigma). A fallback (cancel/replace -> limit when nothing is live) is rare.
    kinds = {"limit": p.p_limit, "market": p.p_market, "cancel": p.p_cancel, "replace": p.p_replace}
    for k, pk in kinds.items():
        frac = sum(e["op"] == k for e in arr) / n
        assert abs(frac - pk) < 4 * np.sqrt(pk * (1 - pk) / n), (k, frac, pk)
    # burstiness: counts in windows of length w >> 1/(beta (1-n)) have Fano factor ~ 1/(1-n)^2 = 25 for n = 0.8
    # (Poisson would give 1). Finite-window and sampling error (about 160 windows) justify a wide [0.4, 1.8] band.
    t = np.array([e["t"] for e in arr])
    w = 5.0
    counts = np.histogram(t, bins=np.arange(0, t.max(), w))[0][:-1]
    fano = counts.var(ddof=1) / counts.mean()
    theory = 1 / (1 - p.branching) ** 2
    assert 0.4 * theory < fano < 1.8 * theory, (fano, theory)


def test_flow_validation():
    with pytest.raises(ValueError):
        generate_flow(10, 0, FlowParams(branching=1.0))
    with pytest.raises(ValueError):
        generate_flow(10, 0, FlowParams(p_limit=0.9))


def test_replay_module_path_constants():
    assert (Path(replay.ENGINE_DIR) / "Cargo.toml").exists()
