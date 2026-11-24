"""Phase 6 / lob_formal: formal verification (Z3) of the SPECIFICATION of a price-time-priority limit order book, bounded in size.

Records (all synthetic=True: no market data is involved; these are proofs and tests about an executable spec):
  p6lob_proofs   - one-step inductive proofs of I0..I7 (k = 1..5 slots per side), bounded model checking from the empty book
                   (k x N grid, timeouts reported as 'unknown'), P/QMAX scaling, 32-bit bit-vector / integer-modular findings.
  p6lob_mutants  - 8 deliberately broken variants of the spec: Z3 counterexample (BMC N=3 and one-step), REPLAY of each decoded event
                   sequence on the mutated executable spec, and Hypothesis detection rates under fixed seeds and a stated budget.
WHAT IS PROVEN: only the specification (bounded k, small P/QMAX).  NOT the Rust engine, NOT unbounded sizes, NOT concurrency.
Usage: PYTHONPATH=. python benchmarks/phase6_lob_formal.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import z3
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import seed as hyp_seed
from hypothesis import strategies as st

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.formal import lob_model as M
from axiom.formal import lob_smt as S

PROV = dict(synthetic=True, source="AXIOM formal spec (Z3 + executable Python model); no market data", seed=0)
HYP_SEEDS = (11, 22, 33, 44, 55)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _events(max_len=8, pmax=4, qmax=3):
    side = st.sampled_from(["B", "S"])
    px, qty = st.integers(1, pmax), st.integers(1, qmax)
    limit = st.builds(lambda s, p, q, t: ("limit", s, p, q, t), side, px, qty, st.sampled_from(["GTC", "GTC", "IOC"]))
    market = st.builds(lambda s, q: ("market", s, q), side, qty)
    cancel = st.builds(lambda t: ("cancel", t), st.integers(0, max_len))
    return st.lists(st.one_of(limit, limit, limit, market, cancel), max_size=max_len)


def hypothesis_detect(mut: str | None, seed: int, budget: int, k: int = 3, pmax: int = 4, qmax: int = 3) -> dict:
    """Does Hypothesis (random event streams up to 8 events, generation phase only) find a violation of I0..I7 within ``budget`` examples?"""
    count = [0]

    @hyp_seed(seed)
    @settings(max_examples=budget, database=None, deadline=None, phases=[Phase.generate], suppress_health_check=list(HealthCheck))
    @given(_events(8, pmax, qmax))
    def prop(evs):
        count[0] += 1
        b = M.Book(k, mut)
        for ev in evs:
            pre = b.snapshot()
            r = b.apply(ev)
            v = M.violations(pre, ev, b.snapshot(), r, bounds=(pmax, qmax))
            assert not v, v

    try:
        prop()
        return {"seed": seed, "caught": False, "examples_run": count[0]}
    except AssertionError:
        return {"seed": seed, "caught": True, "examples_run": count[0]}


def _trace(events, mut, k):
    """Per-step books/fills of the (mutated) executable spec, for the annotated counterexample figure."""
    b = M.Book(k, mut)
    rows = []
    for ev in events:
        pre = b.snapshot()
        r = b.apply(ev)
        post = b.snapshot()
        rows.append({"event": list(ev), "pre": pre, "post": post, "fills": [[f.maker, f.price, f.qty] for f in r.fills],
                     "rested": r.rested, "cancelled": r.cancelled, "violated": sorted(M.violations(pre, ev, post, r, bounds=(4, 3)))})
    return rows


def _row(d):
    return {k: v for k, v in d.items() if k not in ("model",)}


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    TO = 20000 if quick else 45000
    recs = []

    # ================================================================================== proofs
    kmax = 3 if quick else 5
    step_rows = []
    for k in range(1, kmax + 1):
        res = S.prove_step(S.Cfg(k=k), timeout_ms=TO)
        step_rows.append({"k": k, "dag_nodes": res[0]["dag_nodes"], "total_seconds": sum(r["seconds"] for r in res),
                          "results": {r["property"]: r["result"] for r in res}, "seconds": {r["property"]: r["seconds"] for r in res}})
        _t(f"one-step k={k}: {sorted(set(r['result'] for r in res))} {step_rows[-1]['total_seconds']:.1f}s", t0)
    size_rows = []
    for P, Q in ([(4, 3), (8, 7)] if quick else [(4, 3), (8, 7), (16, 15), (64, 63)]):
        res = S.prove_step(S.Cfg(k=3, P=P, QMAX=Q), timeout_ms=TO)
        size_rows.append({"P": P, "QMAX": Q, "total_seconds": sum(r["seconds"] for r in res), "results": {r["property"]: r["result"] for r in res}})
        _t(f"one-step k=3 P={P} Q={Q}: {sorted(set(r['result'] for r in res))}", t0)

    ks, Ns = ([1, 2, 3], [1, 2, 3, 4]) if quick else ([1, 2, 3, 4], [1, 2, 3, 4, 5])
    bmc_rows = []
    for k in ks:
        blocked = False
        for N in Ns:
            if blocked:
                bmc_rows.append({"k": k, "N": N, "result": "not run (smaller N already unknown)", "seconds": None, "dag_nodes": None})
                continue
            d = S.bmc(S.Cfg(k=k), N, None, timeout_ms=TO)
            bmc_rows.append(_row(d))
            blocked = d["result"] == "unknown"
            _t(f"bmc k={k} N={N}: {d['result']} {d['seconds']:.1f}s dag={d['dag_nodes']}", t0)

    bv_rows = []
    cases = [("U32_CONS", False, 3), ("U32_DEPTH", False, 3), ("U32_DEPTH", True, 3)]
    for w, pre, k in cases:
        d = S.prove_u32(w, pre, S.Cfg(k=k), timeout_ms=TO)
        d["encoding"] = "integer, quantities in [0,2^32-1]" + (" with mod 2^32" if w == "U32_DEPTH" else " (exact; no-underflow argument)")
        bv_rows.append(d)
        _t(f"{w} pre={pre}: {d['result']} {d['seconds']:.1f}s", t0)
    bit_cases = [("BV_DEPTH", False, 2, 32), ("BV_CONS", False, 2, 2), ("BV_CONS", False, 2, 3)]
    if not quick:
        bit_cases += [("BV_DEPTH", True, 2, 8), ("BV_CONS", False, 2, 8)]
    for w, pre, k, qb in bit_cases:
        d = S.prove_bv(w, pre, S.Cfg(k=k, bv=True, qbits=qb), timeout_ms=TO)
        d["encoding"] = f"bit-vector, {qb}-bit quantities, free (non-deterministic) maker selection"
        bv_rows.append(d)
        _t(f"{w} bv{qb} pre={pre}: {d['result']} {d['seconds']:.1f}s", t0)

    head = next((r for r in step_rows if r["k"] == 3))
    recs.append(record_run("p6lob_proofs", {"quick": quick, "k_one_step": list(range(1, kmax + 1)), "timeout_ms": TO, "P": 4, "QMAX": 3,
                                            "bmc_k": ks, "bmc_N": Ns},
                           {"z3_version": z3.get_version_string(), "one_step": step_rows, "size_scaling": size_rows, "bmc": bmc_rows,
                            "bitvector": [_row(d) for d in bv_rows], "headline_k": 3, "headline": head,
                            "descriptions": M.DESCRIPTIONS},
                           Provenance(**PROV, note="proofs about a specification; bounded model; timeouts are reported as unknown")))

    # ================================================================================== mutants
    budget = 100 if quick else 400
    k = 3
    c = S.Cfg(k=k)
    mutants = []
    for mu in M.MUTATIONS:
        d = S.bmc(c, 3, mu, timeout_ms=TO)
        entry = {"mutation": mu, "z3_result": d["result"], "z3_seconds": d["seconds"], "z3_caught": d["result"] == "counterexample"}
        if entry["z3_caught"]:
            rows = S.replay(d["events"], mu, c)
            clean = S.replay(d["events"], None, c)
            z3_bad = sorted({v for sv in d["violated"] for v in sv})
            py_bad = sorted({v for r in rows for v in r["violated"]})
            entry.update(events=[list(e) for e in d["events"]], z3_violated=z3_bad, replay_violated=py_bad, replay_confirmed=bool(py_bad),
                         correct_spec_clean=not any(r["violated"] for r in clean), trace=_trace(d["events"], mu, k))
        steps = S.prove_step(c, mutation=mu, timeout_ms=TO)
        entry["one_step"] = {r["property"]: r["result"] for r in steps}
        first = next((r for r in steps if r["result"] == "counterexample"), None)
        if first is not None:
            snap, ev = first["pre"], first["event"]
            rep = S.replay([ev], mu, c, snapshot=snap)
            entry["one_step_example"] = {"property": first["property"], "pre": snap, "event": list(ev), "replay_violated": rep[0]["violated"]}
        hyp = [hypothesis_detect(mu, s, budget) for s in HYP_SEEDS]
        entry["hypothesis"] = {"budget": budget, "runs": hyp, "n_caught": sum(h["caught"] for h in hyp), "n_seeds": len(hyp)}
        mutants.append(entry)
        _t(f"mutant {mu}: z3={d['result']} replay={entry.get('replay_confirmed')} hyp={entry['hypothesis']['n_caught']}/{len(hyp)}", t0)
    control = [hypothesis_detect(None, s, budget) for s in HYP_SEEDS]
    recs.append(record_run("p6lob_mutants", {"quick": quick, "k": k, "bmc_N": 3, "P": 4, "QMAX": 3, "hypothesis_budget": budget,
                                             "hypothesis_seeds": list(HYP_SEEDS), "hypothesis_max_events": 8},
                           {"mutants": mutants, "control_correct_spec": control, "z3_version": z3.get_version_string()},
                           Provenance(**PROV, note="mutation testing of the spec; replay of Z3 counterexamples on the mutated executable spec")))
    _t("done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print([r["name"] for r in run(a.quick)])
