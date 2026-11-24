"""Report section for the lob_formal module. Every number is read from recorded JSON runs (p6lob_*)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_lob_formal as pl


def _s(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    pr, mu = load_run("p6lob_proofs"), load_run("p6lob_mutants")
    pl.solver_scaling(pr, fig_dir / "lob_formal_solver_scaling.png")
    pl.proved_table(pr, fig_dir / "lob_formal_proved_table.png")
    pl.mutation_results(mu, fig_dir / "lob_formal_mutation_results.png")
    pl.counterexample(mu, fig_dir / "lob_formal_counterexample.png")

    m, mm = pr["metrics"], mu["metrics"]
    L = []
    w = L.append
    w("## Limit order book: formal verification of the matching specification (Z3), mutation testing\n")
    w("> `axiom/formal/lob_model.py` is a ~150-line executable specification of a price-time-priority limit order book; "
      "`axiom/formal/lob_smt.py` encodes one matching step (and sequences of steps) in Z3 for a BOUNDED book and proves safety invariants. "
      "Everything here is a statement about the SPECIFICATION, not about the Rust engine or any other implementation. "
      "No market data is involved (synthetic=True).\n")
    w("| record | run id | code version |\n|---|---|---|")
    for r in (pr, mu):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` |")

    w(f"\n### 1. What is proved (Z3 {m['z3_version']})\n")
    w("Model: k resting-order slots per side, integer prices in [1, 4], quantities in [0, 3], sequence numbers as time stamps, one event "
      "per step (GTC limit, IOC limit, market, cancel; buy and sell by the same encoding); a leftover that finds no free slot is rejected "
      "and reported as cancelled. The matching loop is unrolled k times. Invariants (proved as: negation UNSAT):\n")
    for k, v in m["descriptions"].items():
        w(f"- **{k}**: {v}")
    w("\nI0 (well-formed) and I1 (not crossed) are state invariants, so a successful one-step proof makes them *inductive for the bounded "
      "model*; I2 to I7 are properties of the step, proved from every state satisfying I0 and I1 (reachable or not). I3 to I6 are defined over "
      "the *reported* fills and the pre-state remaining quantities, independently of how the transition computes them.\n")
    w("![proved / unknown table](figures/lob_formal_proved_table.png)\n")
    w("| k | formula DAG nodes | total solver s (I0..I7) | slowest invariant s | results |\n|---|---|---|---|---|")
    for r in m["one_step"]:
        res = {}
        for v in r["results"].values():
            res[v] = res.get(v, 0) + 1
        w(f"| {r['k']} | {r['dag_nodes']} | {_s(r['total_seconds'], 1)} | {_s(max(r['seconds'].values()), 1)} | {res} |")
    w("\nBigger price/quantity ranges (k = 3):\n")
    w("| P | QMAX | total solver s | results |\n|---|---|---|---|")
    for r in m["size_scaling"]:
        res = {}
        for v in r["results"].values():
            res[v] = res.get(v, 0) + 1
        w(f"| {r['P']} | {r['QMAX']} | {_s(r['total_seconds'], 1)} | {res} |")
    w("\n**Bounded model checking** from the EMPTY book: for every sequence of N events (all kinds, all prices/quantities/cancel targets in range), "
      "I0..I7 hold after every event. Cell = result (solver time):\n")
    ks = sorted({r["k"] for r in m["bmc"]})
    Ns = sorted({r["N"] for r in m["bmc"]})
    w("| k \\ N | " + " | ".join(str(n) for n in Ns) + " |\n|---|" + "---|" * len(Ns))
    for k in ks:
        cells = []
        for n in Ns:
            r = next(x for x in m["bmc"] if x["k"] == k and x["N"] == n)
            cells.append(r["result"] if r["seconds"] is None else f"{r['result']} ({r['seconds']:.1f}s)")
        w(f"| {k} | " + " | ".join(cells) + " |")
    unk = [r for r in m["bmc"] if r["result"] == "unknown"]
    w(f"\n{len(unk)} BMC cell(s) hit the {pr['config']['timeout_ms'] / 1000:.0f} s timeout and are **unknown, not proved**"
      + (": " + ", ".join(f"(k={r['k']}, N={r['N']})" for r in unk) if unk else " (none: every cell in the grid was decided)") + ".\n")
    w("![solver scaling](figures/lob_formal_solver_scaling.png)\n")

    w("### 2. 32-bit quantities: what overflow does\n")
    bvr = m["bitvector"]
    w("| property | encoding | precondition | result | s |\n|---|---|---|---|---|")
    for d in bvr:
        w(f"| {d['property']} | {d['encoding']} | {'sum(own side) + Q <= 2^32-1' if d['precondition'] else 'none'} | {d['result']} | {_s(d['seconds'], 1)} |")
    w("\n- **Conservation (`*_CONS`)** needs no precondition: every machine subtraction in the step has minuend >= subtrahend (fill <= both "
      "remainders, proved as I6) and the single addition is the leftover (<= Q), so unsigned wrap-around cannot occur per order. The 32-bit "
      "proof is the exact-integer one (the mod-2^32 formulation timed out) plus this argument; bit-blasting was decided only at tiny widths "
      "(rows above, and the unknown ones are not claimed).")
    w("- **Depth counter (`*_DEPTH`)**: a running per-side depth total kept in 32 bits (as engines do for O(1) depth/risk queries) is NOT "
      "provable unconstrained: Z3 finds a book whose own-side depth plus the incoming quantity exceeds 2^32 - 1 (the counter wraps and no longer equals the "
      "sum of the slots). It becomes provable under the exact precondition *sum of resting quantity on the order's own side + incoming quantity <= 2^32 - 1*. "
      "A genuine finding about the *design* choice of a 32-bit aggregate, not a bug in the specification.\n")

    w("### 3. Mutation testing\n")
    w(f"Eight deliberately broken variants of the matching rules (the same bug in the Z3 transition and in the executable spec). For each: Z3 "
      f"bounded model checking from the empty book (k = {mu['config']['k']}, N = {mu['config']['bmc_N']}), the counterexample decoded into an event "
      f"sequence and **replayed on the mutated executable spec** with the independent Python checker, and Hypothesis (random streams up to 8 events, "
      f"{mm['mutants'][0]['hypothesis']['budget']} examples per seed, {mm['mutants'][0]['hypothesis']['n_seeds']} fixed seeds; detection is probabilistic).\n")
    w("![mutation results](figures/lob_formal_mutation_results.png)\n")
    w("| mutant | Z3 | Z3 s | invariants violated (Z3) | replay on mutated spec | the same sequence on the CORRECT spec | one-step (k=3) invariants with counterexample | Hypothesis caught |\n"
      "|---|---|---|---|---|---|---|---|")
    for x in mm["mutants"]:
        h = x["hypothesis"]
        os_ = ",".join(p for p, v in x["one_step"].items() if v == "counterexample") or "-"
        w(f"| {x['mutation']} | {'caught' if x['z3_caught'] else x['z3_result'].upper()} | {_s(x['z3_seconds'])} | {','.join(x.get('z3_violated', [])) or '-'} | "
          f"{'confirmed: ' + ','.join(x['replay_violated']) if x.get('replay_confirmed') else 'NOT confirmed'} | "
          f"{'clean' if x.get('correct_spec_clean') else 'NOT clean'} | {os_} | {h['n_caught']}/{h['n_seeds']} seeds |")
    miss = [(x["mutation"], h["seed"]) for x in mm["mutants"] for h in x["hypothesis"]["runs"] if not h["caught"]]
    ctl = mm["control_correct_spec"]
    w(f"\nHypothesis misses (mutant, seed) within the budget: {miss if miss else 'none'}. Control: the correct spec produced "
      f"{sum(c['caught'] for c in ctl)} false alarm(s) in {len(ctl)} seeds. Z3 returned a counterexample for "
      f"{sum(x['z3_caught'] for x in mm['mutants'])}/{len(mm['mutants'])} mutants, and every decoded sequence replayed as a genuine violation: "
      f"{all(x.get('replay_confirmed') for x in mm['mutants'])}.\n")
    w("![annotated counterexample](figures/lob_formal_counterexample.png)\n")

    w("### 4. Where this does not work / limits\n")
    w("- Only the **specification** is proven, for a **bounded** model (small k, P, QMAX; N-event sequences). Nothing is proven about unbounded depth or "
      "size, the Rust engine, any production code, concurrency, fees, tick/lot rules, order modification, hidden/iceberg orders. Self-trade prevention is ignored "
      "(stated in the spec). The link between `lob_model.py` and the Z3 relation is by construction plus a differential test on random streams "
      "(for the correct spec and all mutants), not a verified compiler.\n"
      "- One-step inductiveness proves that I0/I1 are preserved from every well-formed state of the bounded model; it says nothing about states with more than k "
      "orders, or about quantities above QMAX other than the 32-bit rows in section 2. A full-capacity side rejects a leftover (modelled, reported as cancelled).\n"
      "- Timeouts are 'unknown'. The BMC grid and the one-step scaling show how fast the cost grows; larger k and N are not claimed.\n"
      "- 'Price priority' and 'time priority' are checked as stated in the docstring (against the reported fills); they are only as meaningful as that "
      "definition. The sequence-number counter and the 6-bit price/sequence widths used in the bit-vector rows are not themselves overflow-checked.\n"
      "- Hypothesis detection is a statement about these 5 seeds and this budget, not a general detection probability.\n")
    return L
