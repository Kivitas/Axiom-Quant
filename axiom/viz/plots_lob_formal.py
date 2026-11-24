"""Figures for the lob_formal module.  Built ONLY from recorded benchmark JSON (p6lob_proofs, p6lob_mutants)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

OKC, BADC, UNKC, NA = "#cfe8d5", "#f4c7c3", "#fbe7b5", "#e6e6e6"


def _cell(res):
    return {"proved": OKC, "counterexample": BADC, "unknown": UNKC}.get(res, NA)


def solver_scaling(rec, path):
    """Solver time vs bound: BMC (per k, vs N) and one-step induction (vs k).  'unknown' (timeout) marked with a red x."""
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0))
    ks = sorted({r["k"] for r in m["bmc"]})
    for i, k in enumerate(ks):
        rows = [r for r in m["bmc"] if r["k"] == k and r["seconds"] is not None]
        n = [r["N"] for r in rows]
        y = [max(r["seconds"], 1e-3) for r in rows]
        ax[0].plot(n, y, marker="o", lw=1.2, color=list(PALETTE.values())[1 + i % 5], label=f"k = {k} slots/side")
        unk = [j for j, r in enumerate(rows) if r["result"] == "unknown"]
        if unk:
            ax[0].scatter(np.array(n)[unk], np.array(y)[unk], marker="x", s=70, color=PALETTE["red"], zorder=5)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("events in sequence N (from the empty book)")
    ax[0].set_ylabel("solver time, all invariants at once (s)")
    ax[0].set_title("Bounded model checking: time vs N", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].set_xticks(sorted({r["N"] for r in m["bmc"]}))
    one = m["one_step"]
    k = [r["k"] for r in one]
    ax[1].plot(k, [max(r["total_seconds"], 1e-3) for r in one], marker="o", color=PALETTE["blue"], label="sum over I0..I7")
    ax[1].plot(k, [max(max(r["seconds"].values()), 1e-3) for r in one], marker="s", color=PALETTE["orange"], label="slowest single invariant")
    for r in one:
        for p, v in r["results"].items():
            if v == "unknown":
                ax[1].scatter([r["k"]], [r["seconds"][p]], marker="x", s=70, color=PALETTE["red"], zorder=5)
    ax2 = ax[1].twinx()
    ax2.plot(k, [r["dag_nodes"] for r in one], ls=":", color=PALETTE["gray"], label="formula DAG nodes")
    ax2.set_ylabel("DAG nodes (dotted)")
    ax[1].set_yscale("log")
    ax[1].set_xticks(k)
    ax[1].set_xlabel("resting-order slots per side k")
    ax[1].set_ylabel("solver time (s)")
    ax[1].set_title("One-step inductiveness: time vs k (P=4, QMAX=3)", fontsize=10)
    ax[1].legend(fontsize=8, loc="upper left")
    fig.suptitle("Solver time vs model bound (red x = timeout = 'unknown', not proved)", fontsize=10)
    _save(fig, rec, path)


def proved_table(rec, path):
    """The proved / unknown table: one-step (invariant x k), BMC (k x N) and the 32-bit findings."""
    _style()
    m = rec["metrics"]
    one, bmc, bv = m["one_step"], m["bmc"], m["bitvector"]
    props = list(one[0]["results"].keys())
    fig, ax = plt.subplots(3, 1, figsize=(10, 9.2), gridspec_kw={"height_ratios": [len(props) + 1, len(set(r["k"] for r in bmc)) + 1,
                                                                                     len(bv) + 1.6]})
    for a in ax:
        a.axis("off")
    cells = [[p] + [r["results"][p] for r in one] for p in props]
    tb = ax[0].table(cellText=cells, colLabels=["one-step invariant"] + [f"k={r['k']}" for r in one],
                     cellColours=[[NA] + [_cell(c) for c in row[1:]] for row in cells], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.25)
    ax[0].set_title("A. one-step: Inv(S) and one event of any kind => each invariant after the step", fontsize=9.5)
    ks = sorted({r["k"] for r in bmc})
    Ns = sorted({r["N"] for r in bmc})
    cells, cols = [], []
    for k in ks:
        row = [f"k={k}"]
        col = [NA]
        for N in Ns:
            r = next(x for x in bmc if x["k"] == k and x["N"] == N)
            row.append(r["result"] if r["seconds"] is None else f"{r['result']} ({r['seconds']:.1f}s)")
            col.append(_cell(r["result"]))
        cells.append(row)
        cols.append(col)
    tb = ax[1].table(cellText=cells, colLabels=["BMC from empty book"] + [f"N={n}" for n in Ns], cellColours=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.4)
    ax[1].set_title("B. bounded model checking: every sequence of N events, all invariants after every event", fontsize=9.5)
    cells, cols = [], []
    for d in bv:
        pre = "with precondition" if d["precondition"] else "unconstrained"
        cells.append([d["property"], d["encoding"].split(", free")[0].split(" (")[0], pre, f"{d['result']} ({d['seconds']:.1f}s)"])
        cols.append([NA, NA, NA, _cell(d["result"])])
    tb = ax[2].table(cellText=cells, colLabels=["property", "encoding", "quantities", "result"], cellColours=cols, loc="center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.8)
    tb.scale(1, 1.4)
    tb.auto_set_column_width(range(4))
    ax[2].set_title("C. 32-bit quantities: conservation holds; the depth counter overflows unless sum(own side) + Q <= 2^32 - 1", fontsize=9.5)
    fig.text(0.5, 0.945, "green = proved (UNSAT)   red = counterexample (SAT)   amber = unknown (timeout)   grey = not run", ha="center", fontsize=8.5)
    _save(fig, rec, path)


def mutation_results(rec, path):
    """Z3 (BMC, N=3) vs Hypothesis detection of every deliberate bug, plus whether the decoded counterexample replays."""
    _style()
    m = rec["metrics"]
    mu = m["mutants"]
    fig, ax = plt.subplots(figsize=(10.5, 1.2 + 0.55 * (len(mu) + 1)))
    ax.axis("off")
    rows, cols = [], []
    for x in mu:
        h = x["hypothesis"]
        ex = ",".join(str(r["examples_run"]) if r["caught"] else "miss" for r in h["runs"])
        rows.append([x["mutation"], ("CAUGHT " + ",".join(x["z3_violated"])) if x["z3_caught"] else x["z3_result"].upper(),
                     f"{x['z3_seconds']:.2f}s", "replays: violation confirmed" if x.get("replay_confirmed") else "NOT confirmed",
                     f"{h['n_caught']}/{h['n_seeds']} seeds; examples to catch: {ex}"])
        cols.append([NA, OKC if x["z3_caught"] else BADC, NA, OKC if x.get("replay_confirmed") else BADC,
                     OKC if h["n_caught"] == h["n_seeds"] else (UNKC if h["n_caught"] else BADC)])
    ctl = m["control_correct_spec"]
    rows.append(["(control) correct spec", "no counterexample", "", "-", f"{sum(c['caught'] for c in ctl)}/{len(ctl)} false alarms"])
    cols.append([NA, OKC, NA, NA, OKC if not any(c["caught"] for c in ctl) else BADC])
    tb = ax.table(cellText=rows, colLabels=["mutant", "Z3 (k=3, N=3)", "Z3 time", "Z3 sequence replayed on mutated spec",
                                            f"Hypothesis (budget {mu[0]['hypothesis']['budget']} examples)"],
                  cellColours=cols, loc="center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.55)
    tb.auto_set_column_width(range(5))
    ax.set_title("Mutation testing of the order-book specification", fontsize=10)
    _save(fig, rec, path)


def _book(ax, snap, fills=None, title="", pmax=4, hi=None):
    """Price ladder: bids to the left of the axis, asks to the right; width ~ quantity, oldest order nearest the axis."""
    ax.set_xlim(-8, 8)
    ax.set_ylim(0.4, pmax + 0.9)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_yticks(range(1, pmax + 1))
    ax.set_xticks([])
    for side, sgn, colr in (("bids", -1, PALETTE["blue"]), ("asks", 1, PALETTE["orange"])):
        by = {}
        for p, s, q in sorted(snap[side], key=lambda o: (o[0], o[1])):
            by.setdefault(p, []).append((s, q))
        for p, orders in by.items():
            x = 0.0
            for s, q in orders:
                w = 1.1 * q
                x0 = x if sgn > 0 else -x - w
                edge = PALETTE["red"] if hi is not None and s in hi else "white"
                ax.add_patch(Rectangle((x0, p - 0.32), w, 0.64, facecolor=colr, edgecolor=edge, lw=2.2 if edge != "white" else 1))
                ax.text(x0 + w / 2, p, f"#{s}\nq={q}", ha="center", va="center", fontsize=7, color="white")
                x += w
    ax.text(-7.8, pmax + 0.65, "bids", color=PALETTE["blue"], fontsize=8)
    ax.text(7.8, pmax + 0.65, "asks", color=PALETTE["orange"], fontsize=8, ha="right")
    ax.set_title(title, fontsize=8.2)
    ax.set_ylabel("price")


def counterexample(rec, path, mutant="lifo_in_level"):
    """Annotated Z3 counterexample for one mutant: the decoded event sequence replayed on the mutated spec, book after each event."""
    _style()
    x = next(m for m in rec["metrics"]["mutants"] if m["mutation"] == mutant)
    tr = x["trace"]
    n = len(tr)
    fig, ax = plt.subplots(1, n, figsize=(3.7 * n, 4.9), sharey=True)
    ax = np.atleast_1d(ax)
    for i, (a, st_) in enumerate(zip(ax, tr, strict=True)):
        ev = st_["event"]
        txt = {"limit": lambda e: f"{e[1]} limit {e[3]} @ {e[2]} {e[4]}", "market": lambda e: f"{e[1]} market {e[2]}",
               "cancel": lambda e: f"cancel #{e[1]}"}[ev[0]](ev)
        bad = bool(st_["violated"])
        maker_hi = {f[0] for f in st_["fills"]} if bad else None
        left = ", ".join(f"#{sq}(q={q})" for side in ("bids", "asks") for _, sq, q in st_["post"][side]) or "empty"
        if bad:
            _book(a, st_["pre"], title=f"event {i} (#{i}): {txt}\nbook BEFORE the event", hi=maker_hi)
        else:
            _book(a, st_["post"], title=f"event {i} (#{i}): {txt}\nbook AFTER the event")
        fl = "; ".join(f"fill #{f[0]}: {f[2]} @ {f[1]}" for f in st_["fills"]) or "no fills"
        a.set_xlabel(fl + (f"\nVIOLATES {','.join(st_['violated'])}; left after: {left}" if bad else "\ninvariants hold"), fontsize=8,
                     color=PALETTE["red"] if bad else PALETTE["ink"])
    fig.suptitle(f"Counterexample for mutant '{mutant}': Z3 sequence replayed on the mutated spec (red outline = "
                 f"maker filled in the violating step)", fontsize=9)
    _save(fig, rec, path)
