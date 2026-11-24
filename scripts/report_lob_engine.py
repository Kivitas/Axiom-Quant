"""Report section for the LOB engine (records lob_engine_*). Every number is read from recorded runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_lob_engine as P


def _rng(vals, nd=0):
    v = [x for x in vals if x is not None]
    f = f"{{:,.{nd}f}}"
    return f"{f.format(np.median(v))} ({f.format(min(v))}-{f.format(max(v))})"


def _verdict(speedup, label):
    if speedup > 1.15:
        return f"{label} is faster here ({speedup:.2f}x)"
    if speedup < 0.87:
        return f"{label} is SLOWER here ({speedup:.2f}x)"
    return f"{label} is about the same here ({speedup:.2f}x; within run-to-run noise)"


def build(fig_dir: pathlib.Path) -> list[str]:
    ver, lo, mu, pf = (load_run(n) for n in ("lob_engine_verification", "lob_engine_loom", "lob_engine_mutants", "lob_engine_perf"))
    fig_dir = pathlib.Path(fig_dir)
    P.latency_histograms(pf, fig_dir / "lob_latency.png")
    P.queue_comparison(pf, fig_dir / "lob_queues.png")
    P.simd_vs_scalar(pf, fig_dir / "lob_simd.png")
    P.throughput_variability(pf, fig_dir / "lob_variability.png")
    P.verification_table(lo, mu, fig_dir / "lob_verification.png")

    runs = P.pinned_runs(pf)
    allruns = pf["metrics"]["runs"]
    r0 = allruns[0]
    hw = r0["hw"]
    ck = r0["clock"]
    L = ["## Limit-order-book engine, lock-free queues and SIMD (Rust)", ""]
    L += [
        "**All order flow here is SIMULATED** (Hawkes arrivals, random-walk mid, random event mix; see `axiom/lob/flow.py`). "
        "Nothing is estimated from or evidence about a real market, there is no exchange protocol or network, and the timings come from a "
        "shared cloud VM: they are **not** production or colocated-exchange numbers.",
        "",
        "**What was built** (`engine/`, Rust std only): a price-time-priority matching engine (limit, market, IOC, FOK, post-only, cancel, replace) "
        "on a fixed array-indexed price ladder with an occupancy bitmap, per-level FIFO queues, a slab order pool and an open-addressing id table "
        "(no heap allocation after construction: verified with a counting allocator). The array ladder is the fast path because the tick range is bounded: "
        "insert/cancel/best-price are O(1) array accesses, at the cost of memory proportional to the tick range and rejecting prices outside it. "
        "Replace rule: same price and size not increased keeps time priority; any price change or size increase is cancel/replace and goes to the back of the queue. "
        "Self-trade policy: the protocol has no participant identity, so there is no self-trade prevention (a documented limitation). "
        "Also a bounded SPSC ring (Lamport, cached indices), a bounded MPMC queue (Vyukov), both on `std::sync::atomic` with 64-byte padding "
        "(layout proved by `size_of`/`align_of`/`offset_of` tests), a `Mutex<VecDeque>` baseline, and AVX2 kernels (bitmap scans, fill notional sums) "
        "with runtime detection and scalar fallbacks.",
        "",
    ]
    # ---------------- verification
    cargo = ver["metrics"]["cargo_test"]
    diff = ver["metrics"]["differential"]
    L += ["### Verification", ""]
    if not cargo.get("skipped"):
        L += [
            f"* `cargo test`: {cargo['passed']} passed, {cargo['failed']} failed across {len(cargo['binaries'])} test binaries "
            f"(unit/layout tests, proptest properties, deterministic fuzzer, allocation test, hand-derived semantics, SIMD-vs-scalar properties); "
            f"clippy warnings: {cargo.get('clippy_warnings')}.",
        ]
    L += [
        f"* Differential test (Rust CLI vs. the pure-Python oracle `axiom/lob/reference.py`, Hawkes-driven flow with snapshots every 100 events): "
        f"{len(diff['runs'])} streams, {diff['total_output_lines']:,} output lines (acks, fills, cancels, rejects, snapshots with per-level FIFO order), "
        f"all identical: **{diff['all_identical']}**. Hypothesis-generated and adversarial streams are in `tests/test_lob_engine.py`.",
        "* The fuzzer is a seeded, deterministic *mutational* fuzzer written for this repo (boundary-value dictionary, duplicate/deleted/swapped commands, "
        "id collisions, unknown ids, tiny pool; plus byte-level parser mutation). It is NOT libFuzzer/cargo-fuzz (no nightly toolchain) and has no coverage feedback.",
        "",
    ]
    L += ["| loom model | exploration | outcome | loom time |", "|---|---|---|---|"]
    for k, v in lo["metrics"].get("models", {}).items():
        outcome = ("rejected by loom, as required" if v["passed"] else "NOT rejected (FAIL)") if v["must_fail_in_loom"] else ("passes" if v["passed"] else "FAILS")
        L.append(f"| `{k[5:]}` | {v['model']} | {outcome} | {v['loom_seconds']:.1f} s |")
    L += ["", "| mutant (deliberate bug) | failing Rust tests | caught by Rust tests | caught by Rust-vs-Python differential |", "|---|---|---|---|"]
    for k, v in mu["metrics"].get("mutants", {}).items():
        L.append(f"| `{k}`: {v['description']} | {', '.join(v['rust_tests_failed']) or 'none'} | {v['caught_by_rust_tests']} | {v['caught_by_differential']} |")
    L += ["", "![loom and mutation results](figures/lob_verification.png)", ""]

    # ---------------- latency
    L += [
        "### Measurement setup (read this first)",
        "",
        f"* CPU: {hw['cpu_model']}, {hw['logical_cpus']} logical CPUs (shared VM, hypervisor flag present: {'hypervisor' in hw['selected_flags']}); "
        f"flags of interest present: {', '.join(hw['selected_flags'])}; kernel {hw['kernel']}; code built for baseline x86-64 (no `target-cpu=native`), AVX2 used via runtime detection.",
        f"* Machine load (`/proc/loadavg`, 1/5/15 min, run 1): before `{r0['load']['before']}`, mid-run `{r0['load']['during']}`, after `{r0['load']['after']}`. "
        f"These are kernel exponentially smoothed averages refreshed every ~5 s (coarse; the fraction is runnable/total tasks), and they include this benchmark's own busy threads. Python-side before/after the whole batch: `{pf['metrics']['loadavg_python_before']}` / `{pf['metrics']['loadavg_python_after']}`.",
        f"* Thread pinning with `sched_setaffinity`: {len(runs)} of {len(allruns)} repeats pinned (main/producer/consumer on CPUs "
        f"{r0['meta']['pinned']['main_cpu']}/{r0['meta']['pinned']['producer_cpu']}/{r0['meta']['pinned']['consumer_cpu']}); the rest unpinned. "
        "Pinning does not isolate the cores from the hypervisor or from other jobs on the VM.",
        f"* Timer: `Instant::now` (CLOCK_MONOTONIC, clocksource `{ck['clocksource']}`). Calibrated by timing an empty section back to back ({ck['samples']:,} samples): "
        f"min {ck['empty_min_ns']} ns, median {ck['empty_median_ns']} ns, p99 {ck['empty_p99_ns']} ns, p99.99 {ck['empty_p9999_ns']} ns; smallest non-zero delta {ck['min_nonzero_delta_ns']} ns. "
        "Reported latencies are RAW (not overhead-subtracted), so every per-event figure includes roughly the median overhead; the p99.99/max tails include the timer's own tail.",
        f"* {len(allruns)} full repeats of the whole benchmark (same seed), so the spread below is machine variability, not sampling of the flow.",
        "",
        "### Engine latency per path",
        "",
        "Pre-warmed book of 30 levels/side x 8 orders. Per iteration: insert (non-crossing), cancel of a random live order, cancel/replace (price change, loses priority), "
        "marketable 1-lot limit crossing the touch (depth restored untimed). Median over pinned repeats (min-max).",
        "",
        "| path | samples | p50 ns | p90 ns | p99 ns | p99.9 ns | p99.99 ns | max ns |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, lab in P.PATHS:
        row = [_rng([r["latency_ns"][k][p] for r in runs]) for p, _ in P.PCTS]
        L.append(f"| {lab} | {runs[0]['latency_ns'][k]['count']:,} | " + " | ".join(row) + " |")
    L += ["", "![latency histograms](figures/lob_latency.png)", ""]

    # ---------------- throughput
    tp = [r["throughput"] for r in runs]
    mixd = tp[0]["dense_output_mix"]
    L += [
        "### Single-thread throughput",
        "",
        f"* Dense book (prices within 30 ticks of mid): **{_rng([t['dense_auto_events_per_s'] / 1e6 for t in tp], 2)} M events/s** (median, min-max over pinned repeats); "
        f"sparse book (1900 ticks): {_rng([t['sparse_auto_events_per_s'] / 1e6 for t in tp], 2)} M events/s.",
        f"* The stream is a random mix (45% limit incl. IOC/FOK/post-only, 12% market, 28% cancel, 15% replace); about half of the cancels/replaces target ids that are no longer live "
        f"and are rejected cheaply, so this is a mixed-work rate, not a pure matching rate: output mix in the dense run: {mixd['ack']:,} acks, {mixd['fill']:,} fills, "
        f"{mixd['cancel']:,} cancels, {mixd['reduce']:,} reduces, {mixd['reject']:,} rejects.",
        "",
        "![throughput and variability](figures/lob_variability.png)",
        "",
    ]

    # ---------------- queues
    qt = {q: [r["queues"][q] for r in runs] for q, _ in P.QNAMES}
    iv = runs[0]["queues"]["spsc"]["paced"]["interval_ns"]
    L += [
        "### Queues: SPSC vs MPMC vs Mutex<VecDeque>",
        "",
        f"One producer and one consumer thread, capacity 1024; the producer is open-loop paced at {1e9 / iv:,.0f} msg/s "
        "and stamps each message just before the enqueue call; the consumer stamps on dequeue and after the engine finished matching it "
        "(tick-to-trade = enqueue stamp to end of matching, one monotonic clock for both threads, two timer reads of overhead). "
        "Saturated runs have no pacing. Median over pinned repeats (min-max).",
        "",
        "| queue | queue transit p50 ns | transit p99 ns | tick-to-trade p50 ns | t2t p99 ns | t2t p99.9 ns | t2t p99.99 ns | saturated queue-only Mmsg/s | saturated with matching Mmsg/s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for q, lab in P.QNAMES:
        a = qt[q]
        L.append(
            f"| {lab} | {_rng([x['paced']['queue_latency_ns']['p50'] for x in a])} | {_rng([x['paced']['queue_latency_ns']['p99'] for x in a])} | "
            f"{_rng([x['paced']['tick_to_trade_ns']['p50'] for x in a])} | {_rng([x['paced']['tick_to_trade_ns']['p99'] for x in a])} | "
            f"{_rng([x['paced']['tick_to_trade_ns']['p999'] for x in a])} | {_rng([x['paced']['tick_to_trade_ns']['p9999'] for x in a])} | "
            f"{_rng([x['saturated_queue_only']['msgs_per_s'] / 1e6 for x in a], 2)} | {_rng([x['saturated_with_engine']['msgs_per_s'] / 1e6 for x in a], 2)} |"
        )
    unp = [r for r in allruns if not r["meta"]["pinned"]["applied"]]
    if unp:
        L += ["", f"Same table for the {len(unp)} UNPINNED repeats (tick-to-trade ns, median (min-max)); pinning is not obviously better on a shared VM "
              "because a pinned thread cannot migrate away from a busy core:", "",
              "| queue | t2t p50 | t2t p99 | t2t p99.9 | saturated queue-only Mmsg/s |", "|---|---|---|---|---|"]
        for q, lab in P.QNAMES:
            a = [r["queues"][q] for r in unp]
            L.append(f"| {lab} | {_rng([x['paced']['tick_to_trade_ns']['p50'] for x in a])} | {_rng([x['paced']['tick_to_trade_ns']['p99'] for x in a])} | "
                     f"{_rng([x['paced']['tick_to_trade_ns']['p999'] for x in a])} | {_rng([x['saturated_queue_only']['msgs_per_s'] / 1e6 for x in a], 2)} |")
    med = lambda q, f: float(np.median([f(x) for x in qt[q]]))  # noqa: E731
    s_t = med("spsc", lambda x: x["saturated_queue_only"]["msgs_per_s"]) / med("mutex", lambda x: x["saturated_queue_only"]["msgs_per_s"])
    m_t = med("mpmc", lambda x: x["saturated_queue_only"]["msgs_per_s"]) / med("mutex", lambda x: x["saturated_queue_only"]["msgs_per_s"])
    s_l = med("mutex", lambda x: x["paced"]["tick_to_trade_ns"]["p50"]) / med("spsc", lambda x: x["paced"]["tick_to_trade_ns"]["p50"])
    m_l = med("mutex", lambda x: x["paced"]["tick_to_trade_ns"]["p50"]) / med("mpmc", lambda x: x["paced"]["tick_to_trade_ns"]["p50"])
    s_99 = med("mutex", lambda x: x["paced"]["tick_to_trade_ns"]["p99"]) / med("spsc", lambda x: x["paced"]["tick_to_trade_ns"]["p99"])
    L += [
        "",
        "Reading (derived from the table above, median over pinned repeats): "
        f"saturated queue-only throughput: {_verdict(s_t, 'SPSC vs mutex')}; {_verdict(m_t, 'MPMC vs mutex')}. "
        f"Median tick-to-trade (mutex/lock-free ratio of medians): {_verdict(s_l, 'SPSC')}, {_verdict(m_l, 'MPMC')}. "
        f"p99 tick-to-trade: {_verdict(s_99, 'SPSC (mutex/SPSC ratio of medians)')}. Tail percentiles (p99.9 and beyond) are dominated by VM scheduling/hypervisor noise and vary by orders of magnitude "
        "between repeats and between queues for reasons unrelated to the queue algorithm, so they do not rank the queues; see the variability figure.",
        "",
        "![queue comparison](figures/lob_queues.png)",
        "",
    ]

    # ---------------- SIMD
    s = [r["simd"] for r in runs]
    L += ["### SIMD (AVX2) vs scalar", ""]
    if not s[0]["avx2_available"]:
        L += ["AVX2 is not available on this CPU: only scalar paths were measured."]
    else:
        L += [
            "Both AVX2 kernels are checked bit-for-bit against the scalar code with proptest (`tests/simd_props.rs`) and the equality flag was re-checked in every benchmark run "
            f"(all equal: {all(b['equal'] for r in s for b in r['bitmap_scan'] + r['notional_sum'])}).",
            "",
            "| empty words before hit | scalar first_set ns | AVX2 first_set ns | speedup |",
            "|---|---|---|---|",
        ]
        for i, b in enumerate(s[0]["bitmap_scan"]):
            sc = np.median([r["bitmap_scan"][i]["first_scalar_ns"] for r in s])
            av = np.median([r["bitmap_scan"][i]["first_avx2_ns"] for r in s])
            L.append(f"| {b['gap_words']} | {sc:.1f} | {av:.1f} | {sc / av:.2f}x |")
        L += ["", "| fills per batch | scalar ns/fill | AVX2 ns/fill | speedup |", "|---|---|---|---|"]
        for i, b in enumerate(s[0]["notional_sum"]):
            sc = np.median([r["notional_sum"][i]["scalar_ns_per_fill"] for r in s])
            av = np.median([r["notional_sum"][i]["avx2_ns_per_fill"] for r in s])
            L.append(f"| {b['n']} | {sc:.3f} | {av:.3f} | {sc / av:.2f}x |")
        d_sc = np.median([t["dense_scalar_events_per_s"] for t in tp])
        d_av = np.median([t["dense_auto_events_per_s"] for t in tp])
        s_sc = np.median([t["sparse_scalar_events_per_s"] for t in tp])
        s_av = np.median([t["sparse_auto_events_per_s"] for t in tp])
        L += [
            "",
            f"End to end (single-thread engine, medians): dense book scalar {d_sc / 1e6:.2f} vs AVX2 {d_av / 1e6:.2f} M events/s ({d_av / d_sc:.2f}x); "
            f"sparse book scalar {s_sc / 1e6:.2f} vs AVX2 {s_av / 1e6:.2f} M events/s ({s_av / s_sc:.2f}x). "
            "Where the best price moves only a few words (the realistic dense case) the vector path is no faster than the scalar loop (it can be slower: setup and the "
            "scalar head/tail handling dominate); it pays off only when the next occupied level is tens of words away, which a realistic book almost never needs. "
            "The batch notional sum gains only on batches of a few hundred fills or more.",
            "",
            "![SIMD vs scalar](figures/lob_simd.png)",
            "",
        ]
    # ---------------- limits
    L += [
        "### Where this does not work / limits",
        "",
        "* No real exchange protocol, no network stack, no market data: events are JSONL-parsed or built in memory; one instrument; integer ticks within a bounded range "
        "(prices outside `[1, ticks-1]` are rejected); no participant identity, hence no self-trade prevention; no iceberg/stop/auction orders; the flow is simulated and the mid does not react to it.",
        "* Timings are from a shared 4-vCPU virtual machine with other jobs running and no guaranteed core isolation. Pinning with `sched_setaffinity` does not stop hypervisor "
        "preemption. Tail percentiles (p99.9 and above) and `max` include VM scheduling noise and the timer's own tail and must not be read as properties of the engine or the queues. "
        "Do not compare these numbers with published colocated-exchange latencies.",
        "* Raw timings include about the median timer overhead stated above; histograms are HdrHistogram with 3 significant digits.",
        "* loom explores interleavings of small models (2-4 threads, capacity-2 rings, 2-3 items) under its C11-style memory model, exhaustively for the models marked so and "
        "only preemption-bounded for the 4-thread model. It does not cover large capacities or long runs, hardware-specific behaviour (TSO vs ARM), `compare_exchange_weak` spurious "
        "failure paths (strong CAS is used under loom), nor the SIMD and matching code. Passing loom is evidence, not proof, for the real queues; the threaded std tests add only "
        "stress coverage. The broken (Relaxed) variants being rejected shows the models are sensitive to the ordering argument, for the specific Relaxed bugs tried.",
        "* The mutation check uses 5 hand-written bugs; catching them does not prove absence of other bugs. The deterministic fuzzer has no coverage feedback and is not libFuzzer.",
        "* Throughput is for a mixed stream with many cheap rejects; it is not a pure matching rate, and a single run of 2M events takes well under a second, so cache/branch state is warm.",
        "",
    ]
    return L
