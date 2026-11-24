"""Phase 6: LOB matching engine (Rust) verification + performance benchmarks. ALL DATA IS SIMULATED.

Records (each via ``record_run`` with ``Provenance(synthetic=True, ...)``):
  lob_engine_verification  cargo test summary, differential Rust-vs-Python results on Hawkes-driven flow
  lob_engine_loom          loom model-checking results (correct models pass, broken variants are caught)
  lob_engine_mutants       deliberate bugs vs. property tests / fuzzer / differential test
  lob_engine_perf          latency / throughput / queue / SIMD measurements (several repeats, hardware, load)
Timings are from a shared 4-vCPU cloud VM without core isolation: NOT production or colocated-exchange numbers.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.lob import reference, replay
from axiom.lob.flow import FLOW_LABEL, generate_flow, with_snapshots

ENG = replay.ENGINE_DIR
SEED = 12345
LOOM_MODELS = {  # description of what each model explores (configuration, not a result)
    "loom_spsc_two_items": "SPSC cap 2, producer pushes 2, consumer pops 2 (spinning); exhaustive",
    "loom_spsc_three_items_wraparound": "SPSC cap 2, 3 items (ring wraps, producer blocks when full); exhaustive",
    "loom_mpmc_2_producers_1_consumer": "MPMC cap 2, 2 producers x1, 1 consumer x2 (spinning); exhaustive",
    "loom_mpmc_1_producer_2_consumers": "MPMC cap 2, 1 producer x2, 2 consumers x1 try-once + drain; exhaustive",
    "loom_mpmc_2_producers_2_consumers": "MPMC cap 2, 2 producers x1, 2 consumers x1 try-once + drain; preemption bound 2 (NOT exhaustive)",
    "loom_mpmc_wraparound_single_pair": "MPMC cap 2, 1 producer / 1 consumer, 3 items (cell reuse on 2nd lap); exhaustive",
    "loom_catches_broken_spsc_relaxed_tail_store": "BROKEN SPSC (Relaxed tail store, cap 2, 2 items): loom must report a violation",
    "loom_catches_broken_mpmc_relaxed_publish": "BROKEN MPMC (Relaxed seq publish, 1P/1C x2): loom must report a violation",
}
MUTANTS = {
    "mutant_fifo": "new order joins the HEAD of its level queue (LIFO)",
    "mutant_lock": "matching uses strict < / > so a crossing limit at the touch price rests (locked book)",
    "mutant_ioc": "IOC remainder rests on the book instead of being cancelled",
    "mutant_prio": "replace keeps time priority even when the size is increased",
    "mutant_price": "fills execute at the taker's limit price instead of the maker's price",
}


def sh(cmd, env=None, cwd=ENG, timeout=900):
    """Run a command; stderr is merged into stdout (cargo prints `Running ...` on stderr, results on stdout)."""
    e = {**os.environ, **(env or {})}
    return subprocess.run(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)


def cargo():
    return replay.find_cargo()


def parse_cargo_test(out: str) -> dict:
    """Parse `cargo test` output into per-binary pass/fail counts and per-test outcomes."""
    bins, cur = [], None
    for line in out.splitlines():
        m = re.match(r"\s*Running (\S+)", line)
        if m:
            cur = {"binary": m.group(1), "passed": 0, "failed": 0, "tests": {}}
            bins.append(cur)
            continue
        m = re.match(r"test (\S+) \.\.\. (ok|FAILED|ignored)", line)
        if m and cur is not None:
            cur["tests"][m.group(1)] = m.group(2)
        m = re.match(r"test result: \w+\. (\d+) passed; (\d+) failed", line)
        if m and cur is not None:
            cur["passed"], cur["failed"] = int(m.group(1)), int(m.group(2))
    tot_p = sum(b["passed"] for b in bins)
    tot_f = sum(b["failed"] for b in bins)
    return {"binaries": bins, "passed": tot_p, "failed": tot_f}


def prov(note):
    return Provenance(synthetic=True, source="AXIOM lob_engine (Rust engine + Python oracle), simulated order flow", seed=SEED, note=note)


# ------------------------------------------------------------------ verification
def verification(quick: bool) -> dict:
    t0 = time.time()
    cargo_res = {"skipped": True}
    if not quick:
        r = sh([cargo(), "test", "--release"])
        cargo_res = {"skipped": False, "returncode": r.returncode, **parse_cargo_test(r.stdout)}
        cl = sh([cargo(), "clippy", "--release", "--all-targets"])
        cargo_res["clippy_returncode"] = cl.returncode
        cargo_res["clippy_warnings"] = sum(
            1 for ln in cl.stdout.splitlines() if ln.startswith("warning:") and "generated" not in ln
        )
    # differential: Rust CLI vs pure-Python reference on Hawkes-driven flow (+ snapshots)
    seeds = list(range(2 if quick else 8))
    n_ev = 1500 if quick else 4000
    diffs = []
    for s in seeds:
        evs, meta = generate_flow(n_ev, s)
        evs = with_snapshots(evs, 100)
        a = replay.run_events(evs, 4096, 4096)
        b = reference.run(evs, 4096, 4096)
        kinds: dict[str, int] = {}
        for e in a:
            kinds[e["ev"]] = kinds.get(e["ev"], 0) + 1
        diffs.append(
            {"seed": s, "input_events": len(evs), "output_lines": len(a), "identical": a == b, "output_kinds": kinds,
             "fills": kinds.get("fill", 0), "snapshots": kinds.get("snap", 0)}
        )
    return {
        "cargo_test": cargo_res,
        "differential": {
            "flow_label": FLOW_LABEL,
            "runs": diffs,
            "all_identical": all(d["identical"] for d in diffs),
            "total_output_lines": sum(d["output_lines"] for d in diffs),
        },
        "wall_s": time.time() - t0,
    }


# ------------------------------------------------------------------ loom
def loom() -> dict:
    env = {"RUSTFLAGS": "--cfg loom"}
    base = [cargo(), "test", "--release", "--test", "loom_queues", "--target-dir", "target/loom"]
    b = sh(base + ["--no-run"], env=env)
    if b.returncode != 0:
        raise RuntimeError("loom build failed:\n" + b.stdout[-2000:])
    res = {}
    for name, desc in LOOM_MODELS.items():
        t = time.time()
        r = sh(base + ["--", "--exact", name], env=env, timeout=900)
        m = re.search(r"finished in ([\d.]+)s", r.stdout)
        res[name] = {
            "model": desc,
            "passed": r.returncode == 0,
            "must_fail_in_loom": name.startswith("loom_catches"),
            "loom_seconds": float(m.group(1)) if m else time.time() - t,
        }
    return {"models": res, "loom_version": "0.7 (Cargo.lock)", "all_ok": all(v["passed"] for v in res.values())}


# ------------------------------------------------------------------ mutants
def mutants() -> dict:
    out = {}
    for mu, desc in MUTANTS.items():
        tdir = ENG / "target" / f"mut_{mu}"
        exe = replay.build(release=True, features=mu, target_dir=tdir)
        r = sh(
            [cargo(), "test", "--release", "--features", mu, "--target-dir", str(tdir), "--no-fail-fast",
             "--test", "properties", "--test", "fuzz", "--test", "semantics"]
        )
        parsed = parse_cargo_test(r.stdout)
        failed = sorted(t for b in parsed["binaries"] for t, v in b["tests"].items() if v == "FAILED")
        first = None
        for s in range(6):
            evs, _ = generate_flow(1500, s)
            evs = with_snapshots(evs, 100)
            a = replay.run_events(evs, 4096, 4096, bin_path=exe)
            ref = reference.run(evs, 4096, 4096)
            if a != ref:
                idx = next((i for i, (x, y) in enumerate(zip(a, ref)) if x != y), min(len(a), len(ref)))
                first = {"seed": s, "first_mismatch_line": idx}
                break
        out[mu] = {
            "description": desc,
            "rust_tests_failed": failed,
            "caught_by_rust_tests": len(failed) > 0,
            "caught_by_differential": first is not None,
            "differential_detail": first,
        }
    return {"mutants": out, "all_caught": all(v["caught_by_rust_tests"] and v["caught_by_differential"] for v in out.values())}


# ------------------------------------------------------------------ performance
def perf(quick: bool) -> dict:
    exe = replay.build()
    bench = exe.parent / "axiom_bench"
    plan = [(1, 1)] if quick else [(1, 6), (0, 4)]  # (pin flag, repeats)
    runs = []
    load0 = open("/proc/loadavg").read().strip()
    for pin, reps in plan:
        for k in range(reps):
            cmd = [str(bench), "--pin", str(pin), "--seed", str(SEED)] + (["--quick"] if quick else [])
            t = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                raise RuntimeError("axiom_bench failed: " + r.stderr[-2000:])
            doc = json.loads(r.stdout)
            doc["wall_s"] = time.time() - t
            doc["repeat"] = k
            runs.append(doc)
    load1 = open("/proc/loadavg").read().strip()
    return {"runs": runs, "loadavg_python_before": load0, "loadavg_python_after": load1,
            "caveat": "shared 4-vCPU cloud VM, no core isolation, other jobs running; NOT production/colocated numbers"}


def run(quick: bool, only: set[str] | None = None) -> list[dict]:
    """Run all experiments. ``only`` (optional) restricts to a subset of {"verification","loom","mutants","perf"}."""
    recs = []
    cfg = {"quick": quick, "flow": FLOW_LABEL}
    want = lambda k: only is None or k in only  # noqa: E731
    if want("verification"):
        recs.append(record_run("lob_engine_verification", {**cfg, "what": "cargo test + differential"}, verification(quick),
                               prov("Rust-vs-Python differential on Hawkes-driven simulated flow; cargo test counts")))
    if not (want("loom") or want("mutants")):
        loom_m = mut_m = None
    elif quick:
        loom_m = {"skipped": True, "models": {}, "all_ok": None}
        mut_m = {"skipped": True, "mutants": {}, "all_caught": None}
    else:
        loom_m = loom() if want("loom") else None
        mut_m = mutants() if want("mutants") else None
    if loom_m is not None:
        recs.append(record_run("lob_engine_loom", {**cfg, "what": "loom"}, loom_m, prov("loom model checking of queue models")))
    if mut_m is not None:
        recs.append(record_run("lob_engine_mutants", {**cfg, "what": "mutation check"}, mut_m, prov("deliberate bugs in feature-gated copies")))
    if want("perf"):
        recs.append(record_run("lob_engine_perf", {**cfg, "what": "perf"}, perf(quick),
                               prov("latency/throughput on a SHARED 4-vCPU VM; simulated flow; not production numbers")))
    return recs


if __name__ == "__main__":
    import sys

    for r in run("--quick" in sys.argv):
        print(r["name"], r["run_id"])
