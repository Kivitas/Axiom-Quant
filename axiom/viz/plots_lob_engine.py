"""Figures for the LOB engine report. Every plotted number comes from the recorded runs (lob_engine_*).

All timings are from a shared 4-vCPU cloud VM (no core isolation); data are simulated order flow.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style

PATHS = [("limit_insert", "limit insert"), ("marketable_limit", "marketable limit"), ("cancel", "cancel"), ("replace", "replace (cancel/replace)")]
PCTS = [("p50", "p50"), ("p90", "p90"), ("p99", "p99"), ("p999", "p99.9"), ("p9999", "p99.99"), ("max", "max")]
COL = {"limit_insert": PALETTE["blue"], "marketable_limit": PALETTE["orange"], "cancel": PALETTE["green"],
       "replace": PALETTE["purple"], "spsc": PALETTE["teal"], "mpmc": PALETTE["blue"], "mutex": PALETTE["red"]}
QNAMES = [("spsc", "SPSC ring"), ("mpmc", "MPMC (Vyukov)"), ("mutex", "Mutex<VecDeque>")]


def pinned_runs(rec):
    return [r for r in rec["metrics"]["runs"] if r["meta"]["pinned"]["applied"]] or rec["metrics"]["runs"]


def _bins(h):
    b = np.array(h["bins"], dtype=float)
    return b[:, 0], b[:, 1] / h["count"]


def latency_histograms(rec, path):
    _style()
    runs = pinned_runs(rec)
    r0 = runs[0]["latency_ns"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for k, lab in PATHS:
        x, y = _bins(r0[k])
        ax[0].step(x, y, where="post", color=COL[k], label=lab, lw=1.6)
    ax[0].set(xscale="log", yscale="log", xlabel="latency per event (ns, log bins x1.25)", ylabel="fraction of events per bin",
              title="Per-event latency distribution (run 1, pinned)")
    ax[0].legend()
    w = 0.2
    for i, (k, lab) in enumerate(PATHS):
        med = [np.median([r["latency_ns"][k][p] for r in runs]) for p, _ in PCTS]
        lo = [min(r["latency_ns"][k][p] for r in runs) for p, _ in PCTS]
        hi = [max(r["latency_ns"][k][p] for r in runs) for p, _ in PCTS]
        xs = np.arange(len(PCTS)) + (i - 1.5) * w
        ax[1].bar(xs, med, w, color=COL[k], label=lab, yerr=[np.array(med) - lo, np.array(hi) - med], error_kw={"lw": 0.8, "capsize": 1.5})
    ax[1].set_xticks(range(len(PCTS)), [n for _, n in PCTS])
    ax[1].set(yscale="log", ylabel="ns (bar = median over repeats, whiskers = min..max)",
              title=f"Percentiles, {len(runs)} pinned repeats")
    n = r0["samples_per_path"]
    fig.suptitle(
        f"Engine latency by path ({n:,} samples/path, book ~{r0['book_orders_initial']:,} orders). Includes ~{runs[0]['clock']['empty_median_ns']} ns "
        "timer overhead; tails include VM scheduling noise", fontsize=9, y=0.995)
    _save(fig, rec, path)


def queue_comparison(rec, path):
    _style()
    runs = pinned_runs(rec)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    pc = [("p50", "p50"), ("p99", "p99"), ("p999", "p99.9"), ("p9999", "p99.99")]
    w = 0.26
    for i, (q, lab) in enumerate(QNAMES):
        med = [np.median([r["queues"][q]["paced"]["tick_to_trade_ns"][p] for r in runs]) for p, _ in pc]
        lo = [min(r["queues"][q]["paced"]["tick_to_trade_ns"][p] for r in runs) for p, _ in pc]
        hi = [max(r["queues"][q]["paced"]["tick_to_trade_ns"][p] for r in runs) for p, _ in pc]
        ax[0].bar(np.arange(len(pc)) + (i - 1) * w, med, w, color=COL[q], label=lab,
                  yerr=[np.array(med) - lo, np.array(hi) - med], error_kw={"lw": 0.8, "capsize": 1.5})
    ax[0].set_xticks(range(len(pc)), [n for _, n in pc])
    iv = runs[0]["queues"]["spsc"]["paced"]["interval_ns"]
    ax[0].set(yscale="log", ylabel="ns", title=f"Tick-to-trade (enqueue -> matched), paced {1e9 / iv:,.0f} msg/s")
    ax[0].legend()
    for q, lab in QNAMES:
        x, y = _bins(runs[0]["queues"][q]["paced"]["queue_latency_ns"])
        ax[1].step(x, y, where="post", color=COL[q], label=lab, lw=1.5)
    ax[1].set(xscale="log", yscale="log", xlabel="enqueue -> dequeue latency (ns)", ylabel="fraction per bin",
              title="Queue transit latency (paced)")
    ax[1].legend()
    xs = np.arange(len(QNAMES))
    for j, (key, off, lab) in enumerate([("saturated_queue_only", -0.18, "queue only"), ("saturated_with_engine", 0.18, "queue + matching")]):
        for i, (q, _) in enumerate(QNAMES):
            vals = [r["queues"][q][key]["msgs_per_s"] / 1e6 for r in runs]
            ax[2].bar(xs[i] + off, np.median(vals), 0.34, color=COL[q], alpha=1.0 if j == 0 else 0.55,
                      label=lab if i == 0 else None)
            ax[2].plot([xs[i] + off] * len(vals), vals, "k.", ms=4)
    ax[2].set_xticks(xs, [n for _, n in QNAMES])
    ax[2].set(ylabel="million messages / s", title="Saturated throughput (1 producer, 1 consumer; dots = repeats)")
    ax[2].legend()
    _save(fig, rec, path)


def simd_vs_scalar(rec, path):
    _style()
    runs = pinned_runs(rec)
    s = [r["simd"] for r in runs]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    gaps = [b["gap_words"] for b in s[0]["bitmap_scan"]]
    gx = np.array([max(g, 0.5) for g in gaps]) * 1.0

    def med(key, arr):
        return [np.median([r[arr][i][key] for r in s]) for i in range(len(s[0][arr]))]

    for key, lab, c, ls in [("first_scalar_ns", "scalar first_set", PALETTE["gray"], "-"), ("first_avx2_ns", "AVX2 first_set", PALETTE["blue"], "-"),
                            ("last_scalar_ns", "scalar last_set", PALETTE["gray"], "--"), ("last_avx2_ns", "AVX2 last_set", PALETTE["blue"], "--")]:
        ax[0].plot(gx, med(key, "bitmap_scan"), ls, marker="o", color=c, label=lab)
    ax[0].set(xscale="log", yscale="log", xlabel="empty 64-bit words before the hit (best-price gap / 64)", ylabel="ns per scan",
              title="Ladder bitmap scan")
    ax[0].legend(fontsize=8)
    n = [b["n"] for b in s[0]["notional_sum"]]
    ax[1].plot(n, med("scalar_ns_per_fill", "notional_sum"), "o-", color=PALETTE["gray"], label="scalar")
    ax[1].plot(n, med("avx2_ns_per_fill", "notional_sum"), "o-", color=PALETTE["blue"], label="AVX2")
    ax[1].set(xscale="log", xlabel="fills in batch", ylabel="ns per fill", title="VWAP numerator sum(price*qty), sum(qty)")
    ax[1].legend()
    labs, sc, av = [], [], []
    for key, lab in [("dense", "dense book\n(mid +-30 ticks)"), ("sparse", "sparse book\n(mid +-1900 ticks)")]:
        labs.append(lab)
        sc.append([r["throughput"][f"{key}_scalar_events_per_s"] / 1e6 for r in runs])
        av.append([r["throughput"][f"{key}_auto_events_per_s"] / 1e6 for r in runs])
    x = np.arange(2)
    for off, vals, c, lab in [(-0.18, sc, PALETTE["gray"], "scalar scans"), (0.18, av, PALETTE["blue"], "AVX2 scans")]:
        ax[2].bar(x + off, [np.median(v) for v in vals], 0.34, color=c, label=lab)
        for i, v in enumerate(vals):
            ax[2].plot([x[i] + off] * len(v), v, "k.", ms=4)
    ax[2].set_xticks(x, labs)
    ax[2].set(ylabel="million events / s (single thread)", title="End-to-end engine, scalar vs AVX2 scans")
    ax[2].set_ylim(0, 1.3 * max(max(v) for v in sc + av))
    ax[2].legend(loc="upper center", ncol=2)
    _save(fig, rec, path)


def throughput_variability(rec, path):
    _style()
    runs = rec["metrics"]["runs"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for j, (key, _lab) in enumerate([("dense_auto_events_per_s", "dense"), ("sparse_auto_events_per_s", "sparse")]):
        for i, r in enumerate(runs):
            pin = r["meta"]["pinned"]["applied"]
            ax[0].plot(j + (i - len(runs) / 2) * 0.06, r["throughput"][key] / 1e6, "o" if pin else "s",
                       color=PALETTE["blue"] if pin else PALETTE["orange"], label=("pinned" if pin else "unpinned") if j == 0 and i in (0, len(runs) - 1) else None)
    ax[0].set_xticks([0, 1], ["dense book", "sparse book"])
    ax[0].set(ylabel="million events / s", title="Single-thread throughput per repeat")
    h, l = ax[0].get_legend_handles_labels()
    d = dict(zip(l, h))
    ax[0].legend(d.values(), d.keys())
    for k, lab in PATHS:
        for i, r in enumerate(runs):
            pin = r["meta"]["pinned"]["applied"]
            ax[1].plot(i, r["latency_ns"][k]["p99"], "o" if pin else "s", color=COL[k], label=lab if i == 0 else None)
    ax[1].set_xticks(range(len(runs)), [f"{'P' if r['meta']['pinned']['applied'] else 'U'}{r['repeat'] + 1}" for r in runs])
    ax[1].set(ylabel="p99 latency (ns)", yscale="log", title="p99 per repeat (P = pinned, U = unpinned)")
    ax[1].legend(fontsize=8)
    for q, lab in QNAMES:
        for i, r in enumerate(runs):
            ax[2].plot(i, r["queues"][q]["paced"]["tick_to_trade_ns"]["p9999"], "o" if r["meta"]["pinned"]["applied"] else "s",
                       color=COL[q], label=lab if i == 0 else None)
    ax[2].set_xticks(range(len(runs)), [f"{'P' if r['meta']['pinned']['applied'] else 'U'}{r['repeat'] + 1}" for r in runs])
    ax[2].set(ylabel="tick-to-trade p99.99 (ns)", yscale="log", title="Tail tick-to-trade per repeat")
    ax[2].legend(fontsize=8)
    _save(fig, rec, path)


def verification_table(loom_rec, mut_rec, path):
    _style()
    lm = loom_rec["metrics"].get("models", {})
    mm = mut_rec["metrics"].get("mutants", {})
    rows = []
    for k, v in lm.items():
        exp = "must be rejected" if v["must_fail_in_loom"] else "must pass"
        res = "OK" if v["passed"] else "FAIL"
        rows.append([k.replace("loom_", ""), v["model"], exp, res, f"{v['loom_seconds']:.1f}s"])
    for k, v in mm.items():
        rows.append([k, v["description"], "must be caught",
                     "tests: " + ("caught" if v["caught_by_rust_tests"] else "MISSED") + " / differential: " + ("caught" if v["caught_by_differential"] else "MISSED"),
                     f"{len(v['rust_tests_failed'])} failing"])
    fig, ax = plt.subplots(figsize=(15, 0.42 * (len(rows) + 2) + 0.6))
    ax.axis("off")
    if not rows:
        ax.text(0.5, 0.5, "no loom/mutant records (quick run)", ha="center")
    else:
        t = ax.table(cellText=rows, colLabels=["model / mutant", "description", "expectation", "outcome", "time / detail"], loc="center",
                     cellLoc="left", colWidths=[0.19, 0.46, 0.1, 0.17, 0.08])
        t.auto_set_font_size(False)
        t.set_fontsize(7)
        t.scale(1, 1.5)
        for (r, c), cell in t.get_celld().items():
            if r == 0:
                cell.set_text_props(weight="bold")
            elif c == 3:
                txt = cell.get_text().get_text()
                cell.set_text_props(color=PALETTE["red"] if "FAIL" in txt or "MISSED" in txt else PALETTE["green"])
    ax.set_title("loom model checking and mutation check results", pad=4)
    _save(fig, loom_rec, path)
