"""Figures for the risk-gate module. Built ONLY from recorded benchmark JSON (p5rg_*)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

ORDER = ["ungated", "linear_caps", "caps+VaR", "caps+breaker(all-time HWM, freeze)", "caps+breaker(252d HWM, derisk 0.5)",
         "full(caps+VaR+breaker 252d)"]
COL = {"ungated": PALETTE["red"], "linear_caps": PALETTE["gray"], "caps+VaR": PALETTE["purple"],
       "caps+breaker(all-time HWM, freeze)": PALETTE["orange"], "caps+breaker(252d HWM, derisk 0.5)": PALETTE["teal"],
       "full(caps+VaR+breaker 252d)": PALETTE["blue"]}


def _x(rec):
    d = np.array(rec["metrics"]["dates"], dtype="datetime64[D]")
    return d.astype("datetime64[Y]").astype(int) + 1970 + (d - d.astype("datetime64[Y]")).astype(int) / 365.25


def exposure_drawdown(rec, path):
    """Gross exposure (block mean) and drawdown (block max) for ungated vs gated variants."""
    _style()
    m = rec["metrics"]
    x = _x(rec)
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
    for k in ("ungated", "caps+VaR", "full(caps+VaR+breaker 252d)"):
        s = m["series"][k]
        n = len(s["gross"])
        ax[0].plot(x[:n], np.array(s["gross"], float), lw=0.8, color=COL[k], label=k, alpha=0.9)
    for k in ("ungated", "linear_caps", "caps+VaR", "full(caps+VaR+breaker 252d)"):
        s = m["series"][k]
        n = len(s["dd"])
        ax[1].plot(x[:n], -np.array(s["dd"], float), lw=0.8, color=COL[k], alpha=0.9)
        if k == "linear_caps":
            ax[0].plot([], [], lw=0.8, color=COL[k], label=k + " (drawdown panel only)")
    ax[0].set_ylabel("gross exposure (x equity)")
    ax[0].set_title(f"Gross exposure and drawdown, gated vs ungated: {m['n_assets']} asset(s), {m['first_date']} to {m['last_date']}")
    ax[1].set_ylabel("drawdown (block max)")
    ax[1].set_xlabel("year")
    ax[0].set_ylim(-0.05, 4.2)
    ax[0].legend(loc="upper center", fontsize=7.5, ncol=2)
    _save(fig, rec, path)


def trigger_frequency(rec, path):
    """Fraction of decision days on which each rule fired, per gated variant."""
    _style()
    m = rec["metrics"]["strategies"]
    variants = [k for k in ORDER[1:] if k in m]
    rules = sorted({r for k in variants for r in m[k]["stats"]["rule_firing_frac"]})
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    w = 0.8 / max(len(variants), 1)
    for j, k in enumerate(variants):
        f = [m[k]["stats"]["rule_firing_frac"].get(r, 0.0) for r in rules]
        ax.bar(np.arange(len(rules)) + j * w, f, w, color=COL[k], label=k)
    ax.set_xticks(np.arange(len(rules)) + 0.4 - w / 2)
    ax.set_xticklabels(rules)
    ax.set_ylabel("fraction of decision days")
    ax.set_title("Gate trigger frequency by rule (rule status 'clipped' / 'active')")
    ax.legend(fontsize=7)
    _save(fig, rec, path)


def var_scale(rec, path):
    """VaR step: anchor scale beta and change scale alpha over time (block minimum)."""
    _style()
    m = rec["metrics"]
    s = m["series"]["full(caps+VaR+breaker 252d)"]
    x = _x(rec)[: len(s["alpha_min"])]
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 4.8), sharex=True)
    ax[0].plot(x, np.array(s["beta_min"], float), lw=0.7, color=PALETTE["purple"])
    ax[0].set_ylabel("beta (anchor scale)")
    ax[0].set_title("Post-trade VaR/ES step: scaling factors over time (block minimum; 1 = limit not binding)")
    ax[1].plot(x, np.array(s["alpha_min"], float), lw=0.7, color=PALETTE["teal"])
    ax[1].set_ylabel("alpha (kept share of change)")
    ax[1].set_xlabel("year")
    for a in ax:
        a.set_ylim(-0.03, 1.05)
    _save(fig, rec, path)


def adversarial(rec, path):
    """Simulated crash/gap stress: equity of ungated vs gated (clean and corrupted input stream) and gross exposure."""
    _style()
    m = rec["metrics"]
    s = m["series"]
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
    t = np.arange(len(s["equity_gated"])) * 5
    ax[0].plot(t, s["equity_ungated"], color=PALETTE["red"], lw=1.0, label="ungated")
    ax[0].plot(t, s["equity_gated"], color=PALETTE["blue"], lw=1.0, label="gated, clean input")
    ax[0].plot(t, s["equity_faulty"], color=PALETTE["orange"], lw=1.0, ls="--", label="gated, corrupted input stream")
    ax[0].axhline(m["equity_floor"], color=PALETTE["ink"], lw=0.8, ls=":", label=f"stated floor {m['equity_floor']}")
    for g in m["gaps"]:
        ax[0].axvline(int(g), color=PALETTE["gray"], lw=0.6)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("equity (block min, log)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("SIMULATED stress: crash gaps (grey lines) and injected NaN/inf/negative/bad-tick inputs")
    ax[1].plot(t, s["gross_ungated"], color=PALETTE["red"], lw=0.8, label="ungated gross")
    ax[1].plot(t, s["gross_gated"], color=PALETTE["blue"], lw=0.8, label="gated gross")
    ax[1].set_ylabel("gross exposure")
    ax[1].set_xlabel("day")
    ax[1].legend(fontsize=8)
    _save(fig, rec, path)


def mutation_table(rec, path):
    """Which deliberate bugs were caught by Z3 and by the hypothesis property tests."""
    _style()
    m = rec["metrics"]
    mu = m["mutants"]
    fig, ax = plt.subplots(figsize=(9.5, 0.9 + 0.5 * len(mu)))
    ax.axis("off")
    rows = []
    cols = []
    for x in mu:
        h = x["hypothesis"]
        rows.append([x["mutation"], "CAUGHT: " + ",".join(x["z3_properties_violated"]) if x["z3_caught"] else "MISSED",
                     f"{x['z3_seconds_to_first_ce']:.2f}s" if x["z3_caught"] else "-",
                     f"caught {h['n_caught']}/{h['n_seeds']} seeds (examples to catch: "
                     + ",".join(str(r["examples_run"]) if r["caught"] else "miss" for r in h["runs"]) + ")"])
        cols.append([("#cfe8d5" if x["z3_caught"] else "#f4c7c3")] * 3 + [("#cfe8d5" if h["n_caught"] == h["n_seeds"] else "#f4c7c3")])
    tb = ax.table(cellText=rows, colLabels=["mutant", "Z3 (n=3)", "Z3 time", "hypothesis"], cellColours=[[c[0], c[1], c[2], c[3]] for c in cols],
                  loc="center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.5)
    tb.auto_set_column_width(range(4))
    ax.set_title("Mutation testing of the linear core")
    _save(fig, rec, path)


def solver_scaling(rec, path):
    """Z3 solving time vs number of assets (log scale); 'unknown' (timeout) marked."""
    _style()
    sc = rec["metrics"]["scaling"]
    n = np.array([r["n"] for r in sc])
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.9))
    props = list(sc[0]["seconds"].keys())
    for p in props:
        ys = [r["seconds"][p] for r in sc]
        ax[0].plot(n, ys, marker="o", lw=1.0, label=p)
        unk = [i for i, r in enumerate(sc) if r["results"][p] == "unknown"]
        if unk:
            ax[0].scatter(n[unk], np.array(ys)[unk], marker="x", s=60, color=PALETTE["red"], zorder=5)
    ax[0].set_yscale("log")
    ax[0].set_xticks(n)
    ax[1].set_xticks(n)
    ax[0].set_xlabel("number of assets n")
    ax[0].set_ylabel("Z3 seconds per property")
    ax[0].set_title("Solver time vs n (red x = timeout, 'unknown')")
    ax[0].legend(fontsize=6.5, ncol=2)
    ax[1].plot(n, [r["model"]["dag_nodes"] for r in sc], marker="s", color=PALETTE["teal"])
    ax[1].set_xlabel("number of assets n")
    ax[1].set_ylabel("formula DAG nodes (all properties)")
    ax[1].set_title("Model size")
    _save(fig, rec, path)
