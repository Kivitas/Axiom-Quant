"""Figures for the decide_data module, built ONLY from recorded benchmark JSON (records decide_data_real / _synthetic)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

COL = {"majority": PALETTE["gray"], "logreg": PALETTE["blue"], "hgb": PALETTE["orange"], "knn": PALETTE["purple"],
       "rv21_logit": PALETTE["green"], "rvz_logit": PALETTE["teal"], "relative_logit": PALETTE["red"]}
GCOL = {"maxprob": PALETTE["blue"], "abs_rvz": PALETTE["orange"], "low_vol": PALETTE["green"],
        "garch_agree": PALETTE["purple"], "random": PALETTE["gray"]}
TITLES = {"r1_vol_high_next_20d": "R1 vol high next 20d", "r2_drawdown_10pct_next_60d": "R2 drawdown >=10% in 60d",
          "r3_tail_risk_level": "R3 tail-risk level 0-4", "r4_stance": "R4 stance", "s1_regime": "S1 regime"}


def label_rates(rec, path):
    """Yearly label rates of the four real tasks (definitions in the legend)."""
    _style()
    y = rec["metrics"]["yearly_rate"]
    defs = {"r1_vol_high_next_20d": "R1 yes-rate (vol > past 80th pct)", "r2_drawdown_10pct_next_60d": "R2 yes-rate (10% drawdown)",
            "r3_tail_risk_level": "R3 share of levels 3-4", "r4_stance": "R4 share risk_off"}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for (t, d), c in zip(defs.items(), (PALETTE["blue"], PALETTE["red"], PALETTE["green"], PALETTE["orange"]), strict=True):
        ax.plot(y[t]["years"], y[t]["rate"], marker="o", ms=3, lw=1.3, color=c, label=d)
    for s in rec["config"]["split_first_days"]:
        ax.axvline(int(s[:4]) - 0.5, color=PALETTE["gray"], ls="--", lw=0.8)
    ax.text(2009.6, 1.02, "val starts", fontsize=7, color=PALETTE["gray"])
    ax.text(2016.6, 1.02, "test starts", fontsize=7, color=PALETTE["gray"])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("decision year")
    ax.set_ylabel("label rate in the year")
    ax.set_title("Label rates over time (real data, labels overlap and cluster in a few crises)")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.subplots_adjust(bottom=0.3)
    _save(fig, rec, path)


def _panels(items, path, rec, plot, height=3.8):
    _style()
    n = len(items)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, height), squeeze=False)
    for ax, it in zip(axs[0], items, strict=True):
        plot(ax, it)
    _save(fig, rec, path)


def reliability(rec, path, tasks_splits, models=("logreg", "hgb", "relative_logit")):
    """Reliability diagrams (binary: P(yes) vs yes frequency; multiclass: top-label confidence vs accuracy)."""
    root = rec["metrics"].get("tasks") or {"s1_regime": rec["metrics"]["task"]}

    def plot(ax, ts):
        t, s = ts
        ax.plot([0, 1], [0, 1], color=PALETTE["ink"], lw=0.8, ls=":")
        for m in models:
            tab = root[t]["models"][m][s]["reliability"]
            pts = [(r["confidence"], r["accuracy"], r["n"]) for r in tab if r["n"] >= 5]
            if pts:
                x, yv, nn = zip(*pts, strict=True)
                ax.plot(x, yv, marker="o", lw=1.1, ms=3 + 0 * np.mean(nn), color=COL[m], label=m)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted P(yes)" if root[t]["n_classes"] == 2 else "top-label confidence")
        ax.set_ylabel("observed frequency" if root[t]["n_classes"] == 2 else "accuracy")
        ax.set_title(f"{TITLES[t]} ({s})", fontsize=9)
        ax.legend(fontsize=7)

    _panels(tasks_splits, path, rec, plot)


def risk_coverage(rec, path, tasks_splits):
    """Selective-error vs coverage for each abstention gate (point estimate; AURC with CI in the legend)."""
    root = rec["metrics"].get("tasks") or {"s1_regime": rec["metrics"]["task"]}

    def plot(ax, ts):
        t, s = ts
        ab = root[t]["abstention"][s]
        for g in ("maxprob", "abs_rvz", "low_vol", "garch_agree", "random"):
            c = ab[g]["curve"]
            a = ab[g]["aurc"]
            ax.plot(c["coverage"], c["risk"], color=GCOL[g], lw=1.2,
                    label=f"{g} AURC {a['value']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]")
        ax.axhline(ab["overall_error"], color=PALETTE["ink"], ls=":", lw=0.8)
        ax.set_xlabel("coverage (share answered)")
        ax.set_ylabel(f"error of {root[t]['gate_model']}")
        ax.set_title(f"{TITLES[t]} ({s})", fontsize=9)
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    _panels(tasks_splits, path, rec, plot, height=5.2)


def baseline_forest(rec, path, tasks_splits, metric_for):
    """Forest plot: metric with 95% block-bootstrap CI for every baseline (one panel per task/split)."""
    root = rec["metrics"].get("tasks") or {"s1_regime": rec["metrics"]["task"]}
    _style()
    n = len(tasks_splits)
    fig, axs = plt.subplots(1, n, figsize=(3.8 * n, 3.6), squeeze=False)
    for ax, (t, s) in zip(axs[0], tasks_splits, strict=True):
        met = metric_for[t]
        ms = list(root[t]["models"])
        for i, m in enumerate(ms):
            d = root[t]["models"][m][s][met]
            ax.errorbar(d["value"], i, xerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", color=COL[m], capsize=2)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(ms, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(met)
        ax.set_title(f"{TITLES[t]} ({s})", fontsize=9)
    _save(fig, rec, path)
