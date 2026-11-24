"""Figures for the Arlo-head module, built ONLY from the recorded runs ``arlo_head_synthetic`` / ``arlo_head_real``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

TITLES = {"r1_vol_high_next_20d": "R1 vol high next 20d", "r2_drawdown_10pct_next_60d": "R2 drawdown >=10% in 60d",
          "r4_stance": "R4 stance", "s1_regime": "S1 regime (simulated)"}
ENC = {"B3_numeric": ("B3 numeric tokens", PALETTE["blue"]), "B2_bert_tiny": ("B2 tiny BERT (text)", PALETTE["orange"])}
BCOL = {"majority": PALETTE["gray"], "logreg": PALETTE["green"], "hgb": PALETTE["purple"], "knn": PALETTE["teal"],
        "rv21_logit": PALETTE["red"], "relative_logit": PALETTE["ink"]}
GCOL = {"maxprob": PALETTE["blue"], "abs_rvz": PALETTE["orange"], "low_vol": PALETTE["green"], "garch_agree": PALETTE["purple"],
        "random": PALETTE["gray"], "neg_energy": PALETTE["red"], "conformal_size": PALETTE["teal"]}


def key(task, enc, render, K=8, attn=True):
    return f"{task}|{enc}|{render}|K{K}|{'attn' if attn else 'indep'}"


def main_keys(task):
    return [(key(task, "B3_numeric", "tokens"), "B3_numeric"), (key(task, "B2_bert_tiny", "raw"), "B2_bert_tiny")]


def _metric(task):
    return "auroc" if task != "s1_regime" and task != "r4_stance" else "auroc_ovr"


def _panels(n, path, rec, plot, w=3.7, h=3.8):
    _style()
    fig, axs = plt.subplots(1, n, figsize=(w * n, h), squeeze=False)
    for i, ax in enumerate(axs[0]):
        plot(ax, i)
    _save(fig, rec, path)


def learning_curves(rec, path, tasks):
    """Train (dashed) and validation (solid) log-loss per epoch, all seeds, both encoders (head K=8, option attention)."""
    runs = rec["metrics"]["runs"]

    def plot(ax, i):
        t = tasks[i]
        for k, enc in main_keys(t):
            lab, c = ENC[enc]
            for j, s in enumerate(runs[k]["seeds"]):
                ax.plot(s["train_loss"], ls="--", color=c, lw=0.9, alpha=0.7)
                ax.plot(s["val_loss"], color=c, lw=1.3, label=lab if j == 0 else None)
                ax.plot(s["best_epoch"], s["val_loss"][s["best_epoch"]], "o", color=c, ms=3)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (dashed train, solid val; dot = early-stop epoch)")
        ax.set_title(TITLES[t], fontsize=9)
        ax.legend(fontsize=7)

    _panels(len(tasks), path, rec, plot)


def comparison(rec, path, tasks, split="test"):
    """Head (seed mean, sd bars, seeds as dots) vs recorded classical baselines (point + 95% block-bootstrap CI), 2 metrics."""
    runs, base = rec["metrics"]["runs"], rec["metrics"]["baselines"]
    _style()
    fig, axs = plt.subplots(2, len(tasks), figsize=(4.3 * len(tasks), 6.2), squeeze=False)
    for j, t in enumerate(tasks):
        for i, (met, lab) in enumerate(((_metric(t), "AUROC (higher better)"), ("log_loss", "log loss (lower better)"))):
            ax = axs[i][j]
            rows = []
            for m, v in base[t]["models"].items():
                d = v[split].get(met)
                if d and d.get("value") is not None and m in BCOL:
                    rows.append((m, d["value"], d.get("lo"), d.get("hi"), BCOL[m], None))
            for k, enc in main_keys(t):
                vals = [s["splits"][split]["calibrated"][met] for s in runs[k]["seeds"]]
                ci = runs[k]["seeds"][0]["splits"][split].get("ci", {}).get(met)
                rows.append((ENC[enc][0] + " (T-scaled)", float(np.mean(vals)), None if not ci else ci["lo"], None if not ci else ci["hi"],
                             ENC[enc][1], vals))
            for r, (_name, v, lo, hi, c, seeds) in enumerate(rows):
                if seeds is not None:
                    sd = float(np.std(seeds, ddof=1)) if len(seeds) > 1 else 0.0
                    ax.errorbar(v, r, xerr=sd, fmt="D", color=c, ms=5, capsize=3)
                    ax.plot(seeds, [r] * len(seeds), ".", color=c, alpha=0.5)
                    if lo is not None:
                        ax.plot([lo, hi], [r + 0.22] * 2, color=c, lw=1, alpha=0.5)
                else:
                    ax.plot(v, r, "o", color=c, ms=5)
                    if lo is not None:
                        ax.plot([lo, hi], [r, r], color=c, lw=1.4)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([r[0] for r in rows], fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel(lab)
            ax.set_title(f"{TITLES[t]} ({split})" if i == 0 else "", fontsize=9)
    _save(fig, rec, path)


def ablations(rec, path, tasks):
    """Paired test log-loss differences over seeds: positive = the full design (K=8 / option attention) is better."""
    ab = rec["metrics"]["ablations"]
    _style()
    rows = []
    for t in tasks:
        for nm, lab in (("slots_K1_vs_K8_B3", "K=1 minus K=8 (B3)"), ("option_attention_B3", "independent minus set-attention (B3)"),
                        ("slots_K1_vs_K8_B2", "K=1 minus K=8 (B2)"), ("option_attention_B2", "independent minus set-attention (B2)")):
            if nm in ab.get(t, {}):
                rows.append((f"{TITLES[t].split(' (')[0]}: {lab}", ab[t][nm]))
    fig, ax = plt.subplots(figsize=(8.2, 0.5 * len(rows) + 1.8))
    for r, (_lab, d) in enumerate(rows):
        c = PALETTE["green"] if d["holds"] else PALETTE["gray"]
        se = d["se"] or 0.0
        ax.errorbar(d["mean"], r, xerr=2 * se, fmt="s", color=c, capsize=3)
        ax.plot(d["per_seed"], [r] * len(d["per_seed"]), ".", color=c, alpha=0.5)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("test log-loss difference (ablation minus full), mean +/- 2 SE over seeds; dots = seeds; green = criterion met")
    ax.set_title("Ablations: slots K and option-set attention")
    _save(fig, rec, path)


def render_study(rec, path, task):
    """Numeric-rendering study for the text encoder (B2) vs the numeric-native B3, test split, seeds as dots."""
    runs, base = rec["metrics"]["runs"], rec["metrics"]["baselines"][task]
    met = "accuracy" if task == "s1_regime" else "auroc"
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.9))
    modes = [m for m in ("raw", "digits2", "bucket", "rank") if key(task, "B2_bert_tiny", m) in runs]
    names = [f"B2 {m}" for m in modes] + ["B3 tokens"]
    keys = [key(task, "B2_bert_tiny", m) for m in modes] + [key(task, "B3_numeric", "tokens")]
    for ax, (mt, lab) in zip(axs, ((met, met + " (higher better)"), ("log_loss", "log loss (lower better)")), strict=True):
        for i, k in enumerate(keys):
            v = [s["splits"]["test"]["calibrated"][mt] for s in runs[k]["seeds"]]
            c = PALETTE["blue"] if "B3" in names[i] else PALETTE["orange"]
            ax.bar(i, np.mean(v), color=c, alpha=0.6)
            ax.plot([i] * len(v), v, "k.", ms=4)
        ref = base["models"]["logreg"]["test"][mt]["value"]
        ax.axhline(ref, color=PALETTE["green"], lw=1.2, ls="--", label="logreg (recorded baseline)")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=8, rotation=20)
        ax.set_ylabel(lab)
        lo, hi = ax.get_ylim()
        vals = [s["splits"]["test"]["calibrated"][mt] for k in keys for s in runs[k]["seeds"]] + [ref]
        ax.set_ylim(min(vals) - 0.15 * (max(vals) - min(vals) + 1e-9), max(vals) + 0.1 * (max(vals) - min(vals) + 1e-9))
        ax.legend(fontsize=7)
    fig.suptitle(f"Numeric rendering for a text encoder: {TITLES[task]}", fontsize=10, fontweight="bold")
    _save(fig, rec, path)


def reliability(rec, path, tasks, split="test"):
    """Reliability of the temperature-scaled hybrid (seed 0): binary P(yes) vs yes-frequency, multiclass confidence vs accuracy."""
    runs = rec["metrics"]["runs"]

    def plot(ax, i):
        t = tasks[i]
        ax.plot([0, 1], [0, 1], color=PALETTE["ink"], lw=0.8, ls=":")
        for k, enc in main_keys(t):
            tab = runs[k]["seeds"][0]["splits"][split]["reliability"]
            pts = [(r["confidence"], r["accuracy"]) for r in tab if r["n"] >= 5]
            if pts:
                x, y = zip(*pts, strict=True)
                ax.plot(x, y, marker="o", ms=3, lw=1.1, color=ENC[enc][1], label=ENC[enc][0])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("predicted P(yes)" if t.startswith(("r1", "r2")) else "top-label confidence")
        ax.set_ylabel("observed frequency" if t.startswith(("r1", "r2")) else "accuracy")
        ax.set_title(f"{TITLES[t]} ({split})", fontsize=9)
        ax.legend(fontsize=7)

    _panels(len(tasks), path, rec, plot)


def risk_coverage(rec, path, tasks, split="test"):
    """Selective error vs coverage of the B3 hybrid (seed 0) under each gate; star = the hybrid's own ANSWER set."""
    runs = rec["metrics"]["runs"]

    def plot(ax, i):
        t = tasks[i]
        s = runs[key(t, "B3_numeric", "tokens")]["seeds"][0]["splits"][split]["abstention"]
        for g, v in s["gates"].items():
            c = v.get("curve")
            if c:
                ax.plot(c["coverage"], c["risk"], color=GCOL.get(g, PALETTE["ink"]), lw=1.3 if g != "random" else 0.8,
                        ls="-" if g != "random" else ":", label=f"{g} (AURC {v['aurc']:.3f})")
        h = s["hybrid"]
        if h["risk"] is not None:
            ax.plot(h["coverage"], h["risk"], "*", ms=12, color=PALETTE["red"], label=f"hybrid verdict (abstains {h['abstain_rate']:.0%})")
        ax.set_xlabel("coverage (fraction answered)")
        ax.set_ylabel("error among answered")
        ax.set_title(f"{TITLES[t]} ({split})", fontsize=9)
        ax.legend(fontsize=6)

    _panels(len(tasks), path, rec, plot, w=4.4)


def ood_roc(rec, path):
    """ROC of free energy vs max-softmax for detecting the S1 shift (test_ood positive), B3 and B2 seed 0, AUROC with CI."""
    runs = rec["metrics"]["runs"]
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
    for ax, (k, enc) in zip(axs, main_keys("s1_regime"), strict=True):
        o = runs[k]["seeds"][0]["ood"]
        for nm, c in (("energy", PALETTE["red"]), ("msp_calibrated", PALETTE["blue"])):
            r = o["roc"][nm]
            lo, hi = o["ci"][nm]
            ax.plot(r["fpr"], r["tpr"], color=c, lw=1.4, label=f"{nm.replace('_calibrated', '')}  AUROC {o['auroc'][nm]:.3f} [{lo:.3f}, {hi:.3f}]")
        ax.plot([0, 1], [0, 1], color=PALETTE["gray"], ls=":")
        ax.set_xlabel("false-positive rate (ID test flagged)")
        ax.set_ylabel("true-positive rate (OOD flagged)")
        ax.set_title(ENC[enc][0], fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    _save(fig, rec, path)


def conformal(rec, path, tasks, splits=("test",)):
    """Empirical coverage (target 0.90) of RHEN split and adaptive conformal sets, seed mean +/- sd, per encoder and split."""
    runs = rec["metrics"]["runs"]
    cols = [(t, s) for t in tasks for s in splits if s in runs[main_keys(t)[0][0]]["seeds"][0]["splits"]]
    _style()
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) * 1.4 + 2, 4.0))
    w = 0.18
    for ci, (t, s) in enumerate(cols):
        for ei, (k, enc) in enumerate(main_keys(t)):
            for ti, (typ, hatch) in enumerate((("split_coverage", ""), ("adaptive_coverage", "//"))):
                v = [x["splits"][s]["rhen"][typ] for x in runs[k]["seeds"]]
                xpos = ci + (ei * 2 + ti - 1.5) * w
                ax.bar(xpos, np.mean(v), w, color=ENC[enc][1], hatch=hatch, alpha=0.75, edgecolor="white")
                ax.plot([xpos] * len(v), v, "k.", ms=3)
    ax.axhline(0.9, color=PALETTE["ink"], ls="--", lw=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{TITLES[t].split(' (')[0]}\n{s}" for t, s in cols], fontsize=8)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("empirical coverage (target 0.90)")
    ax.set_title("RHEN conformal sets on the hybrid: solid = split, hatched = adaptive; blue B3, orange B2")
    _save(fig, rec, path)


def arlo02_latency(rec, path):
    """Measured per-decision CPU latency (ms): cached shared prefix vs prefix recomputed per option (ARLO-02), B2."""
    lat = rec["metrics"]["latency"]
    items = [(t, v["B2"]) for t, v in lat.items() if "naive_sequential_N_forwards" in v["B2"]]
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (_t, b) in enumerate(items):
        for j, (k, lab, c) in enumerate((("naive_sequential_N_forwards", "N forwards (original)", PALETTE["red"]),
                                         ("naive_batched_prefix_recomputed", "one batch, prefix recomputed", PALETTE["orange"]),
                                         ("shared_prefix_once", "prefix once + cached options (this port)", PALETTE["green"]))):
            ax.bar(i + (j - 1) * 0.26, b[k]["median_ms"], 0.26, color=c, label=lab if i == 0 else None)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([TITLES[t].split(" (")[0] for t, _ in items])
    ax.set_ylabel("median encoder latency per decision (ms)")
    ax.legend(fontsize=7)
    ax.set_title("ARLO-02: backbone cost per decision (tiny BERT, batch of 1, 2 threads)")
    _save(fig, rec, path)
