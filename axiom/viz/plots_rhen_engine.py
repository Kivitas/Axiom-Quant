"""Figures for the rhen_engine module, built ONLY from the recorded runs ``rhen_engine_real`` / ``rhen_engine_synthetic``.

Every figure takes loaded records (see ``benchmarks/phase5_rhen_engine.py`` for the schema) and an output path."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

REAL = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r3_tail_risk_level", "r4_stance")
TITLES = {"r1_vol_high_next_20d": "R1 vol high 20d", "r2_drawdown_10pct_next_60d": "R2 drawdown 60d",
          "r3_tail_risk_level": "R3 tail level", "r4_stance": "R4 stance", "s1_regime": "S1 regime (synthetic)"}
KEY = {"r1_vol_high_next_20d": "auroc", "r2_drawdown_10pct_next_60d": "auroc", "r3_tail_risk_level": "auroc_ovr",
       "r4_stance": "auroc_ovr", "s1_regime": "accuracy"}
BASE_COL = {"majority": PALETTE["gray"], "logreg": PALETTE["blue"], "hgb": PALETTE["orange"], "knn": PALETTE["purple"],
            "rv21_logit": PALETTE["green"], "rvz_logit": PALETTE["teal"], "relative_logit": "#a0522d"}
RHEN_COL = PALETTE["red"]


def _tasks(real, syn):
    """[(task, record, split)] for the five test panels."""
    return [(t, real, "test") for t in REAL] + [("s1_regime", syn, "test")]


def _rhen_block(rec, task, rend="raw"):
    m = rec["metrics"]
    return (m["tasks"][task]["rhen"] if "tasks" in m else m["rhen"])[rend]


def _base_block(rec, task):
    m = rec["metrics"]
    return m["tasks"][task]["baselines"] if "tasks" in m else m["baselines"]


def learning_curves(real, syn, path):
    _style()
    items = [(t, real) for t in REAL] + [("s1_regime", syn)]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.6))
    for ax, (t, rec) in zip(axs.ravel()[:5], items, strict=True):
        blk = _rhen_block(rec, t)
        for i, cv in enumerate(blk["curves"]):
            st = [c["step"] for c in cv]
            ax.plot(st, [c["train_loss"] for c in cv], color=PALETTE["blue"], lw=1.1, alpha=0.8,
                    label="train loss (RHEN multi-task)" if i == 0 else None)
            ax.plot(st, [c["val_ll"] for c in cv], color=RHEN_COL, lw=1.1, ls="--", marker="o", ms=3, alpha=0.8,
                    label="val log-loss (selection subset)" if i == 0 else None)
        ax.set_title(TITLES[t])
        ax.set_xlabel("optimiser step")
    toy = syn["metrics"]["sanity"]
    ax = axs.ravel()[5]
    st = [c["step"] for c in toy["curve"]]
    ax.plot(st, [c["train_loss"] for c in toy["curve"]], color=PALETTE["blue"], marker="o", ms=3, label="train loss")
    ax.plot(st, [c["val_ll"] for c in toy["curve"]], color=RHEN_COL, ls="--", marker="o", ms=3, label="val log-loss")
    ax.set_title(f"Toy sanity (x>0), test acc {toy['test_accuracy']:.2f}")
    ax.set_xlabel("optimiser step")
    axs[0, 0].legend(fontsize=7)
    axs[0, 0].set_ylabel("loss")
    fig.suptitle("Learning curves: thin budget, one line per seed (S1 and toy panels are SIMULATED data; the others real)", fontsize=10, y=0.995)
    _save(fig, real, path)


def _val(d):
    return None if d is None else d.get("value", d.get("mean"))


def comparison(real, syn, path):
    """Per task: log-loss (top) and AUROC / accuracy (bottom); RHEN seeds (dots), mean +- sd, vs baselines with 95% CIs."""
    _style()
    items = _tasks(real, syn)
    fig, axs = plt.subplots(2, len(items), figsize=(3.2 * len(items), 7.2), squeeze=False)
    for j, (t, rec, split) in enumerate(items):
        blk = _rhen_block(rec, t)["splits"][split]["agg"]
        base = _base_block(rec, t)["models"]
        for i, met in enumerate(("log_loss", KEY[t])):
            ax = axs[i, j]
            names = list(base)
            ys = np.arange(len(names) + 1)
            for k, n in enumerate(names):
                d = base[n][split].get(met)
                if d and d.get("value") is not None:
                    lo = d["lo"] if d.get("lo") is not None else d["value"]
                    hi = d["hi"] if d.get("hi") is not None else d["value"]
                    ax.errorbar(d["value"], k, xerr=[[d["value"] - lo], [hi - d["value"]]], fmt="o", color=BASE_COL[n], ms=4,
                                capsize=2, lw=1)
            a = blk[met]
            ax.scatter(a["values"], np.full(len(a["values"]), len(names)), color=RHEN_COL, s=14, alpha=0.7, zorder=3)
            if a["mean"] is not None:
                ax.errorbar(a["mean"], len(names), xerr=a["sd"], fmt="D", color=RHEN_COL, ms=5, capsize=3, lw=1.5)
            ax.set_yticks(ys)
            ax.set_yticklabels(names + ["RHEN tiny"] if j == 0 else [], fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel(met.replace("_", " "))
            if i == 0:
                ax.set_title(TITLES[t], fontsize=9)
            if met.startswith("auroc"):
                ax.axvline(0.5, color=PALETTE["gray"], lw=0.7, ls=":")
    fig.suptitle("Test split: classical baselines (95% block-bootstrap CI) vs RHEN seeds (dots; diamond = mean +- sd over seeds)",
                 fontsize=9, y=0.995)
    _save(fig, real, path)


def reliability(real, syn, path):
    _style()
    items = _tasks(real, syn)
    fig, axs = plt.subplots(1, len(items), figsize=(3.2 * len(items), 3.6), squeeze=False)
    for ax, (t, rec, split) in zip(axs[0], items, strict=True):
        ax.plot([0, 1], [0, 1], color=PALETTE["ink"], lw=0.8, ls=":")
        for i, ps in enumerate(_rhen_block(rec, t)["splits"][split]["per_seed"]):
            tab = [r for r in ps["reliability"] if r.get("n", 0) > 0]
            ax.plot([r["confidence"] for r in tab], [r["accuracy"] for r in tab], color=RHEN_COL, marker="o", ms=3, lw=1, alpha=0.7,
                    label="RHEN (each seed)" if i == 0 else None)
        tab = [r for r in _base_block(rec, t)["models"]["logreg"][split]["reliability"] if r.get("n", 0) > 0]
        ax.plot([r["confidence"] for r in tab], [r["accuracy"] for r in tab], color=BASE_COL["logreg"], marker="s", ms=3, lw=1.2,
                label="logreg")
        ax.set_title(TITLES[t], fontsize=9)
        ax.set_xlabel("confidence" if t not in REAL[:2] else "predicted P(yes)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axs[0, 0].set_ylabel("observed frequency / accuracy")
    axs[0, 0].legend(fontsize=7)
    _save(fig, real, path)


def risk_coverage(real, syn, path):
    _style()
    items = _tasks(real, syn)
    fig, axs = plt.subplots(1, len(items), figsize=(3.4 * len(items), 3.8), squeeze=False)
    for ax, (t, rec, split) in zip(axs[0], items, strict=True):
        ab = rec["metrics"]["abstention_seed0"][split] if "abstention_seed0" in rec["metrics"] else \
            rec["metrics"]["tasks"][t]["abstention"][str(rec["config"]["seeds"][0])]
        spec = [("maxprob", "RHEN max-prob", RHEN_COL, "-"), ("neg_free_energy", "RHEN free energy", PALETTE["orange"], "-"),
                ("abs_rvz", "|vol z| gate (on RHEN answers)", PALETTE["green"], "--"),
                ("low_vol", "low-vol gate (on RHEN answers)", PALETTE["teal"], "--"),
                ("random", "random", PALETTE["gray"], ":")]
        for g, lab, c, ls in spec:
            if g in ab and "curve" in ab[g]:
                ax.plot(ab[g]["curve"]["coverage"], ab[g]["curve"]["risk"], color=c, ls=ls, lw=1.3, label=lab)
        gm = _base_block(rec, t)["gates"]["logreg"][split]["maxprob"]
        ax.plot(gm["curve"]["coverage"], gm["curve"]["risk"], color=BASE_COL["logreg"], lw=1.3, label="logreg max-prob")
        ax.set_title(TITLES[t], fontsize=9)
        ax.set_xlabel("coverage")
        ax.set_ylim(bottom=0)
    axs[0, 0].set_ylabel("0/1 risk of accepted RHEN answers")
    axs[0, 0].legend(fontsize=6)
    _save(fig, real, path)


def ood_detection(syn, path):
    _style()
    oo = syn["metrics"]["ood"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    r = oo[0]["roc"]
    for k, lab, c in (("free_energy", "free energy", PALETTE["orange"]), ("max_softmax", "1 - max softmax", PALETTE["blue"]),
                      ("hull", "hull distance (geometric gate)", PALETTE["purple"])):
        axs[0].plot(r[k]["fpr"], r[k]["tpr"], color=c, lw=1.5, label=lab)
    axs[0].plot([0, 1], [0, 1], color=PALETTE["gray"], ls=":")
    axs[0].set_xlabel("false positive rate (test flagged OOD)")
    axs[0].set_ylabel("true positive rate (test_ood flagged)")
    axs[0].set_title(f"OOD ROC, seed {oo[0]['seed']} (S1 test vs test_ood)")
    axs[0].legend(fontsize=8)
    names = [("auroc_free_energy", "free energy", PALETTE["orange"]), ("auroc_max_softmax", "1-max softmax", PALETTE["blue"]),
             ("auroc_hull", "hull dist.", PALETTE["purple"])]
    for k, (key, _lab, c) in enumerate(names):
        for i, d in enumerate(oo):
            x = k + 0.2 * (i - (len(oo) - 1) / 2)
            axs[1].errorbar(x, d[key]["value"], yerr=[[d[key]["value"] - d[key]["lo"]], [d[key]["hi"] - d[key]["value"]]],
                            fmt="o", color=c, ms=4, capsize=2, lw=1)
    axs[1].axhline(0.5, color=PALETTE["gray"], ls=":")
    axs[1].set_xticks(range(3))
    axs[1].set_xticklabels([n[1] for n in names])
    axs[1].set_ylabel("AUROC (95% block-bootstrap CI), one point per seed")
    axs[1].set_title("OOD detection AUROC by score and seed")
    _save(fig, syn, path)


def conformal(real, syn, path):
    """Empirical coverage with CI at alpha = 0.1 for split / adaptive conformal, per seed; RHEN vs logreg."""
    _style()
    items = [(t, real, "test") for t in REAL] + [("s1_regime", syn, "test"), ("s1_regime", syn, "test_ood")]
    fig, axs = plt.subplots(1, len(items), figsize=(2.9 * len(items), 3.9), squeeze=False)
    for ax, (t, rec, split) in zip(axs[0], items, strict=True):
        ps = _rhen_block(rec, t)["splits"][split]["per_seed"]
        for i, p in enumerate(ps):
            for k, key in enumerate(("split_ci", "adaptive_ci")):
                d = p["conformal"][key]["coverage"]
                x = k + 0.14 * (i - (len(ps) - 1) / 2)
                ax.errorbar(x, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="o", color=RHEN_COL, ms=4,
                            capsize=2, lw=1, label="RHEN seeds" if (i == 0 and k == 0) else None)
        b = _base_block(rec, t)["models"]["logreg"][split]["conformal"]
        for k, key in enumerate(("split_ci", "adaptive_ci")):
            d = b[key]["coverage"]
            ax.errorbar(k + 0.3, d["value"], yerr=[[d["value"] - d["lo"]], [d["hi"] - d["value"]]], fmt="s",
                        color=BASE_COL["logreg"], ms=4, capsize=2, lw=1, label="logreg" if k == 0 else None)
        ax.axhline(0.9, color=PALETTE["ink"], ls="--", lw=0.8)
        ax.set_xticks([0.1, 1.1])
        ax.set_xticklabels(["split", "adaptive"])
        ax.set_ylim(0.5, 1.02)
        ax.set_title(f"{TITLES[t]}{' OOD' if split == 'test_ood' else ''}", fontsize=8)
    axs[0, 0].set_ylabel("empirical coverage (nominal 0.90)")
    axs[0, 0].legend(fontsize=7, loc="lower left")
    _save(fig, real, path)


def latency(syn, real, path):
    _style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [(syn["metrics"]["latency"], "S1: 1 question per call"), (real["metrics"].get("joint_latency"), "R-joint: up to 4 questions per call")]
    for ax, (lat, ttl) in zip(axs, panels, strict=True):
        if lat is None:
            ax.axis("off")
            continue
        a = np.array(lat["batch1_seconds"]) * 1e3
        ax.hist(a, bins=20, color=PALETTE["blue"], alpha=0.85)
        ax.axvline(lat["batch1_median"] * 1e3, color=PALETTE["red"], lw=1.3,
                   label=f"median {lat['batch1_median'] * 1e3:.0f} ms, p95 {lat['batch1_p95'] * 1e3:.0f} ms")
        ax.axvline(lat["amortised_per_decision"] * 1e3, color=PALETTE["green"], ls="--", lw=1.3,
                   label=f"back-to-back {lat['amortised_per_decision'] * 1e3:.0f} ms/call")
        ax.set_xlabel("latency per decision call (ms), 2 CPU threads")
        ax.set_title(ttl, fontsize=9)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("count")
    _save(fig, syn, path)


def rendering(real, syn, path):
    _style()
    items = [("r1_vol_high_next_20d", real, "auroc"), ("r1_vol_high_next_20d", real, "log_loss"),
             ("s1_regime", syn, "accuracy"), ("s1_regime", syn, "log_loss")]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (t, rec, met) in zip(axs, items, strict=True):
        runs = (rec["metrics"]["tasks"][t]["rhen"] if "tasks" in rec["metrics"] else rec["metrics"]["rhen"])
        rends = [r for r in ("raw", "sig2", "bins", "qrank") if r in runs]
        for k, r in enumerate(rends):
            a = runs[r]["splits"]["test"]["agg"][met]
            ax.scatter(np.full(len(a["values"]), k), a["values"], color=RHEN_COL, s=18, alpha=0.7)
            ax.errorbar(k, a["mean"], yerr=a["sd"], fmt="D", color=RHEN_COL, capsize=3, ms=5)
        base = _base_block(rec, t)["models"]
        for n in ("logreg", "majority"):
            v = base[n]["test"][met]
            if v.get("value") is not None:
                ax.axhline(v["value"], color=BASE_COL[n], ls="--", lw=1.2, label=n)
        ax.set_xticks(range(len(rends)))
        ax.set_xticklabels(rends)
        ax.set_title(f"{TITLES[t]}: {met.replace('_', ' ')}", fontsize=9)
    axs[0].legend(fontsize=7)
    fig.suptitle("Numeric rendering of the state (raw digits, 2 significant digits, bucket words, quantile ranks): "
                 "mean +- sd over seeds", fontsize=9, y=0.995)
    _save(fig, real, path)


def joint(real, path):
    _style()
    j = real["metrics"]["joint"]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4))
    ts = list(REAL)
    for k, mode, c in ((0, "separate", PALETTE["blue"]), (1, "joint", RHEN_COL)):
        mu = [j["agg"][t][mode]["log_loss"]["mean"] for t in ts]
        sd = [j["agg"][t][mode]["log_loss"]["sd"] for t in ts]
        axs[0].bar(np.arange(len(ts)) + (k - 0.5) * 0.38, mu, 0.36, yerr=sd, color=c, capsize=3, label=f"{mode} (RHEN tiny)")
    axs[0].set_xticks(range(len(ts)))
    axs[0].set_xticklabels([TITLES[t] for t in ts], fontsize=7)
    axs[0].set_ylabel("test log-loss (mean +- sd over seeds)")
    axs[0].legend(fontsize=7)
    axs[0].set_title("Joint vs separate training, same steps", fontsize=9)
    c = j["consistency"]
    for k, (mode, col) in enumerate((("separate", PALETTE["blue"]), ("joint", RHEN_COL))):
        axs[1].scatter(np.full(len(c[mode]["values"]), k), c[mode]["values"], color=col, s=22)
        axs[1].errorbar(k, c[mode]["mean"], yerr=c[mode]["sd"], fmt="D", color=col, capsize=3)
    axs[1].set_xticks([0, 1])
    axs[1].set_xticklabels(["separate", "joint"])
    axs[1].set_ylabel("mean |P_r1(yes) - P_r3(level 4)|")
    axs[1].set_title(f"Self-consistency (labels agree {j['r1_vs_r3_level4_label_agreement']:.0%})", fontsize=9)
    _save(fig, real, path)


def scaleup_frontier(syn_up, path):
    _style()
    fr = [r for r in syn_up["metrics"]["frontier"] if "test_accuracy" in r]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(fr))
    for k, (key, lab, c) in enumerate((("majority_accuracy", "majority", PALETTE["gray"]),
                                       ("test_accuracy", "RHEN tiny", RHEN_COL),
                                       ("bayes_accuracy_expected", "Bayes optimal", PALETTE["green"]))):
        ax.bar(x + (k - 1) * 0.27, [r[key] for r in fr], 0.26, color=c, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([r["task"] for r in fr], fontsize=8)
    ax.set_ylabel("test accuracy")
    ax.set_title(f"Diagnostic frontier ({fr[0]['steps']} steps x batch {fr[0]['batch']}, 1 seed)", fontsize=10)
    ax.legend(fontsize=8)
    _save(fig, syn_up, path)


def scaleup_ladder(syn_up, real_up, path):
    _style()
    items = [("S1 regime (synthetic)", syn_up["metrics"]["s1"], syn_up), ("R1 vol high 20d", real_up["metrics"]["r1"], real_up)]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for j, (ttl, res, _rec) in enumerate(items):
        ax = axs[0, j]
        for p, c in zip(res["pilots"], (PALETTE["blue"], PALETTE["orange"]), strict=True):
            ax.plot([q["step"] for q in p["curve"]], [q["val_ll"] for q in p["curve"]], color=c, marker="o", ms=3, ls="--",
                    label=f"pilot lr {p['lr']:g}: val log-loss")
        if "long" in res:
            cv = res["long"]["curve"]
            ax.plot([q["step"] for q in cv], [q["train_loss"] for q in cv], color=PALETTE["blue"], label="long run: train loss")
            ax.plot([q["step"] for q in cv], [q["val_ll"] for q in cv], color=RHEN_COL, marker="o", ms=3,
                    label=f"long run lr {res['best_lr']:g}: val log-loss")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("optimiser step (batch 8)")
        ax.legend(fontsize=6)
        ax = axs[1, j]
        if "long" in res:
            names = ["majority", "logreg", "RHEN long"]
            vals = [res["baselines"]["majority"]["log_loss"]["value"], res["baselines"]["logreg"]["log_loss"]["value"],
                    res["long"]["metrics"]["test"]["log_loss"]]
            ax.bar(names, vals, color=[PALETTE["gray"], PALETTE["blue"], RHEN_COL])
            ax.set_ylabel("test log-loss (same rows)")
    _save(fig, real_up, path)
