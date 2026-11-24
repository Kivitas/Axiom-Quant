"""Figures for the decision pipeline, built ONLY from the recorded runs ``decision_pipeline_*`` (see the benchmark)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

LAB = {"bh": "buy & hold", "tvt": "trailing-vol target", "tvt_abs": "trailing-vol + gate", "eng_r1": "engine vol-timing (r1)",
       "eng_r1_abs": "engine r1 + gate", "eng_r4": "engine stance (r4)", "eng_r4_abs": "engine r4 + gate", "combined": "combined (min)",
       "combined_abs": "combined + gate", "eng_r1_abs_fb50": "r1 + gate, fallback 50%", "eng_r4_abs_fb50": "r4 + gate, fallback 50%",
       "combined_abs_fb50": "combined + gate, fallback 50%"}
COL = {"bh": PALETTE["ink"], "tvt": PALETTE["blue"], "tvt_abs": PALETTE["teal"], "eng_r1": PALETTE["orange"], "eng_r1_abs": PALETTE["red"],
       "eng_r4": PALETTE["green"], "eng_r4_abs": PALETTE["purple"], "combined": PALETTE["gray"], "combined_abs": "#8c564b",
       "eng_r1_abs_fb50": "#e377c2", "eng_r4_abs_fb50": "#bcbd22", "combined_abs_fb50": "#17becf"}
GCOL = {"rvz_low": PALETTE["green"], "rvz_abs": PALETTE["orange"], "maxprob": PALETTE["blue"], "garch_agree": PALETTE["purple"],
        "conformal_size": PALETTE["teal"]}


def _nets(rec):
    tr = rec["metrics"]["trace"]
    idx = pd.to_datetime(tr["dates"])
    return idx, {k: np.asarray(v, float) for k, v in tr["net_5bps"].items()}


def _shade_episodes(ax, rec):
    for e in rec["metrics"]["episodes"]:
        ax.axvspan(pd.Timestamp(e["episode"]["peak"]), pd.Timestamp(e["episode"]["trough"]), color=PALETTE["grid"], alpha=0.5, lw=0)


def equity_curves(rec, path):
    _style()
    idx, nets = _nets(rec)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for k, n in nets.items():
        main = k in ("bh", "tvt", "eng_r1", "eng_r4", "combined", "combined_abs")
        ax.plot(idx, np.cumprod(1 + n), color=COL[k], lw=1.6 if k in ("bh", "tvt") else 1.0, alpha=1.0 if main else 0.55,
                label=LAB[k], ls="-" if main else "--")
    _shade_episodes(ax, rec)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (net of 5 bps costs, log scale)")
    ax.set_title("Paper-trading equity curves, real US market, test period (shaded: derived drawdown episodes)")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, rec, path)


def drawdowns(rec, path):
    _style()
    idx, nets = _nets(rec)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for k in ("bh", "tvt", "eng_r1", "eng_r4", "combined_abs"):
        w = np.cumprod(1 + nets[k])
        ax.plot(idx, (w / np.maximum.accumulate(w) - 1) * 100, color=COL[k], lw=1.2, label=LAB[k])
    _shade_episodes(ax, rec)
    ax.set_ylabel("drawdown (%)")
    ax.set_title("Drawdowns (net of 5 bps)")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def exposure(rec, path):
    _style()
    tr = rec["metrics"]["trace"]
    d = pd.to_datetime(tr["decision_dates"])
    fig, axs = plt.subplots(3, 1, figsize=(9.5, 7), sharex=True)
    for ax, k in zip(axs, ("eng_r1_abs", "eng_r4_abs", "combined_abs"), strict=True):
        w = np.asarray(tr["targets"][k], float)
        out = np.array(tr["outcome"][k])
        ax.step(d, w, where="post", color=COL[k], lw=1.0, label=f"{LAB[k]}: target exposure")
        ax.step(d, np.asarray(tr["targets"]["tvt"], float), where="post", color=COL["tvt"], lw=0.7, alpha=0.6, label="trailing-vol target")
        ab = out == "ABSTAIN"
        for i in np.where(ab)[0]:
            ax.axvspan(d[i], d[min(i + 1, len(d) - 1)], color=PALETTE["orange"], alpha=0.25, lw=0)
        ax.set_ylim(-0.05, 1.08)
        ax.set_ylabel("exposure")
        ax.set_title(f"{LAB[k]}  (orange: ABSTAIN, {ab.mean() * 100:.0f}% of decisions)", fontsize=9)
        ax.legend(fontsize=7, loc="center left", framealpha=0.9)
    _save(fig, rec, path)


def sharpe_ci(rec, path):
    _style()
    st = rec["metrics"]["strategies"]
    ks = list(st)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    y = np.arange(len(ks))[::-1]
    for i, k in enumerate(ks):
        s = st[k]
        axs[0].errorbar(s["sharpe"], y[i], xerr=[[s["sharpe"] - s["sharpe_boot_ci"][0]], [s["sharpe_boot_ci"][1] - s["sharpe"]]],
                        fmt="o", color=COL[k], capsize=2, ms=4)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([LAB[k] for k in ks], fontsize=7)
    axs[0].set_xlabel("net Sharpe (5 bps), 95% stationary-bootstrap CI")
    axs[0].axvline(st["bh"]["sharpe"], color=PALETTE["ink"], lw=0.6, ls=":")
    for ax, ref, ttl in ((axs[1], "vs_bh", "dSharpe vs buy & hold"), (axs[2], "vs_tvt", "dSharpe vs trailing-vol target")):
        for i, k in enumerate(ks):
            p = st[k][ref]
            if p is None:
                continue
            ax.errorbar(p["sharpe_diff"], y[i], xerr=[[p["sharpe_diff"] - p["ci"][0]], [p["ci"][1] - p["sharpe_diff"]]], fmt="o",
                        color=COL[k], capsize=2, ms=4)
        ax.axvline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.set_xlabel(ttl + " (95% CI)", fontsize=8)
    _save(fig, rec, path)


def abstention(rec, path):
    _style()
    m = rec["metrics"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for j, t in enumerate(("r1", "r4")):
        g = m[t]["gates"]
        ax = axs[0, j]
        for name, v in g.items():
            rc = v["risk_coverage_logloss"]
            ax.plot(rc["coverage"], rc["risk"], color=GCOL[name], lw=1.4 if v["is_task_gate"] else 0.9, label=name + (" *" if v["is_task_gate"] else ""))
        first = next(iter(g.values()))["risk_coverage_logloss"]
        ax.axhline(first["random_risk"], color=PALETTE["gray"], ls="--", lw=1, label="random gate (any size)")
        ax.set_xlabel("coverage (fraction answered)")
        ax.set_ylabel("mean log-loss of answered rows")
        ax.set_title(f"{t}: risk-coverage (test); * = gate chosen on val", fontsize=9)
        ax.legend(fontsize=7)
        ax = axs[1, j]
        names = list(g)
        x = np.arange(len(names))
        for off, key, lab, c in ((-0.18, "selection_effect", "answered-day utility minus all-day", PALETTE["blue"]),
                                 (0.18, "net_effect_after_idle_cost", "net of idle cost (fallback)", PALETTE["red"])):
            v = np.array([g[n][key]["value"] for n in names]) * 1e4
            lo = np.array([g[n][key]["lo"] for n in names]) * 1e4
            hi = np.array([g[n][key]["hi"] for n in names]) * 1e4
            ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="o", color=c, capsize=2, label=lab)
        ax.axhline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7, rotation=20)
        ax.set_ylabel("MV utility difference (x1e-4 per window)")
        ax.set_title(f"{t}: value of abstention (95% block-bootstrap CI)", fontsize=9)
        ax.legend(fontsize=7)
    _save(fig, rec, path)


def augmentation(rec, path):
    _style()
    runs = rec["metrics"]["runs"]
    groups = list(rec["metrics"]["groups"])
    engines = sorted({r["engine"] for r in runs})
    fig, axs = plt.subplots(len(engines), 3, figsize=(13, 3.6 * len(engines)), squeeze=False)
    for i, eng in enumerate(engines):
        for j, (met, ttl) in enumerate((("ece", "ECE (calibrated)"), ("coverage", "conformal coverage (target 0.90)"),
                                         ("log_loss", "log-loss (calibrated)"))):
            ax = axs[i, j]
            for c, (cond, col) in enumerate((("real_only", PALETTE["blue"]), ("real_plus_sim", PALETTE["orange"]))):
                vals = [[r["groups"][g][met] for r in runs if r["engine"] == eng and r["condition"] == cond] for g in groups]
                mu = np.array([np.mean(v) for v in vals])
                sd = np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals])
                ax.bar(np.arange(len(groups)) + (c - 0.5) * 0.36, mu, 0.34, yerr=sd, color=col, capsize=2,
                       label=("real train only" if cond == "real_only" else "real + SIMULATED train rows"))
                for k_, v in enumerate(vals):
                    ax.plot(np.full(len(v), k_ + (c - 0.5) * 0.36), v, "k.", ms=3)
            if met == "coverage":
                ax.axhline(0.9, color=PALETTE["ink"], ls="--", lw=0.8)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([("all" if g == "all" else "tail r3=4" if g.startswith("extreme") else "2020 to trough" if "trough" in g else "2020 to recov.") + f"\nn={rec['metrics']['groups'][g]}" for g in groups], fontsize=7)
            ax.set_title(f"{eng}: {ttl}", fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    _save(fig, rec, path)


def audit_overhead(rec, path):
    _style()
    m = rec["metrics"]
    ov = m["overhead_by_ledger_size"]
    ns = sorted(ov, key=int)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    x = [int(n) for n in ns]
    axs[0].plot(x, [ov[n]["stage_us_mean"] for n in ns], "o-", color=PALETTE["red"], label="stage (HMAC + Merkle append), mean")
    axs[0].plot(x, [ov[n]["stage_us_last_100_mean"] for n in ns], "s--", color=PALETTE["orange"], label="stage, last 100 appends")
    axs[0].plot(x, [ov[n]["verify_hmac_us"] for n in ns], "^-", color=PALETTE["blue"], label="verify HMAC")
    axs[0].axhline(m["pipeline_decision_us"]["median_us"], color=PALETTE["gray"], ls=":", label="pipeline decision (median)")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("ledger size (decisions)")
    axs[0].set_ylabel("microseconds per decision")
    axs[0].set_title("Audit overhead vs ledger size (measured)", fontsize=9)
    axs[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.01, 0.86), framealpha=0.95)
    axs[1].plot(x, [ov[n]["proof_generate_us_median"] for n in ns], "o-", color=PALETTE["green"], label="inclusion proof: generate")
    axs[1].plot(x, [ov[n]["proof_verify_us_median"] for n in ns], "s-", color=PALETTE["purple"], label="inclusion proof: verify")
    axs[1].set_xscale("log")
    axs[1].set_xlabel("ledger size (decisions)")
    axs[1].set_ylabel("microseconds (median)")
    axs[1].set_title("Merkle inclusion proofs", fontsize=9)
    axs[1].legend(fontsize=7)
    _save(fig, rec, path)
