"""Figures for the signature module, built only from recorded JSON runs."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style

MODEL_NAMES = ["GBM", "Heston", "rBergomi", "OU"]


def levy_area_illustration(rec, path):
    _style()
    m = rec["metrics"]["illustration"]
    p = np.array(m["path"])
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.6))
    ax.plot(p[:, 0], p[:, 1], "-o", color=PALETTE["blue"], ms=4, label="piecewise-linear path")
    ax.plot([p[-1, 0], p[0, 0]], [p[-1, 1], p[0, 1]], "--", color=PALETTE["gray"], label="chord closing the loop")
    ax.fill(p[:, 0], p[:, 1], color=PALETTE["orange"], alpha=0.25, label="enclosed area")
    ax.set_aspect("equal")
    ax.set_title("Level-2 antisymmetric part = signed (Levy) area")
    ax.text(
        0.02,
        0.02,
        f"0.5 (S^12 - S^21) = {m['levy_area']:.5f}\nshoelace area = {m['polygon_area_shoelace']:.5f}",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax.legend(fontsize=8, loc="upper right")
    _save(fig, rec, path)


def factorial_decay(rec, path):
    _style()
    m = rec["metrics"]["factorial_decay"]
    k = np.array(m["levels"])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.semilogy(k, m["mean_norm"], "o-", color=PALETTE["blue"], label="mean ||S_k|| (random-walk paths)")
    ax.semilogy(k, m["mean_bound"], "s--", color=PALETTE["orange"], label="mean L^k / k!  (bound)")
    ax.set_xlabel("signature level k")
    ax.set_ylabel("Euclidean norm of level k")
    ax.set_title(f"Factorial decay (max ratio norm/bound = {m['max_ratio_norm_over_bound']:.3f} <= 1)")
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def dim_runtime(rec, path):
    _style()
    m = rec["metrics"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for d, c in zip(
        ("d2", "d3", "d4", "d7"), (PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"])
    ):
        dm = m["dimensions"][d]
        ax[0].semilogy(dm["depth"], dm["sig_dim"], "o-", color=c, label=f"signature, {d}")
        ax[0].semilogy(dm["depth"], dm["logsig_dim"], "s:", color=c, label=f"log-sig (Lyndon), {d}")
    ax[0].set_xlabel("depth N")
    ax[0].set_ylabel("feature dimension")
    ax[0].set_title("Dimension vs depth")
    ax[0].legend(fontsize=6, ncol=2)
    rt = m["runtime"]
    ax[1].semilogy(rt["depth"], rt["ours_seconds"], "o-", color=PALETTE["blue"], label="this implementation")
    ax[1].semilogy(
        rt["depth"], rt["logsig_lyndon_seconds"], "s--", color=PALETTE["purple"], label="log-sig (Lyndon basis)"
    )
    if "iisignature_seconds" in rt:
        ax[1].semilogy(rt["depth"], rt["iisignature_seconds"], "^-", color=PALETTE["gray"], label="iisignature (C++)")
    ax[1].set_xlabel("depth N")
    ax[1].set_ylabel("seconds")
    ax[1].set_title(f"Runtime: {rt['batch']} paths, L={rt['length']}, d={rt['d']}")
    ax[1].legend(fontsize=7)
    rl = m["runtime_vs_length"]
    ax[2].loglog(rl["length"], rl["seconds"], "o-", color=PALETTE["blue"])
    ax[2].set_xlabel("path length L")
    ax[2].set_ylabel("seconds")
    ax[2].set_title(f"Runtime vs L (depth {rl['depth']}, d={rl['d']}, {rl['batch']} paths)")
    _save(fig, rec, path)


def synthetic_accuracy(rec, path):
    _style()
    m = rec["metrics"]
    res = m["results"]
    wins = m["windows"]
    fig, axes = plt.subplots(1, len(wins), figsize=(4.6 * len(wins), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, w in zip(axes, wins):
        for aug, c in (("time", PALETTE["blue"]), ("lead_lag", PALETTE["green"])):
            rr = sorted(
                [
                    r
                    for r in res
                    if r["window"] == w
                    and r["clf"] == "logreg"
                    and (r["features"].startswith(f"sig_{aug}_d") and "+" not in r["features"])
                ],
                key=lambda r: int(r["features"].split("_d")[-1]),
            )
            d = [int(r["features"].split("_d")[-1]) for r in rr]
            a = np.array([r["acc"] for r in rr])
            lo = np.array([r["ci"][0] for r in rr])
            hi = np.array([r["ci"][1] for r in rr])
            ax.errorbar(
                d,
                a,
                yerr=[a - lo, hi - a],
                fmt="o-",
                color=c,
                capsize=3,
                label=f"signature ({aug.replace('_', '-')}), logistic",
            )
            gr = sorted(
                [
                    r
                    for r in res
                    if r["window"] == w
                    and r["clf"] == "gbm"
                    and (r["features"].startswith(f"sig_{aug}_d") and "+" not in r["features"])
                ],
                key=lambda r: int(r["features"].split("_d")[-1]),
            )
            if gr:
                ax.plot(
                    [int(r["features"].split("_d")[-1]) for r in gr],
                    [r["acc"] for r in gr],
                    "x--",
                    color=c,
                    label=f"{aug.replace('_', '-')}, GBM",
                )
        for clf, ls in (("logreg", "-"), ("gbm", "--")):
            b = [r for r in res if r["window"] == w and r["clf"] == clf and r["features"] == "baseline_standard"][0]
            ax.axhline(
                b["acc"],
                color=PALETTE["red"],
                ls=ls,
                lw=1.2,
                label=f"baseline standard feats, {'logistic' if clf == 'logreg' else 'GBM'}",
            )
            ax.axhspan(*b["ci"], color=PALETTE["red"], alpha=0.07 if clf == "logreg" else 0.0)
        ax.axhline(0.25, color=PALETTE["gray"], lw=0.8, ls=":")
        ax.set_xlabel("signature depth")
        ax.set_title(f"window = {w} days")
        ax.set_xticks(m["depths"])
    axes[0].set_ylabel("4-class test accuracy")
    axes[len(axes) // 2].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    _save(fig, rec, path)


def scale_study(rec, path):
    _style()
    rows = rec["metrics"]["scale"]
    names = list(dict.fromkeys(r["features"] for r in rows))
    cs = sorted({r["c"] for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    w = 0.8 / len(names)
    cols = [PALETTE["blue"], PALETTE["teal"], PALETTE["red"], PALETTE["orange"]]
    for i, n in enumerate(names):
        a = [next(r for r in rows if r["features"] == n and r["c"] == c) for c in cs]
        ax.bar(
            np.arange(len(cs)) + i * w,
            [r["acc"] for r in a],
            w,
            color=cols[i % 4],
            label=n,
            yerr=[[r["acc"] - r["ci"][0] for r in a], [r["ci"][1] - r["acc"] for r in a]],
            capsize=2,
        )
    ax.set_xticks(np.arange(len(cs)) + 0.4 - w / 2)
    ax.set_xticklabels([f"test paths x{c:g}" for c in cs])
    ax.set_ylabel("4-class accuracy (train at x1)")
    ax.axhline(0.25, color=PALETTE["gray"], ls=":", lw=0.8)
    ax.set_title("Scale (amplitude) shift: train at x1, test at rescaled paths")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2)
    ax.set_ylim(0, 1.12)
    _save(fig, rec, path)


def confusion_grid(rec, path):
    _style()
    conf = rec["metrics"]["confusion"]
    names = list(conf)
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.9))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        c = np.array(conf[n], float)
        cn = c / c.sum(1, keepdims=True)
        ax.imshow(cn, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{cn[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cn[i, j] > 0.5 else PALETTE["ink"],
                )
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(MODEL_NAMES, fontsize=7, rotation=30)
        ax.set_yticklabels(MODEL_NAMES, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(n, fontsize=8)
    _save(fig, rec, path)


def real_auc(rec, path):
    _style()
    m = rec["metrics"]
    res = sorted(m["results"], key=lambda r: r["auc"])
    fig, ax = plt.subplots(figsize=(8.5, 0.28 * len(res) + 1.6))
    y = np.arange(len(res))
    auc = np.array([r["auc"] for r in res])
    lo = np.array([r["ci"][0] for r in res])
    hi = np.array([r["ci"][1] for r in res])
    col = [
        PALETTE["red"]
        if (r["features"].startswith("rv_only") or r["features"].startswith("rule"))
        else PALETTE["orange"]
        if r["features"].startswith("standard")
        else PALETTE["blue"]
        for r in res
    ]
    ax.hlines(y, lo, hi, color=col, lw=1.6)
    ax.scatter(auc, y, color=col, zorder=3, s=18)
    ax.set_yticks(y)
    ax.set_yticklabels([r["features"] for r in res], fontsize=6.5)
    ref = next(r["auc"] for r in res if r["features"] == "rv_only")
    ax.axvline(ref, color=PALETTE["red"], ls="--", lw=0.8)
    ax.axvline(0.5, color=PALETTE["gray"], ls=":", lw=0.8)
    ax.set_xlabel("out-of-sample AUC (95% moving-block bootstrap CI)")
    ax.set_title(
        "Real data: next-20d high-vol regime (red = trailing-vol baselines, orange = standard feats, blue = signatures)"
    )
    ax.title.set_fontsize(8.5)
    _save(fig, rec, path)


def real_auc_diff(rec, path):
    _style()
    m = rec["metrics"]
    res = [r for r in m["results"] if r["features"].startswith(("sig", "standard"))]
    res = sorted(res, key=lambda r: r["auc_minus_rv_only"])
    fig, ax = plt.subplots(figsize=(8.5, 0.26 * len(res) + 1.6))
    y = np.arange(len(res))
    d = np.array([r["auc_minus_rv_only"] for r in res])
    ax.hlines(y, [r["diff_ci"][0] for r in res], [r["diff_ci"][1] for r in res], color=PALETTE["blue"], lw=1.4)
    ax.scatter(d, y, color=PALETTE["blue"], s=16, zorder=3)
    ax.axvline(0, color=PALETTE["red"], lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r["features"] for r in res], fontsize=6.5)
    ax.set_xlabel("AUC minus AUC of rv_only (paired block bootstrap 95% CI)")
    ax.set_title("Does any feature set beat trailing realised volatility? (right of 0 = yes)")
    _save(fig, rec, path)


def real_confusion(rec, path):
    _style()
    conf = rec["metrics"]["confusion"]
    names = list(conf)
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.5))
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        c = np.array(conf[n], float)
        ax.imshow(c / c.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(c[i, j])}", ha="center", va="center", fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["calm", "high-vol"])
        ax.set_yticklabels(["calm", "high-vol"])
        ax.set_xlabel("predicted (top-prevalence threshold)")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(n, fontsize=8)
    _save(fig, rec, path)
