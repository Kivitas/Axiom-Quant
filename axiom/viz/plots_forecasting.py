"""Figures for the forecasting module. Built ONLY from recorded benchmark JSON (integrity rules R1, R4)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from axiom.forecasting import evaluation as E  # noqa: E402
from axiom.forecasting.baselines import LEVELS  # noqa: E402
from axiom.viz.plots import PALETTE, _save, _style  # noqa: E402

COLORS = {
    "timesfm": PALETTE["blue"],
    "naive_empq": PALETTE["gray"],
    "naive": "#a0a7ae",
    "drift": "#8c959f",
    "ar_aic": PALETTE["orange"],
    "ets": PALETTE["green"],
    "arima111": PALETTE["purple"],
    "arima101": PALETTE["purple"],
    "empirical_iid": PALETTE["teal"],
    "seasonal_naive": "#bf8700",
    "timesfm_cqr_interval": "#e5534b",
    "timesfm_cqr_level": PALETTE["red"],
    "timesfm_aci": "#9a3d7a",
}
LABELS = {
    "timesfm": "TimesFM 3.0 (zero-shot)",
    "naive_empq": "random walk, empirical quantiles",
    "naive": "random walk, Gaussian",
    "drift": "drift",
    "ar_aic": "AR(p), AIC",
    "ets": "ETS(A,Ad,N)",
    "arima111": "ARIMA(1,1,1)",
    "arima101": "ARIMA(1,0,1)",
    "empirical_iid": "empirical iid quantiles",
    "seasonal_naive": "seasonal naive",
    "timesfm_cqr_interval": "TimesFM + CQR (interval)",
    "timesfm_cqr_level": "TimesFM + CQR (per level)",
    "timesfm_aci": "TimesFM + ACI",
}
SERIES_ORDER = ["cpi_mm", "unrate", "vix", "dgs10_chg", "abs_mkt", "mkt_ret"]
SHORT = {
    "cpi_mm": "CPI m/m %", "unrate": "unemployment %", "vix": "VIX", "dgs10_chg": "10Y yield change",
    "abs_mkt": "|market return|", "mkt_ret": "market return",
}


def _order(recs):
    d = {r["config"]["series"]: r for r in recs}
    return [d[k] for k in SERIES_ORDER if k in d]


def _qy(rec, model, h):
    y = np.array(rec["metrics"]["y"][str(h)], float)
    q = np.array(rec["metrics"]["q"][model][str(h)], float)
    return y, q


def reliability_real(recs, rep, path, which: str = "first"):
    """Observed frequency of y <= q_tau minus tau, per quantile level (0 = calibrated)."""
    _style()
    recs = _order(recs)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    for ax, r in zip(axs.ravel(), recs):
        hz = r["config"]["horizons"]
        h = hz[0] if which == "first" else hz[-1]
        for m in ["timesfm", "naive_empq", "ar_aic", "empirical_iid", "timesfm_cqr_level"]:
            if m not in r["metrics"]["q"]:
                continue
            y, q = _qy(r, m, h)
            ok = np.isfinite(y)
            rel = E.quantile_reliability(y[ok], q[ok])
            ax.plot(LEVELS, rel - LEVELS, "o-", ms=3.5, lw=1.4, color=COLORS[m], label=LABELS[m])
        n = int(np.isfinite(np.array(r["metrics"]["y"][str(h)], float)).sum())
        band = 1.96 * np.sqrt(LEVELS * (1 - LEVELS) / n)
        ax.fill_between(LEVELS, -band, band, color=PALETTE["grid"], alpha=0.5, lw=0)
        ax.axhline(0, color=PALETTE["ink"], lw=0.8)
        ax.set_title(f"{SHORT[r['config']['series']]}, h={h} (n={n})", fontsize=10)
    for ax in axs[1]:
        ax.set_xlabel("quantile level tau")
    for ax in axs[:, 0]:
        ax.set_ylabel("P(y <= q_tau) - tau")
    axs[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle("Quantile reliability on real data (grey band: 95% binomial band, ignores serial dependence)", fontsize=11)
    _save(fig, rep, path)


def coverage_by_horizon(recs, rep, path):
    _style()
    recs = _order(recs)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, r in zip(axs.ravel(), recs):
        hz = r["config"]["horizons"]
        for m in ["timesfm", "naive_empq", "ar_aic", "empirical_iid", "timesfm_cqr_level", "timesfm_aci"]:
            src = r["metrics"]["scores"] if m in r["metrics"]["scores"] else r["metrics"]["conformal_scores"]
            if m not in src:
                continue
            c = [src[m][str(h)]["cov80"] for h in hz]
            ax.plot(hz, c, "o-", ms=4, lw=1.4, color=COLORS[m], label=LABELS[m])
        n = np.mean([r["metrics"]["scores"]["timesfm"][str(h)]["n"] for h in hz])
        ax.axhline(0.8, color=PALETTE["ink"], lw=0.8)
        ax.fill_between([min(hz), max(hz)], 0.8 - 1.96 * np.sqrt(0.16 / n), 0.8 + 1.96 * np.sqrt(0.16 / n),
                        color=PALETTE["grid"], alpha=0.5, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(hz, [str(h) for h in hz])
        ax.set_ylim(0.3, 1.0)
        ax.set_title(SHORT[r["config"]["series"]], fontsize=10)
        ax.set_xlabel("horizon h")
    for ax in axs[:, 0]:
        ax.set_ylabel("empirical coverage of the 80% interval")
    axs[0, 0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("80% interval coverage by horizon (nominal 0.8; band = 95% binomial, independence assumed)", fontsize=11)
    _save(fig, rep, path)


def tail_miscoverage_synthetic(recs, path):
    """True coverage of each model quantile (against the TRUE predictive law) and the tail mass beyond the naive
    Gaussian extrapolation of the deciles."""
    _style()
    fig, axs = plt.subplots(len(recs), 3, figsize=(12, 3.8 * len(recs)), squeeze=False)
    for i, r in enumerate(recs):
        T = r["metrics"]["truth"]
        hz = r["config"]["horizons"]
        for j, h in enumerate((hz[0], hz[-1])):
            ax = axs[i, j]
            for m, d in T.items():
                f = np.array(d[str(h)]["true_coverage_by_level"])
                se = np.array(d[str(h)]["true_coverage_by_level_se"])
                ax.errorbar(LEVELS + (0.004 * (list(T).index(m) - 2.5)), f - LEVELS, yerr=1.96 * se, fmt="o-", ms=3.5,
                            lw=1.2, color=COLORS.get(m, PALETTE["gray"]), label=LABELS.get(m, m), capsize=1.5)
            ax.axhline(0, color=PALETTE["ink"], lw=0.8)
            ax.set_title(f"{r['config']['process']}: h={h}", fontsize=10)
            ax.set_xlabel("quantile level tau")
            ax.set_ylabel("F_true(q_tau) - tau")
        ax = axs[i, 2]
        names = list(T)
        h = hz[0]
        for k, p in enumerate(("0.05", "0.01")):
            vals = [0.5 * (T[m][str(h)]["tail_extrapolation"][p]["lower_mass"]
                           + T[m][str(h)]["tail_extrapolation"][p]["upper_mass"]) for m in names]
            ax.bar(np.arange(len(names)) + 0.38 * k - 0.19, vals, 0.36, color=[COLORS.get(m, "gray") for m in names],
                   alpha=0.55 + 0.4 * k)
            ax.axhline(float(p), color=PALETTE["ink"], lw=0.8, ls="--")
        ax.set_xticks(np.arange(len(names)), [m.replace("_", "\n") for m in names], fontsize=7)
        ax.set_yscale("log")
        ax.set_title(f"true mass beyond extrapolated\n5% (light) / 1% (dark) tails, h={h}", fontsize=9)
        if i == 0:
            axs[0, 0].legend(fontsize=6.5)
    fig.suptitle("Synthetic known truth: how far are the model quantiles from the true law?", fontsize=11)
    _save(fig, recs[0], path)


def pit_hist_synthetic(recs, path, h=None):
    _style()
    fig, axs = plt.subplots(1, len(recs), figsize=(5.8 * len(recs), 3.8), squeeze=False)
    for ax, r in zip(axs[0], recs):
        hh = h or r["config"]["horizons"][-1]
        ms = ["timesfm", "naive_empq", "ar_aic"]
        for k, m in enumerate(ms):
            c = np.array(r["metrics"]["realized_scores"][m][str(hh)]["pit_counts"], float)
            ax.bar(np.arange(10) + 0.27 * (k - 1), c / c.sum(), 0.27, color=COLORS[m], label=LABELS[m])
        ax.axhline(0.1, color=PALETTE["ink"], lw=0.8, ls="--")
        ax.set_xticks(range(10), ["<q10"] + [f"q{i}-q{i+1}" for i in range(1, 9)] + [">q90"], rotation=60, fontsize=7)
        ax.set_ylabel("frequency of realised y")
        ax.set_title(f"{r['config']['process']}: PIT bins (nine deciles), h={hh}, n={int(sum(c))}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("PIT histogram from nine quantiles (each bin should hold 10%)", fontsize=11)
    _save(fig, recs[0], path)


def rolling_ratio(recs, rep, path, win: int = 12):
    _style()
    import datetime as dt

    recs = _order(recs)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, r in zip(axs.ravel(), recs):
        h = r["config"]["horizons"][len(r["config"]["horizons"]) // 2 - 1 if len(r["config"]["horizons"]) > 2 else 0]
        h = r["config"]["horizons"][1]
        d = [dt.date.fromisoformat(x) for x in r["config"]["scored_origin_dates"]]
        lt = np.array(r["metrics"]["loss"]["timesfm"][str(h)], float)
        for ref, col in (("naive_empq", PALETTE["gray"]), ("ar_aic", PALETTE["orange"])):
            lr = np.array(r["metrics"]["loss"][ref][str(h)], float)
            ok = np.isfinite(lt) & np.isfinite(lr)
            idx = np.where(ok)[0]
            w = min(win, max(3, len(idx) // 3))
            ratio = [np.mean(lt[idx[i - w : i]]) / np.mean(lr[idx[i - w : i]]) for i in range(w, len(idx) + 1)]
            ax.plot([d[i - 1] for i in range(w, len(idx) + 1)], ratio, color=col, lw=1.5, label=f"vs {LABELS[ref]}")
        ax.axhline(1, color=PALETTE["ink"], lw=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{SHORT[r['config']['series']]}, h={h} (rolling {w} origins)", fontsize=10)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel("pinball(TimesFM) / pinball(baseline)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Rolling pinball-loss ratio (below 1: TimesFM better)", fontsize=11)
    _save(fig, rep, path)


def fan_chart(recs, rep, path, keys=("cpi_mm", "unrate", "vix")):
    _style()
    import datetime as dt

    d = {r["config"]["series"]: r for r in recs}
    keys = [k for k in keys if k in d]
    fig, axs = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 3.9), squeeze=False)
    for ax, k in zip(axs[0], keys):
        f = d[k]["metrics"]["fan"]
        hd = [dt.date.fromisoformat(x) for x in f["hist_dates"]]
        fd = [dt.date.fromisoformat(x) for x in f["future_dates"]]
        q = np.array(f["q_timesfm"], float)
        ax.plot(hd, f["hist"], color=PALETTE["ink"], lw=1.2, label="history (as in last vintage / final)")
        for a, b, al in ((0, 8, 0.18), (1, 7, 0.25), (2, 6, 0.32), (3, 5, 0.4)):
            ax.fill_between(fd, q[:, a], q[:, b], color=PALETTE["blue"], alpha=al, lw=0)
        ax.plot(fd, q[:, 4], color=PALETTE["blue"], lw=1.6, label="TimesFM median")
        ax.plot(fd, f["future"], "o", ms=3.5, color=PALETTE["red"], label="realised")
        ax.set_title(f"{SHORT[k]}: origin {f['origin_date']}", fontsize=10)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Example TimesFM fan chart (bands: 20/40/60/80% central intervals from the nine deciles)", fontsize=11)
    _save(fig, rep, path)


def conformal_effect(recs, rep, path):
    _style()
    recs = _order(recs)
    variants = ["timesfm", "timesfm_cqr_interval", "timesfm_cqr_level", "timesfm_aci"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    x = np.arange(len(recs))
    for k, v in enumerate(variants):
        cov, tail = [], []
        for r in recs:
            src = r["metrics"]["scores"] if v == "timesfm" else r["metrics"]["conformal_scores"]
            hz = r["config"]["horizons"]
            cov.append(np.mean([src[v][str(h)]["cov80"] for h in hz]))
            tail.append(np.mean([0.5 * (abs(src[v][str(h)]["below10"] - 0.1) + abs(src[v][str(h)]["above90"] - 0.1))
                                 for h in hz]))
        axs[0].bar(x + 0.2 * (k - 1.5), cov, 0.19, color=COLORS[v], label=LABELS[v])
        axs[1].bar(x + 0.2 * (k - 1.5), tail, 0.19, color=COLORS[v])
    axs[0].axhline(0.8, color=PALETTE["ink"], lw=0.8, ls="--")
    axs[0].set_ylim(0.4, 1.0)
    axs[0].set_ylabel("80% coverage (mean over horizons)")
    axs[1].set_ylabel("mean |tail rate - 0.10|\n(below q10, above q90)")
    axs[1].set_xticks(x, [SHORT[r["config"]["series"]] for r in recs])
    axs[0].legend(fontsize=7, ncol=2, loc="lower left")
    fig.suptitle("Effect of conformal recalibration on TimesFM (expanding calibration, no look-ahead)", fontsize=11)
    _save(fig, rep, path)
