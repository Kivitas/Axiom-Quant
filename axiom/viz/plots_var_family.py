"""Figures for the VAR-family module. Built ONLY from recorded benchmark JSON (no hand-typed numbers)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from axiom.viz.plots import PALETTE, _save, _style

C = {"chol": PALETTE["blue"], "bvar": PALETTE["green"], "sign": PALETTE["orange"], "lp": PALETTE["purple"], "truth": PALETTE["ink"],
     "wrong": PALETTE["red"], "ols": PALETTE["gray"]}
VAR_LABEL = {"lppi": "commodity PPI (100 log)", "lip": "industrial production (100 log)", "lcpi": "CPI (100 log)", "ffr": "Fed funds rate (pp)",
             "y10": "10Y yield (pp)", "unemp": "SE unemployment (%)", "rate": "SE 3M rate (pp)", "lsek": "SEK per USD (100 log)",
             "unrate": "unemployment (%)", "spread": "10Y - FFR spread (pp)"}


def _a(x):
    return np.array(x, float)


def _band(ax, h, lo, hi, color, label=None, alpha=0.18):
    ax.fill_between(h, _a(lo), _a(hi), color=color, alpha=alpha, lw=0, label=label)


def _irf_cols(ax_row, rec_m, names, show):
    h = np.arange(len(_a(rec_m["cholesky_ols"]["point"])))
    for ax, v in zip(ax_row, show):
        j = names.index(v)
        o, b, l, s = rec_m["cholesky_ols"], rec_m["cholesky_bvar"], rec_m["lp"], rec_m["sign"]
        _band(ax, h, _a(o["lo"])[:, j], _a(o["hi"])[:, j], C["chol"])
        ax.plot(h, _a(o["point"])[:, j], color=C["chol"], lw=1.6, label="Cholesky, OLS VAR (bootstrap 68%)")
        _band(ax, h, _a(b["lo"])[:, j], _a(b["hi"])[:, j], C["bvar"])
        ax.plot(h, _a(b["median"])[:, j], color=C["bvar"], lw=1.4, ls="--", label="Cholesky, BVAR (posterior 68%)")
        if s.get("n_accepted", 0) > 0:
            _band(ax, h, _a(s["lo"])[:, j], _a(s["hi"])[:, j], C["sign"])
            ax.plot(h, _a(s["median"])[:, j], color=C["sign"], lw=1.4, label="sign restrictions (posterior 68%, median)")
        _band(ax, h, _a(l["lo"])[:, j], _a(l["hi"])[:, j], C["lp"], alpha=0.12)
        ax.plot(h, _a(l["irf"])[:, j], color=C["lp"], lw=1.3, ls=":", label="local projection (HAC 68%)")
        ax.axhline(0, color=PALETTE["ink"], lw=0.7)
        ax.set_title(VAR_LABEL.get(v, v), fontsize=9)
        ax.set_xlabel("months after shock")


def monetary_irf_panel(rec, sample_key_variant: tuple[str, str], path):
    """IRFs to a 1-s.d. Fed funds shock: Cholesky (OLS+bootstrap, BVAR), sign restrictions, LP, side by side."""
    _style()
    variant = sample_key_variant[1]
    m = rec["metrics"][variant]
    names = m["names"]
    show = [v for v in ("lppi", "lip", "lcpi", "ffr", "y10") if v in names]
    n = len(show)
    fig = plt.figure(figsize=(3.3 * n, 4.3))
    gs = fig.add_gridspec(2, n, height_ratios=[0.2, 1])
    row = np.array([fig.add_subplot(gs[1, j]) for j in range(n)])
    _irf_cols(row, m, names, show)
    row[0].set_ylabel("response to +1 s.d. FFR shock")
    h, lab = row[-1].get_legend_handles_labels()
    lax = fig.add_subplot(gs[0, :])  # a dedicated strip for the legend, so it never overlaps panel titles
    lax.axis("off")
    title = (f"US monetary-policy shock ({variant}), {m['start']} to {m['end']} (n={m['n_obs']}); "
             f"1 s.d. = {m['ffr_shock_sd_pp']:.2f} pp")
    lax.legend(h, lab, loc="center", ncol=4, fontsize=7.5, title=title, title_fontsize=8)
    _save(fig, rec, path)


def price_puzzle_fig(recs: dict, variant: str, path):
    """CPI response to a tightening shock under each method for several samples (rows = samples)."""
    _style()
    keys = list(recs)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.6), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], keys):
        m = recs[k]["metrics"][variant]
        j = m["names"].index("lcpi")
        h = np.arange(len(_a(m["cholesky_ols"]["point"])))
        o, b, l, s = m["cholesky_ols"], m["cholesky_bvar"], m["lp"], m["sign"]
        _band(ax, h, _a(o["lo90"])[:, j], _a(o["hi90"])[:, j], C["chol"], alpha=0.10)
        _band(ax, h, _a(o["lo"])[:, j], _a(o["hi"])[:, j], C["chol"])
        ax.plot(h, _a(o["point"])[:, j], color=C["chol"], lw=1.6, label="Cholesky OLS (68% / 90% bootstrap)")
        ax.plot(h, _a(b["median"])[:, j], color=C["bvar"], lw=1.3, ls="--", label="Cholesky BVAR median")
        ax.plot(h, _a(l["irf"])[:, j], color=C["lp"], lw=1.3, ls=":", label="local projection")
        if s.get("n_accepted", 0) > 0:
            ax.plot(h, _a(s["median"])[:, j], color=C["sign"], lw=1.3, label="sign-restricted median")
        ax.axhline(0, color=PALETTE["ink"], lw=0.7)
        ax.axvspan(0, 5, color=PALETTE["grid"], alpha=0.35, lw=0)
        ax.set_title(f"{k}: {m['start'][:4]}-{m['end'][:4]}", fontsize=9)
        ax.set_xlabel("months after shock (grey: sign-restriction window)")
    axes[0, 0].set_ylabel("CPI response (100 log pts)")
    axes[0, 0].legend(fontsize=7, loc="lower right", title="CPI response to a +1 s.d. Fed funds shock", title_fontsize=7)
    _save(fig, rec=next(iter(recs.values())), path=path)


def fevd_bars(rec, variant: str, path):
    _style()
    m = rec["metrics"][variant]
    names = m["names"]
    hs = ["1", "12", "24", "48"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(names))
    w = 0.2
    for i, h in enumerate(hs):
        ax.bar(x + (i - 1.5) * w, 100 * _a(m["fevd_ffr_shock"][h]), w, label=f"h={h}")
    ax.set_xticks(x)
    ax.set_xticklabels([VAR_LABEL.get(v, v).split(" (")[0] for v in names], fontsize=8)
    ax.set_ylabel("% of forecast-error variance due to the FFR (Cholesky) shock")
    ax.legend(ncol=4)
    ax.set_title(f"FEVD share of the FFR shock ({m['start'][:4]}-{m['end'][:4]}, {variant}; ordering = column order)")
    _save(fig, rec, path)


def var_validation(rec, path):
    """Bootstrap-band coverage by horizon, nominal vs measured, two DGPs."""
    _style()
    cov = rec["metrics"]["bootstrap_coverage"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (k, c) in zip(axes, cov.items()):
        h = np.arange(len(c["cov90_by_horizon"]))
        ax.plot(h, c["cov90_by_horizon"], color=C["chol"], marker="o", ms=3, label="90% band")
        ax.plot(h, c["cov68_by_horizon"], color=C["sign"], marker="s", ms=3, label="68% band")
        ax.axhline(0.90, color=C["chol"], ls=":", lw=1)
        ax.axhline(0.68, color=C["sign"], ls=":", lw=1)
        se = np.sqrt(0.9 * 0.1 / c["n_rep"])
        ax.fill_between(h, 0.90 - 2 * se, 0.90 + 2 * se, color=C["chol"], alpha=0.12, lw=0)
        ax.set_title(f"{k}: T={c['T']}, largest root {c['largest_root']:.2f}, {c['n_rep']} reps", fontsize=9)
        ax.set_xlabel("horizon")
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel("pointwise coverage of the TRUE IRF (non-zero entries)")
    axes[0].legend(loc="lower left")
    _save(fig, rec, path)


def bvar_tightness(rec, path):
    _style()
    m = rec["metrics"]
    pp = m["prior_to_posterior"]
    lam = _a(pp["lambda_grid"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    ax.semilogx(lam, pp["maxabs_dist_to_random_walk"], color=C["bvar"], label="max |A - random walk|")
    ax.semilogx(lam, pp["maxabs_dist_to_ols"], color=C["ols"], label="max |A - OLS|")
    ax.set_xlabel("overall tightness lambda")
    ax.set_ylabel("distance of posterior-mean lags")
    ax.set_title("Prior to posterior: lambda -> 0 gives RW, lambda -> inf gives OLS", fontsize=9)
    ax.legend(fontsize=8)
    a2 = ax.twinx()
    a2.semilogx(lam, pp["log_marginal_likelihood"], color=C["sign"], ls="--")
    a2.set_ylabel("log marginal likelihood (dashed)")
    a2.grid(False)
    ax = axes[1]
    tc = m["tightness_curve"]
    if tc:
        ax.semilogx(_a(tc["lambda_grid"]), tc["mean_msfe_by_lambda"], color=C["bvar"], marker="o", ms=3, label="BVAR, OOS MSFE")
        ax.axhline(tc["msfe_ols_mean"], color=C["wrong"], ls="--", label="OLS VAR")
        ax.axhline(tc["msfe_bvar_ml_mean"], color=C["bvar"], ls=":", label="BVAR at ML lambda")
        ax.set_title(f"Simulated n={tc['n_vars']} systems: out-of-sample loss vs tightness", fontsize=9)
        ax.set_xlabel("lambda")
        ax.set_ylabel("mean one-step squared error (sum over variables)")
        ax.legend(fontsize=8)
    ax = axes[2]
    big = m["large_system_oos"]
    x = np.arange(len(big))
    ax.bar(x, [b["msfe_ratio_bvar_over_ols_mean"] for b in big], yerr=[b["msfe_ratio_se"] for b in big], color=C["bvar"], capsize=3)
    ax.axhline(1, color=PALETTE["ink"], lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"n={b['n_vars']}\nk={b['regressors_per_equation']}, T={b['T_train']}" for b in big], fontsize=8)
    ax.set_ylabel("MSFE ratio BVAR / OLS (<1: BVAR wins)")
    ax.set_title("Simulated large systems (mean +/- s.e. over systems)", fontsize=9)
    _save(fig, rec, path)


def svar_recovery(rec, path):
    """Cholesky right/wrong ordering, BQ, and the sign-restricted set against truth (simulated)."""
    _style()
    m = rec["metrics"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    ch = m["cholesky"]
    h = np.arange(len(_a(ch["true"])))
    for j, nm in enumerate(ch["var_names"]):
        ax = axes[0, j]
        ax.plot(h, _a(ch["true"])[:, j], color=C["truth"], lw=2, label="truth")
        _band(ax, h, _a(ch["lo_right"])[:, j], _a(ch["hi_right"])[:, j], C["chol"])
        ax.plot(h, _a(ch["mean_right"])[:, j], color=C["chol"], label="Cholesky, right order (mean, 68% MC)")
        _band(ax, h, _a(ch["lo_wrong"])[:, j], _a(ch["hi_wrong"])[:, j], C["wrong"])
        ax.plot(h, _a(ch["mean_wrong"])[:, j], color=C["wrong"], ls="--", label="Cholesky, reversed order")
        ax.axhline(0, color=PALETTE["ink"], lw=0.6)
        ax.set_title(f"policy shock -> {nm}", fontsize=9)
        ax.set_xlabel("horizon")
    axes[0, 0].legend(fontsize=7)
    bq = m["blanchard_quah"]
    hb = np.arange(len(_a(bq["true_irf"])))
    for k, (i, j, ttl) in enumerate([(0, 0, "BQ: supply shock -> output growth"), (0, 1, "BQ: demand shock -> output growth (LR = 0)")]):
        ax = axes[1, k]
        ax.plot(hb, np.cumsum(_a(bq["true_irf"])[:, i, j]), color=C["truth"], lw=2, label="truth (cumulated = output level)")
        _band(ax, hb, np.cumsum(_a(bq["lo_irf"])[:, i, j]), np.cumsum(_a(bq["hi_irf"])[:, i, j]), C["bvar"])
        ax.plot(hb, np.cumsum(_a(bq["mean_irf"])[:, i, j]), color=C["bvar"], label="BQ estimate (mean, 68% MC)")
        ax.axhline(0, color=PALETTE["ink"], lw=0.6)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("horizon")
    axes[1, 0].legend(fontsize=7)
    sg = m["sign"]
    last = sg["by_T"][-1]
    first = sg["by_T"][0]
    ax = axes[1, 2]
    hs = np.arange(len(_a(last["set_lo_monetary"])))
    j = 2  # policy rate response to the monetary shock
    ax.plot(hs, _a(sg["true"])[:, j, 2], color=C["truth"], lw=2, label="truth")
    for blk, col, al in ((first, C["sign"], 0.15), (last, C["sign"], 0.30)):
        ax.fill_between(hs, _a(blk["set_lo_monetary"])[:, j], _a(blk["set_hi_monetary"])[:, j], color=col, alpha=al, lw=0,
                        label=f"identified set, T={blk['T']}")
    ax.set_title("sign restrictions: set for the policy-rate response", fontsize=9)
    ax.set_xlabel("horizon")
    ax.legend(fontsize=7)
    _save(fig, rec, path)


def sign_diagnostics(rec, path):
    _style()
    sg = rec["metrics"]["sign"]["by_T"]
    Ts = [b["T"] for b in sg]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    ax = axes[0]
    ax.semilogx(Ts, [b["accept_rate_at_point_estimate"] for b in sg], marker="o", color=C["sign"], label="at OLS estimate")
    ax.semilogx(Ts, [b["accept_rate_posterior"] for b in sg], marker="s", color=C["bvar"], label="over posterior draws")
    ax.set_ylabel("rotation acceptance rate")
    ax.set_xlabel("sample size T")
    ax.set_title("RWZ acceptance rate", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[1]
    for v, nm in enumerate(rec["metrics"]["sign"]["var_names"]):
        ax.semilogx(Ts, [_a(b["set_width_monetary_by_var_h4"])[v] for b in sg], marker="o", label=f"{nm}, set width")
    ax.set_xlabel("sample size T")
    ax.set_ylabel("width (max - min) of the identified set, h=4")
    ax.set_title("Set width does NOT vanish as T grows", fontsize=9)
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.semilogx(Ts, [_a(b["posterior68_width_monetary_by_var_h4"])[2] for b in sg], marker="o", color=C["bvar"], label="posterior 68% width (rate)")
    ax.semilogx(Ts, [_a(b["set_width_monetary_by_var_h4"])[2] for b in sg], marker="s", color=C["sign"], label="identified-set width (rate)")
    ax.set_xlabel("sample size T")
    ax.set_title("sampling vs identification width (policy rate, h=4)", fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, rec, path)


def lp_vs_var(rec, path):
    _style()
    cases = rec["metrics"]["cases"]
    keys = list(cases)
    fig, axes = plt.subplots(len(keys), 3, figsize=(12, 2.9 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        c = cases[k]
        h = np.arange(len(_a(c["true"])))
        j = 1  # inflation response to the policy shock
        for col, (stat, ttl) in enumerate((("bias", "bias"), ("sd", "sampling s.d."), ("rmse", "RMSE"))):
            ax = axes[r, col]
            ax.plot(h, _a(c["var"][stat])[:, j], color=C["chol"], label="VAR (Cholesky)")
            ax.plot(h, _a(c["lp"][stat])[:, j], color=C["lp"], ls="--", label="local projection")
            if stat == "bias":
                ax.axhline(0, color=PALETTE["ink"], lw=0.6)
            ax.set_title(f"{k}: inflation response, {ttl}", fontsize=8.5)
            ax.set_xlabel("horizon")
        axes[r, 0].legend(fontsize=7)
    _save(fig, rec, path)


def lp_coverage(rec, path):
    _style()
    cases = rec["metrics"]["cases"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, c in cases.items():
        h = np.arange(len(_a(c["true"])))
        ax.plot(h, _a(c["lp_hac68_coverage"])[:, 1], label=k)
    ax.axhline(0.68, color=PALETTE["ink"], ls=":")
    ax.set_ylabel("coverage of true response (nominal 0.68)")
    ax.set_xlabel("horizon")
    ax.set_title("LP HAC band coverage, inflation response to the policy shock")
    ax.legend(fontsize=7)
    _save(fig, rec, path)


def fan_chart(rec, tag: str, path, conditional: bool = False):
    _style()
    m = rec["metrics"][tag]
    names = m["names"]
    panels = [("ffr", None), ("yoy", None), ("unrate", None), ("spread", None)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    H = m["H"]
    hist = _a(m["history_tail"])
    nh = hist.shape[0]
    th = np.arange(-nh + 1, 1)
    tf = np.arange(1, H + 1)
    real = _a(m["realized"])
    fan = _a(m["fan"])
    yfan = _a(m["yoy_fan"])
    cfan = _a(m["cond_policy_shocks"]["fan"]) if conditional else None
    cyfan = _a(m["cond_policy_shocks"]["yoy_fan"]) if conditional else None
    for ax, (key, _) in zip(axes, panels):
        if key == "yoy":
            lc = hist[:, names.index("lcpi")]
            yoy_h = np.full(nh, np.nan)
            yoy_h[12:] = lc[12:] - lc[:-12]
            ax.plot(th, yoy_h, color=C["truth"], lw=1.3)
            f, rl = yfan, _a(m["yoy_real"])
            ttl = "CPI inflation, yoy (%)"
            cf = cyfan
        else:
            j = names.index(key)
            ax.plot(th, hist[:, j], color=C["truth"], lw=1.3)
            f, rl, ttl = fan[:, :, j], real[:, j], VAR_LABEL.get(key, key)
            cf = cfan[:, :, j] if conditional else None
        ax.fill_between(tf, f[0], f[4], color=C["chol"], alpha=0.15, lw=0, label="5-95%")
        ax.fill_between(tf, f[1], f[3], color=C["chol"], alpha=0.30, lw=0, label="16-84%")
        ax.plot(tf, f[2], color=C["chol"], lw=1.4, label="median")
        if cf is not None:
            ax.fill_between(tf, cf[1], cf[3], color=C["sign"], alpha=0.30, lw=0, label="16-84%, policy path imposed")
            ax.plot(tf, cf[2], color=C["sign"], lw=1.4)
        ax.plot(tf, rl, color=C["wrong"], lw=1.6, marker="o", ms=2.5, label="realized (final vintage)")
        ax.axvline(0, color=PALETTE["gray"], lw=0.7)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel(f"months from origin {m['origin'][:7]}")
    axes[0].legend(fontsize=7, loc="best")
    _save(fig, rec, path)


def esg_calibration(rec, path):
    _style()
    m = rec["metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.5))
    h = np.arange(1, len(_a(m["coverage68_by_horizon_var"])) + 1)
    for ax, key, nom, col in ((axes[0], "coverage68_by_horizon_var", 0.68, C["sign"]), (axes[1], "coverage90_by_horizon_var", 0.90, C["chol"])):
        c = _a(m[key])
        for j, nm in enumerate(m["var_names"]):
            ax.plot(h, c[:, j], marker="o", ms=3, label=nm)
        ax.axhline(nom, color=PALETTE["ink"], ls=":")
        se = np.sqrt(nom * (1 - nom) / m["n_rep"])
        ax.fill_between(h, nom - 2 * se, nom + 2 * se, color=col, alpha=0.15, lw=0)
        ax.set_title(f"fan-chart coverage, nominal {nom:.0%} (band: +/-2 MC s.e.)", fontsize=9)
        ax.set_xlabel("horizon")
        ax.set_ylim(0.4, 1.0)
    axes[0].legend(fontsize=7)
    ax = axes[2]
    rel = [r for r in m["reliability"] if r["n"] > 0]
    ax.plot([0, 1], [0, 1], color=PALETTE["ink"], ls=":")
    ax.scatter([r["mean_pred"] for r in rel], [r["freq"] for r in rel], s=[10 + 2 * r["n"] for r in rel], color=C["bvar"])
    ax.set_xlabel("predicted event probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(f"event reliability (Brier {m['brier']:.3f} vs climatology {m['brier_climatology']:.3f})", fontsize=9)
    _save(fig, rec, path)


def forecast_oos(rec, path):
    _style()
    m = rec["metrics"]
    keys = list(m)
    fig, axes = plt.subplots(len(keys), 3, figsize=(13, 3.3 * len(keys)), squeeze=False)
    for r, k in enumerate(keys):
        d = m[k]
        names = d["names"]
        for c, h in enumerate(("1", "3", "12")):
            ax = axes[r, c]
            row = d["by_horizon"][h]
            x = np.arange(len(names))
            ax.bar(x - 0.2, _a(row["rmsfe"]["bvar"]) / _a(row["rmsfe"]["ols"]), 0.4, color=C["bvar"], label="BVAR / OLS VAR")
            ax.bar(x + 0.2, _a(row["rmsfe"]["bvar"]) / _a(row["rmsfe"]["rw"]), 0.4, color=C["sign"], label="BVAR / random walk")
            ax.axhline(1, color=PALETTE["ink"], lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(names, fontsize=7, rotation=30)
            ax.set_title(f"{k} ({len(names)} vars, {d['regressors_per_equation']} regressors/eq): h={h}, {d['first_origin'][:4]}-{d['last_origin'][:4]}", fontsize=8)
            ax.set_ylabel("RMSFE ratio (<1: BVAR better)")
        axes[r, 0].legend(fontsize=7)
    _save(fig, rec, path)


def sweden_irf(rec, path):
    _style()
    m = rec["metrics"]
    names = m["names"]
    show = ["unemp", "lcpi", "rate", "lsek"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    h = np.arange(len(_a(m["cholesky_ols"]["point"])))
    for ax, v in zip(axes, show):
        j = names.index(v)
        o, b, s, l = m["cholesky_ols"], m["cholesky_bvar"], m["sign"], m["lp"]
        _band(ax, h, _a(o["lo"])[:, j], _a(o["hi"])[:, j], C["chol"])
        ax.plot(h, _a(o["point"])[:, j], color=C["chol"], lw=1.6, label="Cholesky OLS (bootstrap 68%)")
        _band(ax, h, _a(b["lo"])[:, j], _a(b["hi"])[:, j], C["bvar"])
        ax.plot(h, _a(b["median"])[:, j], color=C["bvar"], ls="--", label="Cholesky BVAR (68%)")
        if s.get("n_accepted", 0) > 0:
            _band(ax, h, _a(s["lo"])[:, j], _a(s["hi"])[:, j], C["sign"])
            ax.plot(h, _a(s["median"])[:, j], color=C["sign"], label="sign restrictions (68%)")
        _band(ax, h, _a(l["lo"])[:, j], _a(l["hi"])[:, j], C["lp"], alpha=0.10)
        ax.plot(h, _a(l["irf"])[:, j], color=C["lp"], ls=":", label="local projection (HAC 68%)")
        ax.axhline(0, color=PALETTE["ink"], lw=0.7)
        ax.set_title(VAR_LABEL.get(v, v), fontsize=9)
        ax.set_xlabel("months after shock")
    axes[0].legend(fontsize=7, title=f"Sweden, +1 s.d. 3M rate shock, {m['start'][:7]} to {m['end'][:7]} (n={m['n_obs']})", title_fontsize=7)
    _save(fig, rec, path)


def vintage_fig(rec, path):
    _style()
    vs = [v for v in rec["metrics"]["vintages"] if "error" not in v]
    fig, axes = plt.subplots(len(vs), 3, figsize=(12, 3.0 * len(vs)), squeeze=False)
    for r, v in enumerate(vs):
        names = v["names"]
        h = np.arange(1, len(_a(v["forecast_change_as_published"])) + 1)
        for c, nm in enumerate(("lip", "lcpi", "unrate")):
            j = names.index(nm)
            ax = axes[r, c]
            ax.plot(h, _a(v["forecast_change_as_published"])[:, j], color=C["chol"], label="BVAR forecast, data as published")
            ax.plot(h, _a(v["forecast_change_revised_same_window"])[:, j], color=C["bvar"], ls="--", label="same window, revised data")
            ax.plot(h, _a(v["realized_change_latest_vintage"])[:, j], color=C["wrong"], marker="o", ms=2.5, label="realized (latest vintage)")
            ax.set_title(f"vintage {v['vintage']}: change in {VAR_LABEL.get(nm, nm)}", fontsize=8.5)
            ax.set_xlabel("months after last published observation")
        axes[r, 0].legend(fontsize=7)
    _save(fig, rec, path)
