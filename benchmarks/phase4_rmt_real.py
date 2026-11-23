"""Phase 4 / random-matrix diagnostics on REAL daily return panels, validated first on simulated panels.

SYNTHETIC record (synthetic=True):
  rmtr_synthetic_validation - pure noise vs Marchenko-Pastur / Tracy-Widom edges; one-factor panel whose correlation steps
                              up at a known date (detection delay of lambda_1 / absorption ratio)
REAL-DATA records (synthetic=False; axiom.data only, pinned by SHA-256):
  rmtr_real_rolling     - rolling spectra (windows 63/250/500 days) on the 25 Fama-French portfolios (+ 48 industries summary)
  rmtr_real_crisis_25   - drawdown/NBER labels derived from data, event study, lead-lag with VIX/realised vol, AUC for
                          'a 10% drawdown is breached within 60 trading days', diversification in crises (25 portfolios)
  rmtr_real_crisis_48   - the same on the 48 industry portfolios (robustness; assets with complete data in each window)
  rmtr_real_portfolio   - rolling minimum-variance portfolios: sample / Ledoit-Wolf / clipping / 1/N, costs, DM tests

Leakage: all predictive features use data up to and including day t only; labels use the following 60 days. Logistic
models are refit with labels already fully realised at the refit date. Research, not investment advice.
Usage: PYTHONPATH=. python benchmarks/phase4_rmt_real.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred, french
from axiom.data.store import provenance_for
from axiom.rmt import core as C
from axiom.rmt import real as RR

HORIZON = 60
STEP = 5
PHASE = 4  # window end positions p with p % 5 == 4: common grid for all window lengths
WINDOWS = (63, 250, 500)
FEATS = ("share1", "ar", "mean_corr")
DS = ["french_25_Portfolios_5x5_Daily.zip", "french_48_Industry_Portfolios_daily.zip",
      "french_F-F_Research_Data_Factors_daily.zip", "fred_VIXCLS.csv", "fred_USREC.csv"]


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _r(x, nd=5):
    a = np.asarray(x, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), nd) for v in a]


def _d(idx) -> list[str]:
    return [str(pd.Timestamp(i).date()) for i in idx]


# =============================================================================================== SYNTHETIC
def synthetic_validation(quick: bool) -> dict:
    N = 25
    rng = np.random.default_rng(7)
    out: dict = {"N": N}
    # (1) pure noise vs MP / TW edges: independent windows
    reps = 150 if quick else 600
    noise = {}
    for label, df_t in (("gaussian", None), ("student_t4", 4)):
        for T in (250, 500):
            lam1, pooled = [], []
            for _ in range(reps):
                X = rng.standard_normal((T, N)) if df_t is None else rng.standard_t(df_t, (T, N))
                w = np.linalg.eigvalsh(C.sample_corr(X))
                lam1.append(w[-1])
                pooled.append(w)
            lam1, pooled = np.array(lam1), np.concatenate(pooled)
            q = N / T
            ks = stats.kstest(pooled, lambda x, q=q: C.mp_cdf(x, q))
            noise[f"{label}_T{T}"] = {
                "T": T, "q": q, "mp_edge": C.mp_edges(q)[1], "tw_edge": RR.tw_edge(N, T),
                "frac_lam1_above_mp": float((lam1 > C.mp_edges(q)[1]).mean()),
                "frac_lam1_above_tw": float((lam1 > RR.tw_edge(N, T)).mean()),
                "mean_lam1": float(lam1.mean()), "ks_stat_pooled_vs_mp": float(ks.statistic), "reps": reps}
    out["noise"] = noise
    # (2) one-factor step-up
    T, t0, rho0, rho1 = 3000, 1500, 0.15, 0.45
    reps = 6 if quick else 40
    res = {}
    example = {}
    for w in (63, 250, 500):
        dl = {c: [] for c in ("share1", "ar", "mean_corr")}
        for s in range(reps):
            X = RR.simulate_step_panel(T, N, rho0, rho1, t0, 100 + s)
            df = RR.rolling_rmt(X, w, STEP, phase=PHASE)
            for c in dl:
                dl[c].append(RR.detection_delay(df, t0, c)["delay"])
            if s == 0:
                example[str(w)] = {"end": df.index.tolist(), **{c: _r(df[c]) for c in ("share1", "ar", "mean_corr", "n_above_tw")}}
        res[str(w)] = {}
        for c, v in dl.items():
            ok = np.array([x for x in v if x is not None], float)
            res[str(w)][c] = {"n_detected": int(len(ok)), "n_reps": reps,
                              "median": float(np.median(ok)) if len(ok) else None,
                              "q25": float(np.percentile(ok, 25)) if len(ok) else None,
                              "q75": float(np.percentile(ok, 75)) if len(ok) else None}
    out["step"] = {"T": T, "t0": t0, "rho0": rho0, "rho1": rho1, "delays": res, "example": example,
                   "pop_share1": [(1 + (N - 1) * rho0) / N, (1 + (N - 1) * rho1) / N],
                   "pop_mean_corr": [rho0, rho1]}
    return record_run("rmtr_synthetic_validation", {"N": N, "quick": quick, "T": T, "reps": reps, "tw95": RR.TW95},
                      out, Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=7,
                                      note="Gaussian/t4 noise and one-factor step-up panels"))


# =============================================================================================== REAL DATA
def load_real(quick: bool) -> dict:
    P25 = french.daily_table("25_Portfolios_5x5_Daily")
    P48 = french.daily_table("48_Industry_Portfolios_daily")
    fac = french.daily_factors()
    vix = fred.series("VIXCLS")
    rec = fred.series("USREC")
    if quick:
        P25, P48 = P25.iloc[-6000:], P48.iloc[-6000:]
    idx = P25.index
    assert idx.equals(P48.index), "panels must share the calendar"
    fac = fac.reindex(idx)
    assert not fac[["Mkt-RF", "RF"]].isna().any().any()
    mkt = ((fac["Mkt-RF"] + fac["RF"]) / 100.0).to_numpy()
    return {"P25": P25, "P48": P48, "mkt": pd.Series(mkt, index=idx), "rf": fac["RF"] / 100.0,
            "vix": vix.reindex(idx, method="ffill", limit=5), "usrec": rec.reindex(idx, method="ffill")}


def _series_to_full(df: pd.DataFrame, T: int, col: str) -> np.ndarray:
    out = np.full(T, np.nan)
    out[df.index.to_numpy(int)] = df[col].to_numpy()
    return out


def real_rolling(D: dict, quick: bool) -> tuple[dict, dict]:
    """Rolling spectra for the 25 portfolios (stored in full) and 48 industries (returned for the crisis analysis)."""
    S25 = {w: RR.rolling_rmt(D["P25"].to_numpy(), w, STEP, phase=PHASE) for w in WINDOWS}
    S48 = {w: RR.rolling_rmt(D["P48"].to_numpy(), w, STEP, phase=PHASE) for w in WINDOWS}
    idx = D["P25"].index
    series = {}
    summ = {}
    for w, df in S25.items():
        series[str(w)] = {"end": df.index.tolist(), **{c: _r(df[c], 4) for c in RR.SERIES_KEYS}}
        summ[str(w)] = {c: {"mean": float(df[c].mean()), "median": float(df[c].median()), "min": float(df[c].min()),
                            "max": float(df[c].max())} for c in RR.SERIES_KEYS if c != "N"}
        summ[str(w)]["frac_windows_lam1_above_mp_edge"] = float((df["n_above_mp"] >= 1).mean())
        summ[str(w)]["frac_windows_lam1_above_tw_edge"] = float((df["n_above_tw"] >= 1).mean())
        summ[str(w)]["q"] = float(25 / w)
        summ[str(w)]["mp_edge"] = float(C.mp_edges(25 / w)[1])
        summ[str(w)]["tw_edge"] = float(RR.tw_edge(25, w))
        summ[str(w)]["n_windows"] = int(len(df))
    summ48 = {}
    for w, df in S48.items():
        summ48[str(w)] = {c: {"mean": float(df[c].mean()), "median": float(df[c].median()), "min": float(df[c].min()),
                              "max": float(df[c].max())} for c in ("share1", "ar", "mean_corr", "overlap", "N", "n_above_tw")}
        summ48[str(w)]["n_windows"] = int(len(df))
    out = {"calendar": _d(idx), "series": series, "summary": summ, "summary48": summ48,
           "note_dates": "series[w]['end'] are positions (last day of each window) into 'calendar'",
           "calendar_first_last": [str(idx[0].date()), str(idx[-1].date())], "N_25": 25,
           "n_nan_25": int(D["P25"].isna().sum().sum()), "frac_nan_48": float(D["P48"].isna().mean().mean())}
    return out, {"S25": S25, "S48": S48}


def _spectra(D: dict, S25: dict, episodes20: list[dict], quick: bool) -> dict:
    """Eigenvalues for a calm and for crisis windows (250 days), all selected from data."""
    A = D["P25"].to_numpy()
    idx = D["P25"].index
    df = S25[250]
    calm_end = int(df["mean_corr"].idxmin())
    ep = sorted(episodes20, key=lambda e: -e["depth"])
    sel = {"calm": calm_end}
    if ep:
        sel["deepest_drawdown_trough"] = ep[0]["trough"]
        latest = max(ep, key=lambda e: e["trough"])
        sel["latest_20pct_drawdown_trough"] = latest["trough"]
    out = {}
    for name, e in sel.items():
        e = int(max(e, 249))
        X = A[e - 249 : e + 1]
        m = ~np.isnan(X).any(0)
        s = RR.window_spectrum(X[:, m])
        out[name] = {"end_date": str(idx[e].date()), "N": s["N"], "T": 250, "w": _r(s["_w"], 5),
                     "mp_edge": float(C.mp_edges(s["N"] / 250)[1]), "tw_edge": RR.tw_edge(s["N"], 250),
                     "share1": s["share1"], "mean_corr": s["mean_corr"]}
    return out


def _on_grid(pos: np.ndarray) -> np.ndarray:
    return STEP * np.round((pos - PHASE) / STEP).astype(int) + PHASE


def crisis_analysis(D: dict, S: dict, which: str, quick: bool) -> dict:
    t0 = time.time()
    P = D[which]
    A = P.to_numpy()
    idx = P.index
    T = len(idx)
    mkt = D["mkt"].to_numpy()
    lw = np.cumsum(np.log1p(mkt))
    dd = RR.drawdown_series(lw)
    n_spec = 0
    ep = {th: RR.drawdown_episodes(lw, th) for th in (0.20, 0.10)}
    ep_out = {str(th): [{"peak": str(idx[e["peak"]].date()) if e["peak"] >= 0 else None,
                         "breach": str(idx[e["breach"]].date()), "trough": str(idx[e["trough"]].date()),
                         "end": str(idx[e["end"]].date()), "depth": e["depth"], "open": e["open"],
                         "days_peak_to_trough": e["trough"] - e["peak"]} for e in v] for th, v in ep.items()}
    ep = {th: [e for e in v if e["peak"] >= 0] for th, v in ep.items()}
    # features on the full calendar (NaN off-grid or when unavailable)
    F = {(c, w): _series_to_full(S[w], T, c) for w in WINDOWS for c in FEATS}
    s = pd.Series(mkt)
    rv = {w: (s.rolling(w).std(ddof=1) * np.sqrt(252)).to_numpy() for w in (21, 63, 250)}
    grid = np.arange(499, T, STEP)  # 499 % 5 == PHASE
    valid_h = grid[grid + HORIZON < T]
    out: dict = {"which": which, "n_days": T, "first": str(idx[0].date()), "last": str(idx[-1].date()),
                 "episodes": ep_out, "n_episodes": {str(th): len(v) for th, v in ep.items()}}

    # ---------------- (a) event study
    offs = list(range(-250, 251, 25))
    ev = {}
    for th in (0.20, 0.10):
        peaks = np.array([e["peak"] for e in ep[th]], int)
        for w in (63, 250):
            for c in FEATS:
                f = F[(c, w)]
                arr = np.full((len(peaks), len(offs)), np.nan)
                for i, p in enumerate(peaks):
                    for j, h in enumerate(offs):
                        q, p0 = p + h, p
                        if 0 <= q < T and 0 <= p0 < T:
                            a, b = _on_grid(np.array([q]))[0], _on_grid(np.array([p0]))[0]
                            if 0 <= a < T and 0 <= b < T:
                                arr[i, j] = f[a] - f[b]
                n_ok = np.isfinite(arr).sum(0)
                mu = np.nanmean(arr, 0) if len(peaks) else np.full(len(offs), np.nan)
                rng = np.random.default_rng(3)
                bs = []
                for _ in range(300 if not quick else 50):
                    ii = rng.integers(0, max(len(peaks), 1), max(len(peaks), 1))
                    with np.errstate(all="ignore"):
                        bs.append(np.nanmean(arr[ii], 0))
                bs = np.array(bs)
                lo, hi = np.nanpercentile(bs, [5, 95], axis=0) if len(peaks) else (mu, mu)
                # unconditional drift: all grid dates
                pl = []
                for h in offs:
                    g = grid[(grid + h >= 0) & (grid + h < T)]
                    d = f[_on_grid(g + h)] - f[g]
                    pl.append(np.nanmean(d))
                n_spec += 1
                ev[f"{th}|{w}|{c}"] = {"offsets": offs, "mean": _r(mu), "lo90": _r(lo), "hi90": _r(hi), "n": n_ok.tolist(),
                                       "unconditional_mean": _r(pl)}
    out["event_study"] = ev

    # ---------------- (b) lead-lag with VIX and realised vol
    ll = {}
    vix = np.log(D["vix"].to_numpy())
    lrv = np.log(rv[21])
    Lmax = 52
    for w in (63, 250):
        for c in FEATS:
            x_full = F[(c, w)]
            for tgt_name, y_full in (("logVIX", vix), ("log_rv21", lrv)):
                gx = grid[np.isfinite(x_full[grid]) & np.isfinite(y_full[grid])]
                if len(gx) < 200:
                    continue
                for kind in ("level", "diff"):
                    s_ = w // STEP
                    xs, ys = x_full[grid], y_full[grid]
                    if kind == "diff":
                        xs = xs - np.concatenate([np.full(s_, np.nan), xs[:-s_]])
                        ys = ys - np.concatenate([np.full(s_, np.nan), ys[:-s_]])
                    cc = []
                    for L in range(-Lmax, Lmax + 1):  # corr(x_t, y_{t+L}); L>0: feature leads
                        if L >= 0:
                            a, b = xs[: len(xs) - L], ys[L:]
                        else:
                            a, b = xs[-L:], ys[: len(ys) + L]
                        ok = np.isfinite(a) & np.isfinite(b)
                        cc.append(float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 else np.nan)
                    cc = np.array(cc)
                    n_eff = max(len(gx) * STEP / w, 2)
                    n_spec += 1
                    ll[f"{c}|{w}|{tgt_name}|{kind}"] = {
                        "lags_days": [L * STEP for L in range(-Lmax, Lmax + 1)], "corr": _r(cc, 4), "n_grid": int(len(gx)),
                        "approx_band_2se": float(2 / np.sqrt(n_eff)), "corr_lag0": float(cc[Lmax]),
                        "peak_lag_days": int((np.nanargmax(np.abs(cc)) - Lmax) * STEP), "peak_corr": float(cc[np.nanargmax(np.abs(cc))])}
    out["lead_lag"] = ll
    out["vix_first_grid_date"] = str(idx[grid[np.isfinite(vix[grid])][0]].date()) if np.isfinite(vix[grid]).any() else None

    # ---------------- (c) AUC for 'a 10% drawdown is breached in the next 60 days'
    breaches = [e["breach"] for e in ep[0.10]]
    y_full = np.full(T, -1)
    y_full[valid_h] = RR.forward_breach_label(T, breaches, valid_h, HORIZON)
    elig = np.zeros(T, bool)
    elig[valid_h] = dd[valid_h] > -0.10  # not already in a breached state
    names = {"rv21": rv[21], "rv63": rv[63], "rv250": rv[250]}
    for w in (63, 250):
        for c in FEATS:
            names[f"{c}_{w}"] = F[(c, w)]
    # expanding rank on the grid (strictly past + current)
    rank_full = {}
    for k, x in names.items():
        xg = x[grid]
        ok = np.isfinite(xg)
        r = np.full(len(grid), np.nan)
        if ok.sum() > 300:
            r[ok] = RR.expanding_rank(xg[ok], 200)
        full = np.full(T, np.nan)
        full[grid] = r
        rank_full[k] = full
    order = ["rv21", "rv63", "rv250"] + [f"{c}_{w}" for w in (63, 250) for c in FEATS]
    years = idx.year.to_numpy()
    periods = {"all_available": 0, "from_1950": 1950, "from_1990": 1990}
    nb = 100 if not quick else 20
    auc_out = {}
    base_mask = elig & np.all([np.isfinite(rank_full[k]) for k in order], axis=0)
    for pname, y0 in periods.items():
        m = base_mask & (years >= y0)
        yy = y_full[m]
        if yy.sum() < 5:
            continue
        for tag, src in (("expanding_rank", rank_full), ("raw", names)):
            sc = {k: src[k][m] for k in order}
            bb = RR.block_bootstrap_auc(yy, sc, 50, nb, 11)
            n_spec += len(order)
            auc_out[f"{pname}|{tag}"] = {"n": int(m.sum()), "n_pos": int(yy.sum()), "base_rate": float(yy.mean()),
                                         "start": str(idx[np.where(m)[0][0]].date()), "auc": bb}
    out["auc"] = auc_out

    # ROC data for a few scores (expanding rank, all-available period)
    m = base_mask
    roc = {}
    for k in ("rv21", "ar_250", "share1_250", "mean_corr_250", "mean_corr_63"):
        sc, yy = rank_full[k][m], y_full[m]
        thr = np.unique(np.quantile(sc, np.linspace(0, 1, 101)))
        tpr = [float(((sc >= t) & (yy == 1)).sum() / max((yy == 1).sum(), 1)) for t in thr]
        fpr = [float(((sc >= t) & (yy == 0)).sum() / max((yy == 0).sum(), 1)) for t in thr]
        roc[k] = {"fpr": fpr, "tpr": tpr}
    out["roc_all_available"] = roc

    # expanding-window logistic models (refit every 250 days with labels fully realised)
    feat_sets = {"rv21": ["rv21"], "rv21+ar_250": ["rv21", "ar_250"], "rv21+share1_250": ["rv21", "share1_250"],
                 "rv21+mean_corr_250": ["rv21", "mean_corr_250"],
                 "rv21+all_250": ["rv21", "ar_250", "share1_250", "mean_corr_250"]}
    gpos = np.where(base_mask)[0]
    preds = {k: np.full(T, np.nan) for k in feat_sets}
    refit_every = 250
    last_fit = -10**9
    models = {}
    for t in gpos:
        if t - last_fit >= refit_every or not models:
            tr = gpos[(gpos + HORIZON <= t)]
            if len(tr) < 150 or y_full[tr].sum() < 10:
                continue
            for k, cols in feat_sets.items():
                Xtr = np.column_stack([rank_full[c][tr] for c in cols])
                models[k] = LogisticRegression(C=1.0, max_iter=500).fit(Xtr, y_full[tr])
            last_fit = t
        if models:
            for k, cols in feat_sets.items():
                preds[k][t] = models[k].predict_proba(np.array([[rank_full[c][t] for c in cols]]))[0, 1]
    mm = base_mask & np.isfinite(preds["rv21"])
    lg = {}
    for pname, y0 in {"all_available": 0, "from_1990": 1990}.items():
        sel = mm & (years >= y0)
        if y_full[sel].sum() < 5:
            continue
        sc = {k: preds[k][sel] for k in feat_sets}
        bb = RR.block_bootstrap_auc(y_full[sel], sc, 50, nb, 13)
        n_spec += len(feat_sets)
        lg[pname] = {"n": int(sel.sum()), "n_pos": int(y_full[sel].sum()), "start": str(idx[np.where(sel)[0][0]].date()), "auc": bb}
    out["logistic"] = lg
    _t(f"{which}: event/leadlag/auc/logit done", t0)

    # ---------------- (d) diversification in crises
    div = {"episodes": []}
    for th in (0.20, 0.10):
        rows = []
        for e in ep[th]:
            a, b = e["peak"] + 1, e["trough"] + 1
            pre = (e["peak"] + 1 - (b - a), e["peak"] + 1)  # equal-length block immediately before the peak (same q)
            if b - a < 60 or pre[0] < 0:
                continue
            res = []
            for sl in (slice(*pre), slice(a, b)):
                X = A[sl]
                m_ = ~np.isnan(X).any(0)
                if m_.sum() >= len(X):
                    break
                res.append(RR.window_spectrum(X[:, m_]))
            if len(res) < 2:
                continue
            rows.append({"peak": str(idx[e["peak"]].date()), "trough": str(idx[e["trough"]].date()), "depth": e["depth"],
                         "len": b - a, "pre_mean_corr": res[0]["mean_corr"], "crisis_mean_corr": res[1]["mean_corr"],
                         "pre_share1": res[0]["share1"], "crisis_share1": res[1]["share1"],
                         "pre_ar": res[0]["ar"], "crisis_ar": res[1]["ar"],
                         "pre_div": res[0]["div_ratio"], "crisis_div": res[1]["div_ratio"]})
        d = {k: np.array([r[f"crisis_{k}"] - r[f"pre_{k}"] for r in rows]) for k in ("mean_corr", "share1", "ar", "div")}
        rng = np.random.default_rng(5)
        summ = {}
        for k, v in d.items():
            if len(v) == 0:
                continue
            bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            summ[k] = {"mean_change": float(v.mean()), "ci90": [float(x) for x in np.percentile(bs, [5, 95])],
                       "n_up" if k != "div" else "n_down": int((v > 0).sum() if k != "div" else (v < 0).sum()), "n": int(len(v))}
        div[str(th)] = {"rows": rows, "summary": summ}
    # state-based: windows (63d) ending while the market is in a >=20% drawdown vs calm (drawdown shallower than 5%)
    in20 = np.zeros(T, bool)
    for e in ep[0.20]:
        in20[e["breach"] : e["trough"] + 1] = True
    calm = dd > -0.05
    st = {}
    for w in (63, 250):
        for c in ("mean_corr", "share1", "ar", "div_ratio"):
            col = _series_to_full(S[w], T, c) if c != "div_ratio" else _series_to_full(S[w], T, "div_ratio")
            a, b = col[grid][in20[grid]], col[grid][calm[grid] & ~in20[grid]]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < 10:
                continue
            rng = np.random.default_rng(9)
            ds = []
            for _ in range(300 if not quick else 50):
                aa = a[RR.block_indices(len(a), 10, rng)]
                bb_ = b[RR.block_indices(len(b), 50, rng)]
                ds.append(aa.mean() - bb_.mean())
            st[f"{c}|{w}"] = {"crisis_mean": float(a.mean()), "calm_mean": float(b.mean()), "diff": float(a.mean() - b.mean()),
                              "diff_ci95": [float(x) for x in np.percentile(ds, [2.5, 97.5])], "n_crisis": int(len(a)), "n_calm": int(len(b))}
    div["state_based"] = st
    out["diversification"] = div

    # NBER
    rec = D["usrec"].to_numpy()
    nb_out = {}
    if np.isfinite(rec[grid]).any():
        isrec = rec[grid] > 0.5
        for w in (63, 250):
            for c in FEATS:
                col = F[(c, w)][grid]
                ok = np.isfinite(col) & np.isfinite(rec[grid])
                a, b = col[ok & isrec], col[ok & ~isrec]
                rng = np.random.default_rng(21)
                ds = []
                for _ in range(300 if not quick else 50):
                    ds.append(a[RR.block_indices(len(a), 25, rng)].mean() - b[RR.block_indices(len(b), 50, rng)].mean())
                nb_out[f"{c}|{w}"] = {"rec_mean": float(a.mean()), "exp_mean": float(b.mean()), "diff": float(a.mean() - b.mean()),
                                      "diff_ci95": [float(x) for x in np.percentile(ds, [2.5, 97.5])],
                                      "n_rec": int(len(a)), "n_exp": int(len(b))}
        n_spec += len(nb_out)
        # recession spells derived from the indicator
        r = np.nan_to_num(rec, nan=0.0) > 0.5
        starts = np.where(r & ~np.concatenate([[False], r[:-1]]))[0]
        out["nber_spells_in_sample"] = int(len(starts))
        ends = np.where(r & ~np.concatenate([r[1:], [False]]))[0]
        out["nber_spells"] = [[str(idx[a].date()), str(idx[b].date())] for a, b in zip(starts, ends)]
        out["nber_frac_days_recession"] = float(r.mean())
    out["nber"] = nb_out
    out["n_specifications"] = int(n_spec)
    out["config_notes"] = {"horizon_days": HORIZON, "grid_step_days": STEP, "windows": list(WINDOWS), "auc_block_grid_pts": 50,
                           "auc_boot": nb, "eligibility": "evaluation days with drawdown shallower than 10% (not yet breached)",
                           "label": "first -10% breach of the cumulative market return (Mkt-RF+RF) in (t, t+60]",
                           "rank_min_history_grid_pts": 200}
    return out


# =============================================================================================== PORTFOLIOS
def portfolio_test(D: dict, quick: bool) -> dict:
    t0 = time.time()
    out: dict = {}
    configs = [("P25", 500), ("P48", 500)] if quick else [("P25", 500), ("P25", 250), ("P48", 500), ("P48", 250)]
    rf = D["rf"]
    for which, window in configs:
        P = D[which]
        res = RR.minvar_backtest(P, window, 21)
        kinds = list(res.returns)
        oos = res.returns["ew"]
        n = len(oos)
        blocks = np.array_split(np.arange(n), 4)
        periods = {"full": np.arange(n)}
        for i, b in enumerate(blocks):
            periods[f"block{i + 1}"] = b
        per = {}
        pairs = [("sample", "ew"), ("lw", "sample"), ("clip", "sample"), ("clip", "lw"), ("lw", "ew"), ("clip", "ew")]
        for pn, ii in periods.items():
            dates = oos.index[ii]
            ent = {"start": str(dates[0].date()), "end": str(dates[-1].date()), "n": int(len(ii)), "est": {}, "dm": {}}
            for k in kinds:
                r = res.returns[k].iloc[ii]
                e = {"gross": RR.perf(r, rf)}
                for bps in (5, 10, 25):
                    e[f"net{bps}"] = RR.perf(RR.net_returns(res, k, bps).iloc[ii], rf)
                ent["est"][k] = e
            for a, b in pairs:
                ent["dm"][f"{a}_vs_{b}"] = RR.dm_test(res.returns[a].to_numpy()[ii], res.returns[b].to_numpy()[ii], 21)
            per[pn] = ent
        # calendar-year realised vol
        yr = oos.index.year
        ys = sorted(set(yr))
        yearly = {k: [float(res.returns[k][yr == y].std(ddof=1) * np.sqrt(252)) if (yr == y).sum() > 100 else None for y in ys]
                  for k in kinds}
        out[f"{which}_T{window}"] = {
            "panel": which, "window": window, "hold": 21, "n_oos_days": n, "n_rebalances": int(len(res.reb_dates)),
            "oos_start": str(oos.index[0].date()), "oos_end": str(oos.index[-1].date()),
            "turnover_per_rebalance": {k: float(res.turnover[k][1:].mean()) for k in kinds},
            "turnover_annual": {k: float(res.turnover[k][1:].mean() * 252 / 21) for k in kinds},
            "gross_leverage_mean": res.gross_leverage, "mean_assets": float(res.n_assets.mean()),
            "lw_mean_delta": res.lw_delta, "n_nan_hold_flat": res.n_nan_hold_flat, "periods": per, "years": [int(y) for y in ys], "yearly_vol": yearly,
            "n_dm_tests": int(len(pairs) * len(periods)), "dm_lags": 21}
        _t(f"portfolio {which} T={window}", t0)
    return out


# =============================================================================================== RUN
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = [synthetic_validation(quick)]
    _t("synthetic", t0)
    D = load_real(quick)
    ptime = provenance_for
    roll, S = real_rolling(D, quick)
    _t("rolling", t0)
    # episodes for spectra
    lw = np.cumsum(np.log1p(D["mkt"].to_numpy()))
    ep20 = [e for e in RR.drawdown_episodes(lw, 0.20) if e["peak"] >= 0]
    roll["spectra"] = _spectra(D, S["S25"], ep20, quick)
    cfg = {"quick": quick, "windows": list(WINDOWS), "step": STEP, "assets": "25 portfolios (complete except where NaN)",
           "sample": [str(D["P25"].index[0].date()), str(D["P25"].index[-1].date())],
           "tw95": RR.TW95, "edge": "MP upper edge (1+sqrt(N/T))^2 and TW95 finite-size edge",
           "leakage": "descriptive statistics only; no forecasting in this record"}
    recs.append(record_run("rmtr_real_rolling", cfg, roll, ptime(DS[:1] + DS[2:3], "rolling RMT on real daily returns")))
    for which, key in (("P25", "S25"), ("P48", "S48")):
        met = crisis_analysis(D, S[key], which, quick)
        c2 = {"quick": quick, "panel": which, "horizon": HORIZON, "windows": list(WINDOWS), "step": STEP,
              "sample": [met["first"], met["last"]],
              "leakage": "features use data through day t; label uses the next 60 days; ranks and logistic fits use only the past "
                         "(logistic refit with labels fully realised); NBER dates are final-vintage and were announced with a lag "
                         "(descriptive comparison only, not a predictor); VIX is available from 1990"}
        ds = [DS[0] if which == "P25" else DS[1], DS[2], DS[3], DS[4]]
        recs.append(record_run(f"rmtr_real_crisis_{25 if which == 'P25' else 48}", c2, met, ptime(ds, "drawdown/NBER/VIX study")))
        _t(f"crisis {which}", t0)
    pt = portfolio_test(D, quick)
    cfg = {"quick": quick, "estimators": ["sample", "lw (core.ledoit_wolf)", "clip (core.clip_denoise)", "ew (1/N)"], "hold": 21,
           "windows": [500, 250], "costs_bps": [5, 10, 25], "dm_hac_lags": 21, "short_selling": "allowed (unconstrained min-variance)",
           "leakage": "weights use returns strictly before the rebalance day; no look-ahead (unit-tested)"}
    recs.append(record_run("rmtr_real_portfolio", cfg, pt, ptime([DS[0], DS[1], DS[2]], "rolling min-variance OOS test")))
    _t("portfolio", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(a.quick)
    print(f"wrote {len(out)} records: " + ", ".join(r["name"] for r in out))
