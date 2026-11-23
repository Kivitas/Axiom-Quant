"""Phase 3 / forecasting: TimesFM 3.0 against baselines, scored on the TRUE predictive law (synthetic) and on real data.

Records written (benchmarks/results/*.json; ``_quick`` suffix in quick mode so a smoke run never overwrites a full run):
  forecasting_timesfm_api        synthetic=True   output contract (shapes, median==point, context cap) + CPU speed
  forecasting_synth_ar1_gauss    synthetic=True   Gaussian AR(1): exact predictive law
  forecasting_synth_ar_garch_t   synthetic=True   AR(1)-GARCH(1,1)-t5: Monte-Carlo-exact predictive law, heavy tails
  forecasting_real_<series>      synthetic=False  6 real series, rolling origin from 2024-01 (cpi_mm, unrate, vix,
                                                  dgs10_chg, abs_mkt, mkt_ret)
  forecasting_real_summary       synthetic=False  every TimesFM-vs-baseline comparison with Holm adjustment + counts

DATA NOTES (real part). All data comes through ``axiom.data`` (pinned by SHA-256). TimesFM 3.0 documented pretraining
cutoffs: Wikipedia pageviews Nov 2023, Google Trends top queries end-2022; the GiftEvalPretrain content is NOT known to
us, so residual leakage of 2024+ macro/market data is UNVERIFIED but unlikely; scored windows start 2024-01 (after both
documented cutoffs). The conformal CALIBRATION warm-up origins (2021-2023 monthly, 2023 daily) are NOT after the
cutoffs: they only feed the calibration of the conformal variants, never any reported score of a raw model.
Vintages: CPI and unemployment use real-time ALFRED vintages for the HISTORY at each origin (vintage = first day of the
month after the next, so the last observation is the previous-previous month); TARGETS are the latest-vintage values
(a later revision of the target is therefore part of the realised error; CPI-SA and UNRATE revisions are small).
Market series (VIX, DGS10, Fama-French) are not revised, so the latest vintage is the real-time data.
Missing observations are never filled: non-trading days (NaN) are dropped from daily series, the Oct-2025 gap in
CPI/UNRATE (no data collected) is dropped from contexts and never scored.

Usage:  PYTHONPATH=. python benchmarks/phase3_forecasting.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred, french
from axiom.data.store import provenance_for
from axiom.forecasting import baselines as B
from axiom.forecasting import conformal as C
from axiom.forecasting import evaluation as E
from axiom.forecasting import synthetic as S
from axiom.forecasting.baselines import LEVELS
from axiom.forecasting.timesfm_wrapper import (
    LICENSE_NAME,
    REPO_ID,
    TimesFMForecaster,
    default_cache_dir,
    measure_speed,
    measure_thread_scaling,
    verify_api,
)

BASE_SEED = 20261123
SYNTH_SOURCE = "AXIOM simulators (numpy/scipy) + TimesFM 3.0 zero-shot"
GAMMA_ACI = 0.02  # fixed a priori (not tuned on the evaluation windows)
EVAL_START = "2024-01-01"


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, *key]))


def _name(base: str, quick: bool) -> str:
    return base + ("_quick" if quick else "")


def _r(x, nd=6):
    """JSON-friendly rounding of arrays (keeps records small; scores are computed BEFORE rounding)."""
    return np.round(np.asarray(x, float), nd).tolist()


def _tfm(quick: bool, **kw) -> TimesFMForecaster:
    nthreads = int(os.environ.get("AXIOM_TFM_THREADS", "1"))  # 1: 4 threads on a shared CPU was 40x slower
    return TimesFMForecaster(license_acknowledged=True, batch_size=8, num_threads=nthreads, **kw)


# ============================================================================================ API / speed record
def timesfm_api(quick: bool, tfm: TimesFMForecaster) -> dict:
    import timesfm
    import torch

    v = verify_api(tfm)
    sp = measure_speed(tfm, repeats=1 if quick else 2)
    sp["thread_scaling"] = measure_thread_scaling(tfm)
    snap = sorted(Path(default_cache_dir()).glob("models--google--timesfm-3.0-pytorch/snapshots/*"))
    cfg = {
        "repo": REPO_ID,
        "license": LICENSE_NAME,
        "weights_snapshot": snap[-1].name if snap else None,
        "timesfm_version": getattr(timesfm, "__version__", "3.0.2 (pip)"),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "real_api": "from timesfm3 import TimesFM3Forecaster; TimesFM3Forecaster.from_pretrained(repo, device='cpu')"
        ".predict_batch(contexts, horizon, return_quantiles=True, past_only_covariates=, past_future_covariates=) "
        "-> generator of ForecastOutput(forecast=median (H,), quantiles (H,9))",
        "fine_tuning": "NOT attempted: every TimesFM result here is zero-shot",
        "input": "random-walk series (synthetic)",
    }
    prov = Provenance(synthetic=True, source="random-walk inputs to TimesFM 3.0", seed=0,
                      note="API contract + CPU latency; no forecasting skill is measured here")
    return record_run(_name("forecasting_timesfm_api", quick), cfg, {"verify": v, "speed": sp}, prov)


# ============================================================================================ scoring helpers
def _score_block(y, point, q, horizons, scale=None) -> dict:
    return {
        str(h): E.score_forecasts(y[:, h - 1], point[:, h - 1], q[:, h - 1, :],
                                  insample_scale=None if scale is None else scale)
        for h in horizons
    }


def _loss(y, q, h) -> np.ndarray:
    return E.pinball_loss(y[:, h - 1], q[:, h - 1, :])


def _ctx_scale(histories) -> np.ndarray:
    return np.array([np.mean(np.abs(np.diff(h))) for h in histories])


# ============================================================================================ synthetic experiments
def _expected_pinball_levels(grid_y: np.ndarray, qv: np.ndarray) -> np.ndarray:
    """E rho_tau(Y, q_tau) for all 9 levels given quadrature points ``grid_y`` of the true law."""
    d = grid_y[:, None] - qv[None, :]
    return np.maximum(LEVELS * d, (LEVELS - 1) * d).mean(axis=0)


def synthetic_experiment(proc, quick: bool, tfm: TimesFMForecaster, seed_key: int) -> dict:
    ctx, step, H = 256, 12, 12
    horizons = [1, 3, 6, 12]
    R_, n_or = (1, 8) if quick else (3, 40)
    M = 6000 if quick else 20000
    rng_truth = _rng(seed_key, 1)
    histories, truths, ys = [], [], []
    for rep in range(R_):
        sim = proc.simulate(ctx + step * n_or + H + 5, _rng(seed_key, 0, rep))
        for k in range(n_or):
            o = ctx + k * step
            histories.append(sim["y"][o - ctx : o])
            truths.append(proc.true_dist(sim, o, H, rng_truth, M))
            ys.append(sim["y"][o : o + H])
    y = np.array(ys)
    models = {
        "timesfm": tfm,
        "naive_empq": B.NaiveEmpQ(),
        "ar_aic": B.AR(pmax=6),
        "ets": B.ETS(),
        "arima101": B.ARIMA((1, 0, 1)),
        "empirical_iid": B.EmpiricalIID(),
    }
    tfm.window, tfm.make_positive = ctx, False
    res = E.rolling_origin(np.zeros(1), np.zeros(len(histories), int), models, H, histories=histories)
    res.y = y
    u = (np.arange(4000) + 0.5) / 4000
    n = len(histories)
    scores, truth_metrics = {}, {}
    # oracle expected pinball (true quantiles) per origin/horizon
    for h in horizons:
        grids = [tr.ppf(h, u) for tr in truths]
        oracle = np.array([_expected_pinball_levels(g, np.array([tr.ppf(h, t) for t in LEVELS]))
                           for g, tr in zip(grids, truths)])  # (n, 9)
        sd_true = np.array([np.std(g) for g in grids])
        qt0 = np.array([[tr.ppf(h, t) for t in LEVELS] for tr in truths])
        for name in [*models, "oracle_deciles"]:
            q = qt0 if name == "oracle_deciles" else res.q[name][:, h - 1, :]
            ep = np.array([_expected_pinball_levels(g, q[i]) for i, g in enumerate(grids)])  # (n, 9)
            F = np.array([[tr.cdf(h, q[i, j]) for j in range(9)] for i, tr in enumerate(truths)])  # true coverage
            qt = np.array([[tr.ppf(h, t) for t in LEVELS] for tr in truths])
            ext = {}
            for p in (0.05, 0.01):  # Gaussian extrapolation of the deciles to the outer tails
                z = {0.05: 1.6448536, 0.01: 2.3263479}[p]
                sig = (q[:, 8] - q[:, 0]) / (2 * 1.2815516)
                lo_ext, hi_ext = q[:, 4] - z * sig, q[:, 4] + z * sig
                mass_lo = np.array([tr.cdf(h, lo_ext[i]) for i, tr in enumerate(truths)])
                mass_hi = np.array([1.0 - tr.cdf(h, hi_ext[i]) for i, tr in enumerate(truths)])
                ext[str(p)] = {"lower_mass": float(mass_lo.mean()), "upper_mass": float(mass_hi.mean())}
            exc = (ep.mean(axis=1) - oracle.mean(axis=1))
            truth_metrics.setdefault(name, {})[str(h)] = {
                "true_coverage_by_level": F.mean(axis=0).tolist(),
                "true_coverage_by_level_se": (F.std(axis=0, ddof=1) / np.sqrt(n)).tolist(),
                "mean_abs_level_miscal": float(np.abs(F.mean(axis=0) - LEVELS).mean()),
                "interval80_true_cov": float((F[:, 8] - F[:, 0]).mean()),
                "interval80_true_cov_se": float((F[:, 8] - F[:, 0]).std(ddof=1) / np.sqrt(n)),
                "lower10_mass": float(F[:, 0].mean()),
                "upper10_mass": float((1 - F[:, 8]).mean()),
                "excess_pinball": float(exc.mean()),
                "excess_pinball_se": float(exc.std(ddof=1) / np.sqrt(n)),
                "oracle_pinball": float(oracle.mean()),
                "rel_excess": float(exc.mean() / oracle.mean()),
                "q_err_over_sd": {"q10": float(((q[:, 0] - qt[:, 0]) / sd_true).mean()),
                                  "q90": float(((q[:, 8] - qt[:, 8]) / sd_true).mean())},
                "tail_extrapolation": ext,
            }
    for name in models:
        scores[name] = _score_block(y, res.point[name], res.q[name], horizons)
    cfg = {"process": proc.name, "params": {k: v for k, v in vars(proc).items()}, "context": ctx, "H": H,
           "horizons": horizons, "reps": R_, "origins_per_rep": n_or, "origin_spacing": step, "n_origins": n,
           "truth_draws_M": M, "truth_grid": 4000, "models": list(models), "seconds": res.seconds,
           "fallbacks": res.n_fallback,
           "truth": "closed form" if proc.name == "ar1_gauss" else "Monte Carlo continuation from the known state",
           "note": "Tail extrapolation = Gaussian from the median and (q90-q10); it is the only way to read outer "
                   "tails off nine deciles and is deliberately naive: it measures what a user would get."}
    prov = Provenance(synthetic=True, source=SYNTH_SOURCE, seed=BASE_SEED,
                      note=f"known-truth {proc.name}; TimesFM is zero-shot; synthetic data say nothing about markets")
    return record_run(_name(f"forecasting_synth_{proc.name}", quick), cfg,
                      {"realized_scores": scores, "truth": truth_metrics}, prov)


# ============================================================================================ real series
@dataclass
class Spec:
    key: str
    title: str
    kind: str  # 'level' (persistent) or 'stationary'
    y: np.ndarray  # target series (final vintage), NaN kept
    dates: pd.DatetimeIndex
    horizons: list
    ctx: int
    step: int  # origin spacing in observations (dm lag = ceil(h/step))
    warm: list  # warm-up origins (history lengths), calibration only
    score: list  # scored origins
    score_hist: list | None  # vintage histories (None -> from y)
    dataset_ids: list
    note: str
    positive: bool = False
    seasonal: int | None = None
    n_min: int = 20
    extra: dict = field(default_factory=dict)


def _monthly_regular(s: pd.Series) -> pd.Series:
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))


def _vintage_origin_histories(series_id, vintage_dates, y_final, dates, ctx, transform):
    """History at each vintage; origin o = position (in the final index) of its last non-NaN observation + 1."""
    hists, origins, used = [], [], []
    seen = set()
    for vd in vintage_dates:
        v = _monthly_regular(fred.vintage(series_id, vd))
        yv = transform(v.to_numpy())
        ok = np.where(np.isfinite(yv))[0]
        last_date = v.index[ok[-1]]
        o = int(dates.get_loc(last_date)) + 1
        if o in seen:
            continue
        seen.add(o)
        seg = yv[max(0, ok[-1] + 1 - ctx) : ok[-1] + 1]
        hists.append(seg[np.isfinite(seg)])
        origins.append(o)
        used.append(vd)
    return hists, origins, used


def build_monthly(series_id: str, key: str, title: str, kind: str, transform, quick: bool) -> Spec:
    final = _monthly_regular(fred.series(series_id))
    dates = final.index
    y = transform(final.to_numpy())
    first = pd.Timestamp("2023-12-01")
    n_scored = 6 if quick else 34
    vds = []
    for k in range(n_scored):  # last obs month L = 2023-12 + k ; vintage on the 1st of month L+2
        L = first + pd.DateOffset(months=k)
        vds.append((L + pd.DateOffset(months=2)).strftime("%Y-%m-%d"))
    ctx = 240 if quick else 360
    hists, origins, used = _vintage_origin_histories(series_id, vds, y, dates, ctx, transform)
    o_first = origins[0]
    n_warm = 24 if quick else 36
    warm = list(range(o_first - n_warm, o_first))
    ids = [fred.dataset_id(series_id)] + [fred.dataset_id(series_id, vd) for vd in used]
    return Spec(key, title, kind, y, dates, [1, 3, 6, 12], ctx, 1, warm, origins, hists, ids,
                note=f"{series_id}: real-time ALFRED vintages for histories ({len(used)} vintages, "
                     f"{used[0]}..{used[-1]}); targets = latest vintage",
                seasonal=None, n_min=8 if quick else 15, extra={"vintage_dates": used})


def build_daily(key, title, kind, s: pd.Series, dataset_ids, quick, positive=False, note="") -> Spec:
    s = s.dropna()  # non-trading days are NaN in the source; dropped, never filled
    dates = s.index
    y = s.to_numpy(float)
    o0 = int(dates.searchsorted(pd.Timestamp(EVAL_START)))
    step = 7
    n_score = 6 if quick else 100
    score = [o0 + k * step for k in range(n_score) if o0 + k * step < len(y)]
    w0 = int(dates.searchsorted(pd.Timestamp("2023-01-01")))
    warm = list(range(max(w0, o0 - (24 if quick else 36) * step), o0, step))
    return Spec(key, title, kind, y, dates, [1, 5, 10, 20], 512, step, warm, score, None, dataset_ids,
                note=note, positive=positive, n_min=8 if quick else 20)


def build_real_specs(quick: bool) -> list[Spec]:
    specs = []
    specs.append(build_monthly("CPIAUCSL", "cpi_mm", "US CPI inflation, monthly % change (log diff x100, SA)", "stationary",
                               lambda v: 100 * np.diff(np.log(v), prepend=np.nan), quick))
    specs[-1].seasonal = None
    specs.append(build_monthly("UNRATE", "unrate", "US unemployment rate, % (level)", "level", lambda v: v.copy(), quick))
    vix = fred.series("VIXCLS")
    specs.append(build_daily("vix", "VIX close (level)", "level", vix, ["fred_VIXCLS.csv"], quick, positive=True,
                             note="CBOE VIX via FRED; holidays dropped"))
    dg = fred.series("DGS10").dropna()
    specs.append(build_daily("dgs10_chg", "10Y Treasury yield, daily change (pp)", "stationary", dg.diff().dropna(),
                             ["fred_DGS10.csv"], quick, note="first difference of DGS10 over consecutive observed days"))
    ff = french.daily_factors()
    mkt = (ff["Mkt-RF"] + ff["RF"]).dropna()
    fid = ["french_F-F_Research_Data_Factors_daily.zip"]
    specs.append(build_daily("abs_mkt", "|US market return|, % per day (volatility proxy)", "stationary", mkt.abs(), fid,
                             quick, positive=True, note="|Mkt-RF + RF| from Fama-French daily factors (ends 2026-09-30)"))
    specs.append(build_daily("mkt_ret", "US market return, % per day (signed)", "stationary", mkt, fid, quick,
                             note="Mkt-RF + RF; raw returns are close to unpredictable: this series tests honesty"))
    return specs


def make_baselines(spec: Spec) -> dict:
    w = spec.ctx
    m = {"naive_empq": B.NaiveEmpQ(window=w), "ar_aic": B.AR(pmax=8, window=w), "ets": B.ETS(window=w)}
    if spec.kind == "level":
        m["naive"] = B.Naive(window=w)
        m["drift"] = B.Drift(window=w)
        m["arima111"] = B.ARIMA((1, 1, 1), window=w)
    else:
        m["empirical_iid"] = B.EmpiricalIID(window=w)
        m["arima101"] = B.ARIMA((1, 0, 1), window=w)
    if spec.seasonal:
        m["seasonal_naive"] = B.SeasonalNaive(spec.seasonal, window=w)
    return m


def real_experiment(spec: Spec, quick: bool, tfm: TimesFMForecaster) -> dict:
    Hm = max(spec.horizons)
    hz = spec.horizons
    y_all = spec.y
    warm_hist = [E.make_history(y_all, o, spec.ctx) for o in spec.warm]
    score_hist = spec.score_hist if spec.score_hist is not None else [E.make_history(y_all, o, spec.ctx)
                                                                        for o in spec.score]
    tfm.window, tfm.make_positive = spec.ctx, spec.positive
    origins_all = np.array(list(spec.warm) + list(spec.score))
    nw, ns = len(spec.warm), len(spec.score)
    sl = slice(nw, nw + ns)
    # --- TimesFM on warm-up + scored origins; baselines on scored origins only
    res_t = E.rolling_origin(y_all, origins_all, {"timesfm": tfm}, Hm, histories=warm_hist + score_hist)
    base = make_baselines(spec)
    res_b = E.rolling_origin(y_all, np.array(spec.score), base, Hm, histories=score_hist)
    y_s = res_b.y  # (ns, Hm) targets (NaN beyond the data / missing)
    assert np.allclose(np.nan_to_num(res_t.y[sl]), np.nan_to_num(y_s))
    models_q = {"timesfm": res_t.q["timesfm"][sl], **res_b.q}
    models_p = {"timesfm": res_t.point["timesfm"][sl], **res_b.point}
    scale = _ctx_scale(score_hist)
    scores = {m: _score_block(y_s, models_p[m], models_q[m], hz, scale) for m in models_q}

    # --- conformal variants of TimesFM (calibration on warm-up + earlier scored origins whose targets are revealed)
    qt_all, y_all_t = res_t.q["timesfm"], res_t.y
    conf_q = {"timesfm_cqr_interval": np.empty_like(qt_all), "timesfm_cqr_level": np.empty_like(qt_all),
              "timesfm_aci": np.empty_like(qt_all)}
    n_cal = {}
    for h in hz:
        yh = y_all_t[:, h - 1]
        tpos = np.where(np.isfinite(yh), origins_all + h - 1, np.nan)
        kn = C.known_at(origins_all, tpos)
        for mode in ("interval", "level"):
            adj, nc = C.expanding_cqr(yh, qt_all[:, h - 1, :], kn, mode=mode, n_min=spec.n_min)
            conf_q[f"timesfm_cqr_{mode}"][:, h - 1, :] = adj
            if mode == "interval":
                n_cal[str(h)] = nc[sl].tolist()
        adj, _ = C.aci_quantiles(yh, qt_all[:, h - 1, :], gamma=GAMMA_ACI, known=kn)
        conf_q["timesfm_aci"][:, h - 1, :] = adj
    conf_scores = {}
    for v, q in conf_q.items():
        pt = q[:, :, 4]
        conf_scores[v] = _score_block(y_s, pt[sl], q[sl], hz, scale)
    all_q = {**models_q, **{v: q[sl] for v, q in conf_q.items()}}

    # --- per-origin losses, DM tests TimesFM vs every baseline (and conformal vs raw TimesFM)
    loss = {m: {str(h): _loss(y_s, q, h) for h in hz} for m, q in all_q.items()}
    dm, dm_conf = {}, {}
    for h in hz:
        lag = h if spec.step == 1 else int(math.ceil(h / spec.step))
        dm[str(h)] = {b: E.dm_test(loss["timesfm"][str(h)], loss[b][str(h)], h=lag) for b in base}
        dm_conf[str(h)] = {v: E.dm_test(loss[v][str(h)], loss["timesfm"][str(h)], h=lag) for v in conf_q}
        dm[str(h)]["_lag"] = lag
    # --- fan chart data: the last scored origin whose h=Hm target exists
    ok_or = [i for i in range(ns) if np.isfinite(y_s[i]).all()]
    fi = ok_or[-1] if ok_or else ns - 1
    o_fan = spec.score[fi]
    fan = {
        "origin_index": int(o_fan),
        "origin_date": str(spec.dates[o_fan - 1].date()),
        "hist_dates": [str(d.date()) for d in spec.dates[max(0, o_fan - 48) : o_fan]],
        "hist": _r(spec.y[max(0, o_fan - 48) : o_fan]),
        "future_dates": [str(spec.dates[min(o_fan + k, len(spec.dates) - 1)].date()) for k in range(Hm)],
        "future": _r(y_s[fi]),
        "q_timesfm": _r(models_q["timesfm"][fi]),
    }
    dates_scored = [str(spec.dates[o - 1].date()) for o in spec.score]
    cfg = {
        "series": spec.key, "title": spec.title, "kind": spec.kind, "note": spec.note,
        "horizons": hz, "context": spec.ctx, "origin_step": spec.step, "n_scored_origins": ns,
        "n_warmup_origins": nw, "scored_origin_dates": dates_scored,
        "warmup_origin_dates": [str(spec.dates[o - 1].date()) for o in spec.warm],
        "eval_start": EVAL_START, "last_target_date": str(spec.dates[-1].date()),
        "models": list(models_q), "conformal_variants": list(conf_q), "aci_gamma": GAMMA_ACI, "cqr_n_min": spec.n_min,
        "seconds": {**res_t.seconds, **res_b.seconds}, "fallbacks": res_b.n_fallback,
        "tfm_zero_shot": True, "extra": spec.extra,
        "leakage": "scored windows start 2024-01 (after documented cutoffs: Wikipedia Nov 2023, Google Trends 2022); "
                   "GiftEvalPretrain content UNKNOWN -> residual leakage risk UNVERIFIED; warm-up origins (calibration "
                   "only) precede the cutoffs",
    }
    metrics = {
        "scores": scores, "conformal_scores": conf_scores, "dm_vs_timesfm": dm, "dm_conformal_vs_raw": dm_conf,
        "n_cal_scored": n_cal, "loss": {m: {h: _r(v) for h, v in d.items()} for m, d in loss.items()},
        "y": {str(h): _r(y_s[:, h - 1]) for h in hz},
        "q": {m: {str(h): _r(q[:, h - 1, :]) for h in hz} for m, q in all_q.items()},
        "fan": fan,
    }
    return record_run(_name(f"forecasting_real_{spec.key}", quick), cfg, metrics,
                      provenance_for(spec.dataset_ids, note=f"{spec.title}; {spec.note}; TimesFM 3.0 zero-shot"))


def real_summary(recs: list[dict], quick: bool) -> dict:
    rows = []
    for r in recs:
        for h, d in r["metrics"]["dm_vs_timesfm"].items():
            for b, t in d.items():
                if b.startswith("_"):
                    continue
                rows.append({"series": r["config"]["series"], "h": int(h), "vs": b, "kind": "baseline", **t,
                             "pinball_ratio": r["metrics"]["scores"]["timesfm"][h]["pinball"]
                             / r["metrics"]["scores"][b][h]["pinball"]})
        for h, d in r["metrics"]["dm_conformal_vs_raw"].items():
            for v, t in d.items():
                rows.append({"series": r["config"]["series"], "h": int(h), "vs": v, "kind": "conformal", **t,
                             "pinball_ratio": r["metrics"]["conformal_scores"][v][h]["pinball"]
                             / r["metrics"]["scores"]["timesfm"][h]["pinball"]})
    p = np.array([x["p"] for x in rows], float)
    adj = E.holm_adjust(p)
    for x, a in zip(rows, adj):
        x["p_holm"] = None if not np.isfinite(a) else float(a)
    all_base = [x for x in rows if x["kind"] == "baseline"]
    base_rows = [x for x in all_base if np.isfinite(x["p"])]
    sig_better = [x for x in base_rows if x["p"] < 0.05 and x["mean_diff"] < 0]
    sig_worse = [x for x in base_rows if x["p"] < 0.05 and x["mean_diff"] > 0]
    sig_better_h = [x for x in sig_better if x["p_holm"] is not None and x["p_holm"] < 0.05]
    sig_worse_h = [x for x in sig_worse if x["p_holm"] is not None and x["p_holm"] < 0.05]
    cnt = {
        "n_comparisons_total": len(rows), "n_baseline_comparisons": len(all_base),
        "n_baseline_with_valid_test": len(base_rows), "n_conformal_comparisons": len(rows) - len(all_base),
        "expected_false_positives_at_5pct_if_all_null": 0.05 * len(rows),
        "timesfm_sig_better_raw": len(sig_better), "timesfm_sig_worse_raw": len(sig_worse),
        "timesfm_sig_better_holm": len(sig_better_h), "timesfm_sig_worse_holm": len(sig_worse_h),
        "timesfm_lower_pinball_than_baseline": int(sum(x["pinball_ratio"] < 1 for x in all_base)),
    }
    ids = sorted({d for r in recs for d in r["provenance"]["source"].split("; ")})
    cfg = {"series": [r["config"]["series"] for r in recs], "loss": "mean pinball over the nine deciles",
           "dm": "Diebold-Mariano, HAC rectangular, Harvey correction, lag = ceil(h/origin_step)",
           "multiplicity": "Holm across ALL rows (baseline and conformal comparisons)"}
    return record_run(_name("forecasting_real_summary", quick), cfg, {"rows": rows, "counts": cnt},
                      provenance_for(ids, note="summary of the six real-series records"))


def run(quick: bool) -> list[dict]:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):  # shared 4-core CPU: BLAS threads only add contention (measured 2x on ARIMA fits)
        return _run(quick)


def _run(quick: bool) -> list[dict]:
    t0 = time.time()
    out = []
    tfm = _tfm(quick)
    out.append(timesfm_api(quick, tfm))
    print(f"[forecasting] api/speed done {time.time()-t0:.0f}s", flush=True)
    for i, proc in enumerate((S.AR1Gaussian(phi=0.9, sigma=1.0), S.ArGarchT())):
        out.append(synthetic_experiment(proc, quick, tfm, 100 + i))
        print(f"[forecasting] synthetic {proc.name} done {time.time()-t0:.0f}s", flush=True)
    real = []
    for spec in build_real_specs(quick):
        real.append(real_experiment(spec, quick, tfm))
        print(f"[forecasting] real {spec.key} done {time.time()-t0:.0f}s", flush=True)
    out += real
    out.append(real_summary(real, quick))
    print(f"[forecasting] total {time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
