"""Evidence builder: past-only market information -> a small dict of named numbers + a numeric feature vector.

Everything at decision position ``p`` (a row of the daily index) is a function of data observed up to and including
day ``p`` only (prefix invariance, tested by altering all later data). Features (annualised volatilities in percent):

* ``rv21, rv63, rv250``   realised volatility sqrt(252) * std of the last 21/63/250 daily returns (ddof=1);
* ``rv21_z``              z-score of log rv21 against its trailing 750-day mean/std (past-only, includes today);
* ``rv21_pct``            fraction of the last 1250 rv21 values (excluding today) below today's rv21;
* ``rv21_over_rv250``     rv21 / rv250 (a scale-free vol-regime ratio; used to study distribution shift);
* ``garch_vol_20``        GJR-GARCH(1,1) forecast of the average volatility over the next 20 days. Parameters are
                          re-estimated every ``refit_every`` observations on the previous (at most ``fit_cap``) returns
                          only (QML, normal innovations); between refits the variance recursion is filtered forward
                          causally with frozen parameters. Windows with a failed fit give NaN;
* ``ret_21, ret_63``      trailing returns (percent); ``dd_from_peak`` drawdown from the trailing 504-day peak (percent);
* ``mean_corr``           mean pairwise correlation of a portfolio panel over the last 63 days (axiom.rmt.core);
* ``fq_width_20``         forecast-uncertainty: decile width (q90 - q10) of the 20-day cumulative log-return
                          forecast of ``axiom.forecasting.baselines.NaiveEmpQ`` on the last 250 days (percent);
* ``vix``, ``vix_chg_5``  VIX level and 5-observation change, ``term_spread`` (10Y-2Y), ``hy_spread`` (ICE BofA HY OAS,
                          short sample: only in the dict when available, not in the classical feature vector).

Release lags: FRED series are used with a one-calendar-day publication lag (an observation dated d is usable from d+1)
and at most 7 calendar days of staleness (older -> NaN; never silently filled further). Series that are published late
and revised (e.g. USREC recession indicator) are NOT used: there is deliberately no such feature.
Limits: GARCH uses the model's own simplified QML fit (no t-innovations); the mean correlation needs a complete panel
window; missing values stay NaN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from axiom.econometrics import garch as G
from axiom.forecasting.baselines import NaiveEmpQ
from axiom.rmt.core import sample_corr

ANN = math.sqrt(252.0)
FEATURE_NAMES = (
    "rv21", "rv63", "rv250", "rv21_z", "rv21_pct", "rv21_over_rv250", "garch_vol_20", "ret_21", "ret_63",
    "dd_from_peak", "mean_corr", "fq_width_20", "vix", "vix_chg_5", "term_spread",
)
OPTIONAL_NAMES = ("hy_spread",)  # in the state dict when available, not in the classical vector
ROUND = {"rv21_z": 3, "rv21_pct": 3, "rv21_over_rv250": 3, "mean_corr": 3}  # everything else: 2 decimals


@dataclass
class MarketInputs:
    """Daily simple returns (decimal) of the market, optional panel (T x N decimals) and raw FRED series."""

    ret: pd.Series
    panel: pd.DataFrame | None = None
    vix: pd.Series | None = None
    term_spread: pd.Series | None = None
    hy_spread: pd.Series | None = None


def align_lagged(s: pd.Series, index: pd.DatetimeIndex, lag_days: int = 1, max_stale_days: int = 7) -> pd.Series:
    """Value of ``s`` usable at each date of ``index``: last observation dated <= date - lag_days (NaN if too stale)."""
    s = s.dropna()
    shifted = pd.Series(s.to_numpy(float), index=s.index + pd.Timedelta(days=lag_days)).sort_index()
    shifted = shifted[~shifted.index.duplicated(keep="last")]
    return shifted.reindex(index, method="pad", tolerance=pd.Timedelta(days=max_stale_days))


def rolling_percentile(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Fraction of the previous ``window`` values (excluding the current one) strictly below the current value."""
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(min_periods, n):
        w = x[max(0, i - window) : i]
        w = w[np.isfinite(w)]
        if len(w) >= min_periods and np.isfinite(x[i]):
            out[i] = float(np.mean(w < x[i]))
    return out


def garch_forecast_vol(
    ret_pct: np.ndarray, positions: np.ndarray, refit_every: int = 250, first_fit: int = 500, fit_cap: int = 5000,
    horizon: int = 20, kind: str = "gjr",
) -> tuple[np.ndarray, int]:
    """GJR forecast of the mean annualised vol over days p+1..p+horizon, at each p in ``positions`` (past-only).

    Refit positions are first_fit + k * refit_every (a fixed function of the row index, not of the data). The fit at
    refit position q uses returns [max(0, q - fit_cap), q) only; the filter then runs through the block. Returns
    (vol array, number of failed fits)."""
    y = np.asarray(ret_pct, float)
    pos = np.asarray(positions, int)
    out = np.full(len(pos), np.nan)
    failed = 0
    k_of = np.where(pos >= first_fit, (pos - first_fit) // refit_every, -1)
    for k in np.unique(k_of[k_of >= 0]):
        q = first_fit + int(k) * refit_every
        fs = max(0, q - fit_cap)
        try:
            res = G.fit_garch(y[fs:q], kind=kind, dist="normal", n_best=1, compute_se=False)
            par = res.params
        except Exception:  # noqa: BLE001 - a failed optimisation is reported as NaN, never patched
            failed += 1
            continue
        idx = np.where(k_of == k)[0]
        end = int(pos[idx].max()) + 1
        s2 = G.conditional_variance(kind, par, y[fs:end])
        for j in idx:
            p = int(pos[j]) - fs
            h1 = G._one_step(kind, par, y[fs + p : fs + p + 1], s2[p : p + 1])
            v = G.forecast_variance(kind, par, "normal", h1, horizon)
            out[j] = math.sqrt(max(float(np.mean(v)), 0.0) * 252.0)
    return out, failed


def build_evidence(
    data: MarketInputs, positions: np.ndarray | None = None, refit_every: int = 250, first_fit: int = 500,
    fit_cap: int = 5000,
) -> tuple[pd.DataFrame, dict]:
    """Evidence table (one row per decision position; columns = ``FEATURE_NAMES`` + ``hy_spread``) and diagnostics."""
    ret = data.ret.astype(float)
    idx = ret.index
    n = len(ret)
    if ret.isna().any():
        raise ValueError("market return series has NaN; handle missing values explicitly before building evidence")
    positions = np.arange(n) if positions is None else np.asarray(positions, int)
    r = ret.to_numpy()
    lr = np.log1p(r)
    sr = ret
    rv21 = sr.rolling(21).std().to_numpy() * ANN * 100
    rv63 = sr.rolling(63).std().to_numpy() * ANN * 100
    rv250 = sr.rolling(250).std().to_numpy() * ANN * 100
    with np.errstate(invalid="ignore", divide="ignore"):
        l21 = pd.Series(np.where(rv21 > 0, np.log(np.where(rv21 > 0, rv21, 1.0)), np.nan))
        mu = l21.rolling(750, min_periods=500).mean()
        sd = l21.rolling(750, min_periods=500).std()
        z = ((l21 - mu) / sd).to_numpy()
    pct = rolling_percentile(rv21, 1250, 750)
    cs = np.concatenate([[0.0], np.cumsum(lr)])  # cs[i+1] = log wealth after day i
    ret21 = np.full(n, np.nan)
    ret63 = np.full(n, np.nan)
    ret21[21:] = (np.exp(cs[22:] - cs[1 : n - 20]) - 1) * 100  # days p-20..p
    ret63[63:] = (np.exp(cs[64:] - cs[1 : n - 62]) - 1) * 100
    logw = pd.Series(cs[1:])
    dd = ((np.exp(logw - logw.rolling(504, min_periods=21).max())) - 1).to_numpy() * 100
    gv, failed = garch_forecast_vol(r * 100, positions, refit_every, first_fit, fit_cap)
    cols = {
        "rv21": rv21[positions], "rv63": rv63[positions], "rv250": rv250[positions], "rv21_z": z[positions],
        "rv21_pct": pct[positions],
        "rv21_over_rv250": np.where(
            rv250[positions] > 0,
            rv21[positions] / np.where(rv250[positions] > 0, rv250[positions], 1.0),
            np.nan,
        ),
        "garch_vol_20": gv,
        "ret_21": ret21[positions], "ret_63": ret63[positions], "dd_from_peak": dd[positions],
    }
    # mean pairwise correlation and the empirical-quantile forecast width
    mc = np.full(len(positions), np.nan)
    fq = np.full(len(positions), np.nan)
    panel = None if data.panel is None else data.panel.reindex(idx).to_numpy(float)
    emp = NaiveEmpQ(window=251)
    for j, p in enumerate(positions):
        if panel is not None and p >= 62:
            X = panel[p - 62 : p + 1]
            X = X[:, np.all(np.isfinite(X), axis=0)]
            if X.shape[1] >= 5:
                C = sample_corr(X)
                m = X.shape[1]
                mc[j] = (C.sum() - m) / (m * (m - 1))
        if p >= 250:
            f = emp.forecast(cs[p - 249 : p + 2], 20)  # 251 log-wealth points ending at day p
            fq[j] = float(f.quantiles[-1, -1] - f.quantiles[-1, 0]) * 100
    cols["mean_corr"], cols["fq_width_20"] = mc, fq
    for name, ser in (("vix", data.vix), ("term_spread", data.term_spread), ("hy_spread", data.hy_spread)):
        cols[name] = (
            align_lagged(ser, idx).to_numpy()[positions] if ser is not None else np.full(len(positions), np.nan)
        )
    if data.vix is not None:
        v = align_lagged(data.vix, idx)
        cols["vix_chg_5"] = (v - v.shift(5)).to_numpy()[positions]
    else:
        cols["vix_chg_5"] = np.full(len(positions), np.nan)
    df = pd.DataFrame(cols, index=idx[positions])[list(FEATURE_NAMES) + list(OPTIONAL_NAMES)]
    return df, {"garch_failed_fits": failed, "n_positions": int(len(positions))}


def evidence_dict(row: pd.Series, require: tuple[str, ...] = ()) -> dict:
    """Rounded, named, NaN-free dict (missing features are omitted, never zero-filled)."""
    out = {}
    for k, v in row.items():
        if v is None or not np.isfinite(v):
            continue
        out[k] = round(float(v), ROUND.get(k, 2))
    miss = [k for k in require if k not in out]
    if miss:
        raise ValueError(f"missing required evidence {miss}")
    return out


def evidence_vector(state: dict, names: tuple[str, ...] = FEATURE_NAMES) -> np.ndarray:
    """Numeric vector in a fixed order; absent keys become NaN (imputed explicitly by the baselines, not here)."""
    return np.array([float(state[k]) if k in state else np.nan for k in names])
