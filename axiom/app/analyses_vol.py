"""Volatility analysis pack: realised-volatility estimators from OHLC and option-chain analytics from a user-uploaded chain.

Auto-discovered by ``axiom.app.analyses`` (exposes ``ANALYSES_EXT``).

Data policy (docs/APP_DATA_POLICY.md): nothing here is data.  Every number is computed from the dataset the user fetched or
uploaded (OHLC bars, or an option chain) and from parameters the user typed.  Missing values stay missing; rows that cannot be
used are listed with the reason, never repaired or invented.  No random numbers are drawn anywhere in this module.

==================================================================================================================
A. Realised volatility from OHLC (input: a *panel* selection containing columns named open, high, low, close)
==================================================================================================================
With o,h,l,c the bar prices and per-bar log quantities ho=ln(h/o), lo=ln(l/o), co=ln(c/o), rcc=ln(c_t/c_{t-1}),
ov=ln(o_t/c_{t-1}), the per-bar *variance* estimators are

* close-to-close : sample variance (ddof=1) of rcc;
* Parkinson      : mean of (ln(h/l))^2 / (4 ln 2);
* Garman-Klass   : mean of 0.5 (ln(h/l))^2 - (2 ln 2 - 1) co^2;
* Rogers-Satchell: mean of ho(ho-co) + lo(lo-co)   (drift-robust);
* Yang-Zhang     : var(ov) + k var(co) + (1-k) mean(RS),  k = 0.34 / (1.34 + (n+1)/(n-1)).

Annualised volatility = sqrt(variance * periods_per_year).  Assumptions (stated in every output): the range-based estimators
assume continuously monitored prices (discrete sampling biases them *down*), zero drift (Parkinson, Garman-Klass) and no
opening gaps (Parkinson, Garman-Klass, Rogers-Satchell miss the overnight/gap variance, so they under-estimate when gaps
exist).  Yang-Zhang and close-to-close include the gap.  The tests measure these biases against simulated GBM with known sigma.

==================================================================================================================
B. Option-chain analytics (input: an uploaded chain, selected as a *panel*; every numeric column is selectable, but this pack
   reads the dataset table itself)
==================================================================================================================
Schema (column names are case-insensitive; aliases in brackets).  One row per quoted option:

  expiry   (expiration, maturity)  date text such as 2025-03-21 ......... required unless ``tau`` or ``dte`` is present
  tau      (ttm, years_to_expiry)  years to expiry, number ............... alternative to expiry
  dte      (days_to_expiry)        calendar days to expiry, number ....... alternative to expiry (tau = dte / 365)
  strike   (k, strike_price)       number > 0 ............................ required
  type     (cp, call_put, right, option_type)   call/c or put/p ........... required
  bid, ask                          numbers; used for mid quotes ......... needed for price_source = mid
  last     (last_price)             number ................................ needed for price_source = last
  underlying (spot, underlying_price, s)  number > 0; constant within an expiry; may be replaced by the ``spot`` parameter
  rate     (r, risk_free_rate)     continuously compounded; optional (else the typed ``r``)
  dividend (q, div_yield, dividend_yield)  continuous yield; optional (else the typed ``q``)
  valuation_date (asof, as_of, quote_date)  optional column; or the typed ``valuation_date``; needed when expiry is a date

The valuation date is *required* when expiry is a date (tau = calendar days / 365).  A column literally named ``date`` is not
used; do not upload the chain with a parsed date column (the app index rules reject repeated dates): keep expiry as text.
If neither rate/dividend columns nor typed values are given, r = q = 0 is used and the output says so.

Pricing model: European Black-Scholes with continuous dividend yield; American-style quotes (listed US equity options) violate
that assumption and their implied vols / parity gaps carry early-exercise premium.  Nothing here corrects for it.

Implied vol: Brent root find on [1e-8, 10] on the Black-Scholes price.  A quote is REFUSED (listed with the reason, no number
produced) if it is crossed, has no positive bid when required, is missing, lies above the upper or below the lower
no-arbitrage bound (call: [S e^-qT - K e^-rT, S e^-qT]; put: [K e^-rT - S e^-qT, K e^-rT]), has no time value (price at the lower
bound), or needs a vol above 1000%.

SVI (raw, Gatheral): w(k) = a + b (rho (k-m) + sqrt((k-m)^2 + s^2)) in total variance w = iv^2 T, k = ln(K/F), F = S e^{(r-q)T},
fitted per expiry to the out-of-the-money quotes by multi-start bounded least squares (unweighted in w).  Diagnostics, all reported:
butterfly g(k) >= 0 (Gatheral-Jacquier density condition) on the observed strike range and on an extrapolated wing,
calendar spread w(k,T_j) >= w(k,T_i) for consecutive expiries on a common grid, positivity of w, Lee's wing bound.

Local vol (Dupire in total variance, Gatheral): sigma_loc^2 = dw/dT / g(k,w),
g = 1 - k w_k/w + (w_k^2/4)(-1/4 - 1/w + k^2/w^2) + w_kk/2, with derivatives in forward log-moneyness at fixed k.  Estimated only
BETWEEN adjacent fitted expiries (w linear in T between slices; evaluated at the mid maturity), only on the strike range common
to both slices, and only at points where both slices pass the butterfly test, dw/dT > 0 and the fits are within tolerance.  Every
other point is reported as masked with the count.  It is a noisy second-derivative object: treat it as a diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr

from axiom.app.kernel import PERIODS, Analysis, P, Resolved, iso_dates, kv_block, need_rows, series_block, table_block
from axiom.app.state import InsufficientDataError, InvalidInputError

LN2 = math.log(2.0)
MAX_ROWS = 2000
ESTIMATORS = ["close_to_close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang"]
EST_NOTES = {
    "close_to_close": "close prices only; includes overnight gaps; least efficient",
    "parkinson": "high/low range; assumes zero drift, no gaps, continuous monitoring (biased down under gaps/discrete sampling)",
    "garman_klass": "OHLC; assumes zero drift and no gaps (biased down under gaps/discrete sampling)",
    "rogers_satchell": "OHLC; drift-robust but ignores gaps (biased down when gaps exist)",
    "yang_zhang": "OHLC with the overnight gap; drift-robust; minimum-variance combination",
}
RV_ASSUMPTIONS = (
    "Assumptions: bars are regular and the OHLC are the true extremes of the bar; range-based estimators (Parkinson, "
    "Garman-Klass, Rogers-Satchell) assume continuous monitoring and are biased down when prices are sampled discretely; "
    "Parkinson and Garman-Klass assume zero drift; Parkinson, Garman-Klass and Rogers-Satchell ignore opening gaps (they "
    "under-estimate when gaps exist), Yang-Zhang and close-to-close include them. Volatility is annualised with sqrt(periods_per_year); "
    "no distribution is assumed for the returns beyond finite variance. Estimates are model outputs from your data, not forecasts."
)


# =====================================================================================================================
# A. realised volatility
# =====================================================================================================================
@dataclass
class Terms:
    """Per-bar log quantities (NaN where undefined)."""

    cc: np.ndarray
    ov: np.ndarray
    co: np.ndarray
    rs: np.ndarray
    pk: np.ndarray
    gk: np.ndarray


def bar_terms(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> Terms:
    o, h, l, c = (np.asarray(a, float) for a in (o, h, l, c))
    ho, lo, co = np.log(h / o), np.log(l / o), np.log(c / o)
    hl = np.log(h / l)
    cc = np.full(len(c), np.nan)
    ov = np.full(len(c), np.nan)
    cc[1:] = np.log(c[1:] / c[:-1])
    ov[1:] = np.log(o[1:] / c[:-1])
    return Terms(cc=cc, ov=ov, co=co, rs=ho * (ho - co) + lo * (lo - co), pk=hl**2 / (4.0 * LN2),
                 gk=0.5 * hl**2 - (2.0 * LN2 - 1.0) * co**2)


def yz_k(n: float) -> float:
    return 0.34 / (1.34 + (n + 1.0) / (n - 1.0))


def estimator_variance(t: Terms, kind: str) -> float:
    """Full-sample per-bar variance of the chosen estimator."""
    if kind == "close_to_close":
        return float(np.var(t.cc[1:], ddof=1))
    if kind == "parkinson":
        return float(np.mean(t.pk))
    if kind == "garman_klass":
        return float(np.mean(t.gk))
    if kind == "rogers_satchell":
        return float(np.mean(t.rs))
    if kind == "yang_zhang":
        n = len(t.cc) - 1
        return float(np.var(t.ov[1:], ddof=1) + yz_k(n) * np.var(t.co[1:], ddof=1) + (1 - yz_k(n)) * np.mean(t.rs[1:]))
    raise InvalidInputError(f"unknown estimator {kind!r}")


def rolling_variance(t: Terms, kind: str, w: int) -> np.ndarray:
    """Per-bar variance over a trailing window of ``w`` bars (NaN until a full window exists)."""
    def r(a: np.ndarray) -> pd.Series:
        return pd.Series(a).rolling(w)

    if kind == "close_to_close":
        v = r(t.cc).var(ddof=1)
    elif kind == "parkinson":
        v = r(t.pk).mean()
    elif kind == "garman_klass":
        v = r(t.gk).mean()
    elif kind == "rogers_satchell":
        v = r(t.rs).mean()
    elif kind == "yang_zhang":
        v = r(t.ov).var(ddof=1) + yz_k(w) * r(t.co).var(ddof=1) + (1 - yz_k(w)) * r(t.rs).mean()
    else:
        raise InvalidInputError(f"unknown estimator {kind!r}")
    return v.to_numpy()


def _ann(var: np.ndarray | float, ppy: float) -> np.ndarray | float:
    return np.sqrt(np.maximum(var, 0.0) * ppy)


def _bars(res: Resolved) -> tuple[Terms, pd.Index, list[str], dict[str, np.ndarray]]:
    """Select open/high/low/close by (case-insensitive) name, drop incomplete rows (reported), validate OHLC consistency."""
    lower = {str(n).lower(): n for n in res.frame.columns}
    missing = [k for k in ("open", "high", "low", "close") if k not in lower]
    if missing:
        raise InvalidInputError(f"realised-volatility analyses need columns named open, high, low, close; missing {missing}; "
                                f"selected columns: {list(res.frame.columns)}")
    f = res.frame[[lower[k] for k in ("open", "high", "low", "close")]].astype(float)
    f.columns = ["open", "high", "low", "close"]
    notes = list(res.notes)
    ok = f.notna().all(axis=1).to_numpy() & np.isfinite(f.to_numpy()).all(axis=1)
    n_drop = int((~ok).sum())
    if n_drop:
        notes.append(f"{n_drop} of {len(f)} bars have a missing/non-finite open, high, low or close: dropped for this "
                     "computation (stored data unchanged; a close-to-close return or gap across a dropped bar spans the gap)")
    else:
        notes.append("no missing OHLC values")
    f = f[ok]
    a = {k: f[k].to_numpy() for k in f.columns}
    if np.any(f.to_numpy() <= 0):
        raise InvalidInputError("OHLC prices must be strictly positive")
    tol = 1e-9
    bad = (a["high"] < np.maximum(a["open"], a["close"]) * (1 - tol)) | (a["low"] > np.minimum(a["open"], a["close"]) * (1 + tol)) \
        | (a["high"] < a["low"])
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise InvalidInputError(f"{int(bad.sum())} bar(s) violate low <= open,close <= high (first at position {i} of the cleaned "
                                "table); fix the file, no repair is applied")
    return bar_terms(a["open"], a["high"], a["low"], a["close"]), f.index, notes, a


def _x(idx: pd.Index, sel: np.ndarray | None = None) -> dict[str, Any]:
    ii = idx if sel is None else idx[sel]
    if isinstance(idx, pd.DatetimeIndex):
        return {"dates": iso_dates(ii)}
    return {"x": [int(v) for v in range(len(ii))] if sel is None else [int(v) for v in np.flatnonzero(sel)], "x_label": "bar"}


def _est_param() -> dict[str, Any]:
    return P("estimator", "str", "yang_zhang", choices=ESTIMATORS, description="realised-volatility estimator")


def _parse_ints(text: str, name: str, lo: int, hi: int, max_n: int = 20) -> list[int]:
    try:
        vals = sorted({int(float(s)) for s in text.replace(";", ",").split(",") if s.strip()})
    except ValueError:
        raise InvalidInputError(f"parameter {name!r} must be comma-separated integers") from None
    if not vals or len(vals) > max_n or vals[0] < lo or vals[-1] > hi:
        raise InvalidInputError(f"parameter {name!r}: between 1 and {max_n} integers, each in [{lo}, {hi}]")
    return vals


def a_rv_estimators(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    t, idx, notes, _ = _bars(res)
    need_rows(len(t.cc) - 1, 20, "realised-volatility estimators")
    ppy, w = p["periods_per_year"], p["window"]
    need_rows(len(t.cc) - 1, w + 1, "rolling realised volatility")
    cc_vol = float(_ann(estimator_variance(t, "close_to_close"), ppy))
    rows, roll = [], {}
    for k in ESTIMATORS:
        v = float(_ann(estimator_variance(t, k), ppy))
        rows.append([k, v, v / cc_vol if cc_vol > 0 else None, EST_NOTES[k]])
        roll[k] = _ann(rolling_variance(t, k, w), ppy)
    last = {k: float(v[-1]) for k, v in roll.items()}
    return {
        "tables": [
            table_block("Full-sample annualised volatility by estimator", ["estimator", "annualised vol", "ratio to close-to-close",
                                                                    "what it assumes"], rows,
                 f"{len(t.cc) - 1} return observations; annualised with sqrt({ppy})"),
            kv_block(f"Latest rolling volatility (window {w} bars)", last),
        ],
        "series": [series_block(f"Rolling annualised volatility (window {w})", {k: v for k, v in roll.items()}, **_x(idx))],
        "text": notes + [RV_ASSUMPTIONS],
    }


def a_rv_cone(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    t, idx, notes, _ = _bars(res)
    ppy, est = p["periods_per_year"], p["estimator"]
    n = len(t.cc) - 1
    need_rows(n, 40, "volatility cone")
    horizons = _parse_ints(p["horizons"], "horizons", 2, 5000)
    bands = [float(s) for s in p["bands"].split(",") if s.strip()]
    if not bands or any(not 0 < b < 100 for b in bands):
        raise InvalidInputError("parameter 'bands' must be comma-separated percentiles strictly between 0 and 100")
    rows, term, used, skipped = [], [], [], []
    for h in horizons:
        rv = _ann(rolling_variance(t, est, h), ppy)
        v = rv[np.isfinite(rv)]
        if len(v) < p["min_windows"]:
            skipped.append(h)
            continue
        cur = float(v[-1])
        pct = [float(np.percentile(v, b)) for b in bands]
        rows.append([h, len(v), float(v.min())] + pct + [float(v.max()), cur, float(np.mean(v <= cur) * 100.0)])
        term.append([h, cur])
        used.append(h)
    if not rows:
        raise InsufficientDataError(f"volatility cone: no horizon has at least {p['min_windows']} rolling windows in {n} observations")
    cols = ["horizon (bars)", "n windows", "min"] + [f"p{b:g}" for b in bands] + ["max", "current", "current percentile"]
    cone = {"min": [r[2] for r in rows]}
    for j, b in enumerate(bands):
        cone[f"p{b:g}"] = [r[3 + j] for r in rows]
    cone["max"] = [r[3 + len(bands)] for r in rows]
    cone["current"] = [r[4 + len(bands)] for r in rows]
    longest = term[-1][1]
    text = notes + [
        f"estimator: {est} ({EST_NOTES[est]})",
        "Cone: for each horizon h the estimator is computed on every trailing window of h bars of YOUR history; the bands are "
        "percentiles of those windows. Windows overlap heavily, so the bands for long horizons rest on few independent "
        "observations (n windows is shown); percentiles describe this sample's past, they are not a forecast.",
        "Term structure: the latest trailing-window volatility at each horizon (realised, backward looking); it is not an implied "
        "or forward volatility curve.",
        RV_ASSUMPTIONS,
    ]
    if skipped:
        text.append(f"horizons skipped (fewer than {p['min_windows']} windows): {skipped}")
    return {
        "tables": [
            table_block("Volatility cone (annualised)", cols, rows),
            table_block("Term structure of realised volatility (latest window)", ["horizon (bars)", "annualised vol",
                                                                          "ratio to longest horizon"],
                 [[h, v, v / longest if longest > 0 else None] for h, v in term]),
        ],
        "series": [series_block("Volatility cone", cone, x=used, x_label="horizon (bars)"),
                   series_block("Term structure of realised volatility", {"latest": [v for _, v in term]}, x=used, x_label="horizon (bars)")],
        "text": text,
    }


def vol_of_vol(rv: np.ndarray, w: int, ppy: float) -> dict[str, Any]:
    """std of ln(rv_{t+w}) - ln(rv_t) over NON-overlapping windows (annualised by sqrt(ppy / w)), plus the sampling-noise floor."""
    v = rv[np.isfinite(rv) & (rv > 0)]
    if len(v) < w + 1:
        raise InsufficientDataError("vol-of-vol: not enough rolling-volatility values")
    non = np.log(v[::w])
    d = np.diff(non)
    if len(d) < 5:
        raise InsufficientDataError(f"vol-of-vol: only {len(d)} non-overlapping changes; need at least 5")
    sd = float(np.std(d, ddof=1))
    lag = np.log(v[w:]) - np.log(v[:-w])
    floor = 1.0 / math.sqrt(w - 1) if w > 1 else float("nan")
    return {"n_changes": len(d), "sd_log_change": sd, "sd_log_change_overlapping": float(np.std(lag, ddof=1)),
            "noise_floor_cc": floor, "excess_cc": math.sqrt(max(sd**2 - floor**2, 0.0)), "scale": math.sqrt(ppy / w)}


def a_rv_volofvol(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    t, idx, notes, _ = _bars(res)
    ppy, est, w = p["periods_per_year"], p["estimator"], p["window"]
    need_rows(len(t.cc) - 1, 6 * w, "vol-of-vol (six non-overlapping windows)")
    rv = _ann(rolling_variance(t, est, w), ppy)
    vv = vol_of_vol(rv, w, ppy)
    lnrv = np.log(np.where(np.isfinite(rv) & (rv > 0), rv, np.nan))
    dlog = lnrv - pd.Series(lnrv).shift(w).to_numpy()
    tab = {
        "windows used (non-overlapping changes)": vv["n_changes"],
        f"std of ln(vol) change over {w} bars (non-overlapping)": vv["sd_log_change"],
        f"same, all overlapping lag-{w} changes": vv["sd_log_change_overlapping"],
        "annualised vol-of-vol, sd * sqrt(periods_per_year / window)": vv["sd_log_change"] * vv["scale"],
    }
    note = ("Sampling noise: a window of w returns has a log-vol standard error of about 1/sqrt(2(w-1)) even if true volatility is "
            "constant (close-to-close, Gaussian returns), so the measured change contains a noise floor of 1/sqrt(w-1).")
    if est == "close_to_close":
        tab["noise floor 1/sqrt(w-1) (constant-vol, Gaussian returns)"] = vv["noise_floor_cc"]
        tab["noise-adjusted sd = sqrt(max(sd^2 - floor^2, 0))"] = vv["excess_cc"]
        tab["noise-adjusted, annualised"] = vv["excess_cc"] * vv["scale"]
    else:
        note += " The floor is not subtracted for range-based estimators (their noise is smaller and not in closed form here)."
    return {
        "tables": [kv_block("Vol-of-vol of realised volatility", tab, note)],
        "series": [series_block(f"Rolling annualised volatility ({est}, window {w})", {est: rv}, **_x(idx)),
                   series_block("ln change of rolling volatility over one window", {"d ln vol": dlog}, **_x(idx))],
        "text": notes + [f"estimator: {est} ({EST_NOTES[est]})", note,
                         "Vol-of-vol here is a statistic of the realised-volatility series (non-overlapping windows), not a "
                         "fitted stochastic-volatility parameter; it is biased upward by the noise floor.", RV_ASSUMPTIONS],
    }


def a_rv_regimes(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    t, idx, notes, _ = _bars(res)
    ppy, est, w = p["periods_per_year"], p["estimator"], p["window"]
    need_rows(len(t.cc) - 1, 4 * w, "volatility regimes")
    if not 0 < p["low_q"] < p["high_q"] < 1:
        raise InvalidInputError("need 0 < low_q < high_q < 1")
    rv = _ann(rolling_variance(t, est, w), ppy)
    ok = np.isfinite(rv)
    lo, hi = np.quantile(rv[ok], p["low_q"]), np.quantile(rv[ok], p["high_q"])
    reg = np.full(len(rv), -1)
    reg[ok] = np.where(rv[ok] <= lo, 0, np.where(rv[ok] >= hi, 2, 1))
    names = ["low", "mid", "high"]
    rows = []
    for j, nm in enumerate(names):
        m = reg == j
        runs = np.diff(np.concatenate([[0], m.astype(int), [0]]))
        starts, ends = np.flatnonzero(runs == 1), np.flatnonzero(runs == -1)
        ret = t.cc[m & np.isfinite(t.cc)]
        rows.append([nm, int(m.sum()), float(m.sum() / ok.sum()), float(rv[m].mean()), float(np.median(rv[m])),
                     float(ret.mean() * ppy) if len(ret) else None, len(starts),
                     float(np.mean(ends - starts)) if len(starts) else None])
    trans = np.zeros((3, 3))
    r1, r2 = reg[:-1], reg[1:]
    for i in range(3):
        for j in range(3):
            trans[i, j] = np.sum((r1 == i) & (r2 == j))
    rs = trans.sum(axis=1, keepdims=True)
    prob = np.divide(trans, rs, out=np.full_like(trans, np.nan), where=rs > 0)
    return {
        "tables": [
            table_block("Volatility regimes", ["regime", "bars", "share of time", "mean vol", "median vol", "mean close-to-close return "
                                        "(annualised)", "episodes", "mean episode length (bars)"], rows,
                 f"thresholds: low <= {lo:.6g} (quantile {p['low_q']}), high >= {hi:.6g} (quantile {p['high_q']})"),
            table_block("One-bar regime transition frequencies", ["from \\ to"] + names,
                 [[names[i]] + [None if not np.isfinite(prob[i, j]) else float(prob[i, j]) for j in range(3)] for i in range(3)]),
        ],
        "series": [series_block(f"Rolling volatility ({est}, window {w})", {est: rv}, **_x(idx)),
                   series_block("Regime (0 low, 1 mid, 2 high; missing before the first full window)",
                        {"regime": np.where(reg >= 0, reg, np.nan)}, **_x(idx))],
        "text": notes + [
            f"estimator: {est} ({EST_NOTES[est]}), window {w} bars; regimes are in-sample QUANTILE bands of the rolling volatility.",
            "Thresholds use the whole sample (hindsight): this is a descriptive table, not a real-time or tradable signal. A trailing "
            "window lags regime changes by up to half a window, and episodes are not a fitted Markov model (see the 'regimes' analysis "
            "for that).", RV_ASSUMPTIONS],
    }


# =====================================================================================================================
# B. option chain: Black-Scholes, implied volatility, Greeks
# =====================================================================================================================
def bs_price(S: Any, K: Any, T: Any, r: Any, q: Any, sigma: Any, cp: Any) -> Any:
    """European Black-Scholes price with continuous dividend yield q; cp = +1 call, -1 put (vectorised)."""
    S, K, T, r, q, sigma, cp = (np.asarray(a, float) for a in (S, K, T, r, q, sigma, cp))
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    d2 = d1 - sd
    return cp * (S * np.exp(-q * T) * ndtr(cp * d1) - K * np.exp(-r * T) * ndtr(cp * d2))


def bs_greeks(S: Any, K: Any, T: Any, r: Any, q: Any, sigma: Any, cp: Any) -> dict[str, Any]:
    """Analytic Greeks: delta, gamma, vega (per unit vol), theta (per year, dV/dt = -dV/dT), rho (per unit rate), vanna, volga."""
    S, K, T, r, q, sigma, cp = (np.asarray(a, float) for a in (S, K, T, r, q, sigma, cp))
    sq = np.sqrt(T)
    sd = sigma * sq
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    d2 = d1 - sd
    eq, er = np.exp(-q * T), np.exp(-r * T)
    phi = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    vega = S * eq * phi * sq
    return {
        "delta": cp * eq * ndtr(cp * d1),
        "gamma": eq * phi / (S * sd),
        "vega": vega,
        "theta": -S * eq * phi * sigma / (2.0 * sq) - cp * r * K * er * ndtr(cp * d2) + cp * q * S * eq * ndtr(cp * d1),
        "rho": cp * K * T * er * ndtr(cp * d2),
        "vanna": -eq * phi * d2 / sigma,
        "volga": vega * d1 * d2 / sigma,
    }


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float, cp: int) -> tuple[float | None, str]:
    """Implied vol by Brent's method. Returns (vol, "") or (None, reason): arbitrage-violating or un-invertible quotes are refused."""
    if not all(math.isfinite(x) for x in (price, S, K, T, r, q)) or S <= 0 or K <= 0 or T <= 0:
        return None, "non-finite or non-positive input"
    er, eq = math.exp(-r * T), math.exp(-q * T)
    fwd = S * eq
    lb, ub = (max(fwd - K * er, 0.0), fwd) if cp > 0 else (max(K * er - fwd, 0.0), K * er)
    tol = 1e-12 * max(S, K)
    if price > ub + tol:
        return None, f"arbitrage: price {price:.6g} above the upper bound {ub:.6g}"
    if price < lb - tol:
        return None, f"arbitrage: price {price:.6g} below the intrinsic lower bound {lb:.6g}"
    if price <= lb + tol:
        return None, "no time value (price at the lower bound): implied vol is not defined"
    if price >= ub - tol:
        return None, "price at the upper bound: implied vol is not defined"

    def f(s: float) -> float:
        return float(bs_price(S, K, T, r, q, s, cp)) - price

    lo, hi = 1e-8, 10.0
    if f(hi) < 0:
        return None, "implied vol above 1000%"
    if f(lo) > 0:
        return None, "no root: price below the model value at 1e-8 volatility"
    try:
        return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=300)), ""
    except (RuntimeError, ValueError) as e:  # pragma: no cover - guarded by the bracket test above
        return None, f"solver failed: {e}"


ALIASES = {
    "expiry": ["expiry", "expiration", "expiration_date", "maturity"],
    "tau": ["tau", "ttm", "years_to_expiry"],
    "dte": ["dte", "days_to_expiry"],
    "strike": ["strike", "k", "strike_price"],
    "type": ["type", "cp", "call_put", "right", "option_type"],
    "bid": ["bid"],
    "ask": ["ask"],
    "last": ["last", "last_price", "lastprice"],
    "underlying": ["underlying", "underlying_price", "spot", "s"],
    "rate": ["rate", "r", "risk_free_rate"],
    "dividend": ["dividend", "q", "div_yield", "dividend_yield"],
    "asof": ["valuation_date", "asof", "as_of", "quote_date"],
}
SCHEMA_HELP = ("expected columns (case-insensitive): expiry|tau|dte, strike, type (call/put), bid+ask or last, underlying (or the 'spot' "
               "parameter), optional rate, dividend, valuation_date (or the 'valuation_date' parameter)")

CHAIN_PARAMS = [
    P("valuation_date", "str", "", description="YYYY-MM-DD; needed when expiry is a date and the file has no valuation_date column"),
    P("spot", "float", None, 1e-9, 1e12, description="underlying price if the file has no underlying column"),
    P("r", "float", 0.0, -0.5, 1.0, description="rate used when the file has no rate column (continuous, annual)"),
    P("q", "float", 0.0, -0.5, 1.0, description="dividend yield used when the file has no dividend column"),
    P("price_source", "str", "mid", choices=["mid", "last"], description="quote used for implied vol"),
    P("require_positive_bid", "bool", True, description="refuse mid quotes whose bid is not positive"),
]


def _col(df: pd.DataFrame, key: str, required: bool = False) -> str | None:
    lower: dict[str, list[str]] = {}
    for c in df.columns:
        lower.setdefault(str(c).strip().lower(), []).append(str(c))
    hits = [lower[a][0] for a in ALIASES[key] if a in lower]
    if len(hits) > 1:
        raise InvalidInputError(f"ambiguous columns for {key!r}: {hits}; keep only one")
    if not hits and required:
        raise InvalidInputError(f"chain is missing the {key!r} column; {SCHEMA_HELP}; found: {[str(c) for c in df.columns]}")
    return hits[0] if hits else None


@dataclass
class Prepared:
    df: pd.DataFrame  # rows usable for pricing: row, expiry, T, K, cp, bid, ask, last, price, S, r, q
    rejects: list[list[Any]]
    notes: list[str]


def prepare_chain(raw: pd.DataFrame, p: dict[str, Any]) -> Prepared:
    """Validate the uploaded chain against the schema (clear errors) and build the pricing table; unusable rows are listed."""
    if len(raw) == 0:
        raise InvalidInputError("the chain has no rows")
    notes: list[str] = []
    c_strike, c_type = _col(raw, "strike", True), _col(raw, "type", True)
    c_exp, c_tau, c_dte = _col(raw, "expiry"), _col(raw, "tau"), _col(raw, "dte")
    if not (c_exp or c_tau or c_dte):
        raise InvalidInputError(f"chain needs an expiry (date text), tau (years) or dte (days) column; {SCHEMA_HELP}")
    src = p["price_source"]
    c_bid, c_ask, c_last = _col(raw, "bid"), _col(raw, "ask"), _col(raw, "last")
    if src == "mid" and not (c_bid and c_ask):
        raise InvalidInputError("price_source 'mid' needs both bid and ask columns (or set price_source to 'last')")
    if src == "last" and not c_last:
        raise InvalidInputError("price_source 'last' needs a last column")
    c_und, c_r, c_q, c_asof = _col(raw, "underlying"), _col(raw, "rate"), _col(raw, "dividend"), _col(raw, "asof")
    n = len(raw)

    def num(col: str | None, what: str) -> np.ndarray:
        if col is None:
            return np.full(n, np.nan)
        s = raw[col]
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            raise InvalidInputError(f"column {col!r} ({what}) must be numeric")
        return s.to_numpy(float)

    K = num(c_strike, "strike")
    tv = raw[c_type].astype(str).str.strip().str.lower()
    cp = tv.map({"c": 1, "call": 1, "p": -1, "put": -1})
    if cp.isna().any():
        bad = sorted(set(tv[cp.isna()]))[:5]
        raise InvalidInputError(f"column {c_type!r} must hold call/c or put/p; found {bad}")
    cpv = cp.to_numpy(int)
    # time to expiry
    if c_exp:
        e = raw[c_exp]
        if pd.api.types.is_numeric_dtype(e):
            raise InvalidInputError(f"column {c_exp!r} holds numbers; give expiry as date text, or use a tau (years) / dte (days) column")
        try:
            ed = pd.to_datetime(e, format="ISO8601")
        except (ValueError, TypeError):
            raise InvalidInputError(f"column {c_exp!r} could not be parsed as ISO dates (YYYY-MM-DD)") from None
        if ed.isna().any():
            raise InvalidInputError(f"column {c_exp!r} has missing expiry dates")
        val = p["valuation_date"].strip()
        if not val and c_asof:
            vs = raw[c_asof].dropna().astype(str).unique()
            if len(vs) != 1:
                raise InvalidInputError(f"column {c_asof!r} must hold exactly one valuation date; found {len(vs)}")
            val = vs[0]
        if not val:
            raise InvalidInputError("expiry is a date: give the valuation_date parameter (YYYY-MM-DD) or a valuation_date column")
        try:
            vd = pd.Timestamp(val)
        except (ValueError, TypeError):
            raise InvalidInputError(f"valuation_date {val!r} is not a date") from None
        T = (ed - vd).dt.days.to_numpy(float) / 365.0
        label = ed.dt.strftime("%Y-%m-%d").to_numpy()
        notes.append(f"valuation date {pd.Timestamp(vd).date()}; T = calendar days to expiry / 365 (time of day ignored)")
    elif c_tau:
        T = num(c_tau, "tau")
        label = np.array([f"T={t:.6g}y" for t in T])
    else:
        T = num(c_dte, "dte") / 365.0
        label = np.array([f"T={t * 365:.6g}d" for t in T])
        notes.append("T = dte / 365")
    S = num(c_und, "underlying")
    if c_und is None:
        if p["spot"] is None:
            raise InvalidInputError("no underlying column and no 'spot' parameter: the underlying price is required")
        S = np.full(n, float(p["spot"]))
        notes.append(f"underlying = typed spot {p['spot']:g} (no underlying column)")
    if c_r is None or c_q is None:
        notes.append(f"ASSUMPTION: {'rate' if c_r is None else ''}{' and ' if c_r is None and c_q is None else ''}"
                     f"{'dividend yield' if c_q is None else ''} not in the file: typed values used (r = {p['r']:g}, q = {p['q']:g})")
    r_ = num(c_r, "rate") if c_r else np.full(n, p["r"])
    q_ = num(c_q, "dividend") if c_q else np.full(n, p["q"])
    if np.isnan(r_).any() or np.isnan(q_).any():
        raise InvalidInputError("rate/dividend columns contain missing values; fill or remove them (nothing is filled silently)")
    bid, ask, last = num(c_bid, "bid"), num(c_ask, "ask"), num(c_last, "last")
    df = pd.DataFrame({"row": np.arange(n), "expiry": label, "T": T, "K": K, "cp": cpv, "bid": bid, "ask": ask, "last": last,
                       "S": S, "r": r_, "q": q_})
    dup = df.duplicated(["expiry", "K", "cp"], keep=False)
    if dup.any():
        first = df[dup].iloc[0]
        raise InvalidInputError(f"{int(dup.sum())} rows repeat an (expiry, strike, type); first: expiry {first['expiry']}, strike "
                                f"{first['K']:g}, type {'call' if first['cp'] > 0 else 'put'}; remove duplicates (no averaging is done)")
    rejects: list[list[Any]] = []
    price = np.full(n, np.nan)
    keep = np.ones(n, bool)

    def rej(i: int, why: str) -> None:
        keep[i] = False
        rejects.append([int(i), str(label[i]), float(K[i]) if math.isfinite(K[i]) else None, "call" if cpv[i] > 0 else "put", why])

    for i in range(n):
        if not (math.isfinite(K[i]) and K[i] > 0):
            rej(i, "strike missing or not positive")
        elif not (math.isfinite(T[i]) and T[i] > 0):
            rej(i, "expired or missing time to expiry")
        elif not (math.isfinite(S[i]) and S[i] > 0):
            rej(i, "underlying missing or not positive")
        elif src == "mid":
            if not (math.isfinite(bid[i]) and math.isfinite(ask[i])):
                rej(i, "missing bid or ask")
            elif bid[i] < 0 or ask[i] <= 0:
                rej(i, "negative bid or non-positive ask")
            elif bid[i] > ask[i]:
                rej(i, "crossed market (bid > ask)")
            elif p["require_positive_bid"] and bid[i] <= 0:
                rej(i, "no positive bid (require_positive_bid)")
            else:
                price[i] = 0.5 * (bid[i] + ask[i])
        else:
            if not (math.isfinite(last[i]) and last[i] > 0):
                rej(i, "missing or non-positive last price")
            else:
                price[i] = last[i]
    df["price"] = price
    out = df[keep].reset_index(drop=True)
    for lab, g in out.groupby("expiry"):
        for col in ("S", "r", "q", "T"):
            if g[col].max() - g[col].min() > 1e-9 * max(1.0, abs(g[col].iloc[0])):
                raise InvalidInputError(f"{col} (underlying/rate/dividend/time) varies within expiry {lab}; one value per expiry is required")
    notes.append(f"price used: {'mid = (bid + ask) / 2' if src == 'mid' else 'last trade'}; {len(rejects)} of {n} rows refused (listed)")
    return Prepared(out, rejects, notes)


def with_iv(prep: Prepared) -> pd.DataFrame:
    """Add implied vols; quotes that cannot be inverted are appended to ``prep.rejects`` and dropped from the result."""
    df = prep.df.copy()
    iv = np.full(len(df), np.nan)
    for i, r in enumerate(df.itertuples()):
        v, why = implied_vol(r.price, r.S, r.K, r.T, r.r, r.q, int(r.cp))
        if v is None:
            prep.rejects.append([int(r.row), r.expiry, float(r.K), "call" if r.cp > 0 else "put", why])
        else:
            iv[i] = v
    df["iv"] = iv
    df["F"] = df["S"] * np.exp((df["r"] - df["q"]) * df["T"])
    df["k"] = np.log(df["K"] / df["F"])
    return df[np.isfinite(df["iv"])].reset_index(drop=True)


def _reject_table(rejects: list[list[Any]]) -> dict[str, Any]:
    rows = sorted(rejects, key=lambda r: r[0])
    return table_block("Refused quotes (no value is invented for these)", ["row", "expiry", "strike", "type", "reason"], rows[:MAX_ROWS],
                f"{len(rows)} quotes refused" + (f" (first {MAX_ROWS} shown)" if len(rows) > MAX_ROWS else ""))


def _chain_data(res: Resolved) -> pd.DataFrame:
    return res.datasets[0].data


CHAIN_TEXT = ("European Black-Scholes with continuous dividend yield; American-style quotes include an early-exercise premium that this "
              "analysis does not remove. Implied vols are inverted from the quotes you uploaded; arbitrage-violating, crossed, missing "
              "or zero-time-value quotes are refused and listed, never repaired.")


def _otm(df: pd.DataFrame) -> pd.DataFrame:
    return df[((df["K"] >= df["F"]) & (df["cp"] > 0)) | ((df["K"] < df["F"]) & (df["cp"] < 0))].sort_values(["T", "K"])


def atm_vol(k: np.ndarray, iv: np.ndarray) -> float | None:
    if len(k) < 2 or k.min() > 0 or k.max() < 0:
        return None
    return float(np.interp(0.0, k, iv))


def a_chain_iv(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    prep = prepare_chain(_chain_data(res), p)
    df = with_iv(prep)
    if len(df) == 0:
        raise InsufficientDataError("no quote could be inverted to an implied vol; see the refused list")
    otm = _otm(df)
    rows = [[r.expiry, r.T, r.K, "call" if r.cp > 0 else "put", r.price, r.iv, r.k] for r in df.sort_values(["T", "K", "cp"]).itertuples()]
    smile_series, term_rows = [], []
    for lab, g in otm.groupby("expiry", sort=False):
        g = g.sort_values("K")
        smile_series.append(series_block(f"Smile (out-of-the-money quotes) expiry {lab}", {"implied vol": g["iv"].to_numpy(),
                                                                                   "log-moneyness ln(K/F)": g["k"].to_numpy()},
                                 x=g["K"].to_numpy(), x_label="strike"))
        a = atm_vol(g["k"].to_numpy(), g["iv"].to_numpy())
        term_rows.append([lab, float(g["T"].iloc[0]), float(g["F"].iloc[0]), len(g), a, None if a is None else a * a * float(g["T"].iloc[0]),
                          None if a is not None else "no strikes on both sides of the forward: ATM vol not interpolated"])
    term_rows.sort(key=lambda r: r[1])
    ok_term = [r for r in term_rows if r[4] is not None]
    series = smile_series
    if ok_term:
        series = series + [series_block("ATM implied vol term structure", {"ATM implied vol": [r[4] for r in ok_term],
                                                                   "ATM total variance": [r[5] for r in ok_term]},
                                x=[r[1] for r in ok_term], x_label="T (years)")]
    return {
        "tables": [
            table_block("Implied volatilities", ["expiry", "T (years)", "strike", "type", "price used", "implied vol", "ln(K/F)"], rows[:MAX_ROWS],
                 f"{len(rows)} inverted quotes" + (f" (first {MAX_ROWS} shown)" if len(rows) > MAX_ROWS else "")),
            table_block("ATM term structure (OTM smile linearly interpolated in ln(K/F) at 0)",
                 ["expiry", "T (years)", "forward F", "OTM quotes", "ATM implied vol", "ATM total variance", "note"], term_rows),
            _reject_table(prep.rejects),
        ],
        "series": series,
        "text": prep.notes + [CHAIN_TEXT,
                              "Smiles use the out-of-the-money option at each strike (calls above the forward F = S exp((r-q)T), puts below). "
                              "The forward is from the underlying, rate and dividend as given or typed, not from put-call parity."],
    }


def a_chain_parity(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    prep = prepare_chain(_chain_data(res), p)
    df = prep.df
    piv = df.pivot_table(index=["expiry", "T", "K", "S", "r", "q"], columns="cp", values=["price", "bid", "ask"], aggfunc="first")
    rows, viol, reg_rows = [], 0, []
    has_ba = p["price_source"] == "mid"
    for key, r in piv.iterrows():
        lab, T, K, S, rr, qq = key
        if not (np.isfinite(r.get(("price", 1), np.nan)) and np.isfinite(r.get(("price", -1), np.nan))):
            continue
        theo = S * math.exp(-qq * T) - K * math.exp(-rr * T)
        c, pu = r[("price", 1)], r[("price", -1)]
        dev = c - pu - theo
        tol = p["parity_tol"] * S
        if has_ba:
            lo, hi = r[("bid", 1)] - r[("ask", -1)], r[("ask", 1)] - r[("bid", -1)]
            gap = max(lo - theo, theo - hi, 0.0)
            flag = gap > tol
            rows.append([lab, K, c, pu, theo, dev, lo, hi, gap, bool(flag)])
        else:
            flag = abs(dev) > tol
            rows.append([lab, K, c, pu, theo, dev, None, None, abs(dev), bool(flag)])
        viol += int(flag)
    if not rows:
        raise InsufficientDataError("put-call parity needs strikes quoted as both a call and a put")
    for lab, g in df.groupby("expiry"):
        gg = [x for x in rows if x[0] == lab]
        if len(gg) >= 3:
            K = np.array([x[1] for x in gg])
            y = np.array([x[2] - x[3] for x in gg])
            A = np.vstack([np.ones_like(K), -K]).T
            (a0, b0), *_ = np.linalg.lstsq(A, y, rcond=None)
            T, S0, r0, q0 = float(g["T"].iloc[0]), float(g["S"].iloc[0]), float(g["r"].iloc[0]), float(g["q"].iloc[0])
            reg_rows.append([lab, len(gg), float(a0), S0 * math.exp(-q0 * T), float(b0), math.exp(-r0 * T),
                             float(-math.log(b0) / T) if b0 > 0 else None, r0])
    return {
        "tables": [
            table_block("Put-call parity by strike", ["expiry", "strike", "call", "put", "S e^-qT - K e^-rT", "C - P - parity",
                                              "bid-ask lower bound (Cbid - Pask)", "upper bound (Cask - Pbid)",
                                              "distance outside bounds (or |C-P-parity|)", "violation"], rows[:MAX_ROWS],
                 f"{viol} of {len(rows)} strikes violate parity beyond the tolerance {p['parity_tol']:g} x spot"),
            table_block("Parity regression per expiry: C - P = A - B K (needs >= 3 strikes)",
                 ["expiry", "strikes", "A fitted", "S e^-qT assumed", "B fitted", "e^-rT assumed", "implied r from B", "assumed r"], reg_rows),
            _reject_table(prep.rejects),
        ],
        "series": [],
        "text": prep.notes + [
            "Parity: C - P = S e^-qT - K e^-rT for European options. With bid/ask the test is whether the parity value lies inside "
            "[Cbid - Pask, Cask - Pbid]; with last prices it is |C - P - parity| > tolerance x spot. Violations are reported, not "
            "hidden. American-style options satisfy parity only as inequalities, so large gaps there may be early-exercise premium, "
            "stale last prices, or wrong rate/dividend inputs.",
            "The regression estimates A (= S e^-qT) and B (= e^-rT) from the chain alone and is compared with the assumed values."],
    }


def a_chain_greeks(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    prep = prepare_chain(_chain_data(res), p)
    df = with_iv(prep)
    if len(df) == 0:
        raise InsufficientDataError("no quote could be inverted to an implied vol; see the refused list")
    g = bs_greeks(df["S"], df["K"], df["T"], df["r"], df["q"], df["iv"], df["cp"])
    d = df.assign(**{k: v for k, v in g.items()}).sort_values(["T", "K", "cp"])
    cols = ["delta", "gamma", "vega", "theta", "rho", "vanna", "volga"]
    rows = [[r.expiry, r.K, "call" if r.cp > 0 else "put", r.iv] + [getattr(r, c) for c in cols] for r in d.itertuples()]
    return {
        "tables": [table_block("Black-Scholes Greeks at each quote's implied vol",
                        ["expiry", "strike", "type", "implied vol"] + cols, rows[:MAX_ROWS],
                        f"{len(rows)} rows. Units: delta per 1 of spot; gamma per 1 of spot^2; vega per 1.00 (=100 vol points) of vol; "
                        "theta per year of calendar time (dV/dt); rho per 1.00 of rate; vanna = d delta / d vol; volga = d vega / d vol."),
                   _reject_table(prep.rejects)],
        "series": [],
        "text": prep.notes + [CHAIN_TEXT, "Greeks are analytic Black-Scholes sensitivities evaluated at each option's OWN implied vol "
                              "(sticky-strike convention: they ignore how the smile moves with spot)."],
    }


# =====================================================================================================================
# SVI, no-arbitrage diagnostics, local vol
# =====================================================================================================================
def svi_w(k: Any, a: float, b: float, rho: float, m: float, s: float) -> np.ndarray:
    k = np.asarray(k, float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def svi_derivs(k: Any, a: float, b: float, rho: float, m: float, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.asarray(k, float)
    R = np.sqrt((k - m) ** 2 + s * s)
    return svi_w(k, a, b, rho, m, s), b * (rho + (k - m) / R), b * s * s / R**3


def svi_g(k: Any, a: float, b: float, rho: float, m: float, s: float) -> np.ndarray:
    """Gatheral-Jacquier butterfly function: the implied density is non-negative iff g >= 0 (and w > 0)."""
    k = np.asarray(k, float)
    w, w1, w2 = svi_derivs(k, a, b, rho, m, s)
    return (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1**2 * (1.0 / w + 0.25) + 0.5 * w2


def svi_fit(k: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    """Multi-start bounded least squares for raw SVI on (k, total variance). Deterministic (fixed start grid)."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    span = max(float(k.max() - k.min()), 1e-3)
    wmax = float(w.max())
    lo = [-wmax, 0.0, -0.999, float(k.min()) - span, 1e-4]
    hi = [wmax * 2.0, max(10.0, 20.0 * wmax / span), 0.999, float(k.max()) + span, max(5.0, 5.0 * span)]

    n = len(k)
    lb, ub = np.array(lo), np.array(hi)

    def resid(x: np.ndarray) -> np.ndarray:
        a, b, rho, m, s = x.tolist()
        out = np.empty(n + 1)
        d = k - m
        out[:n] = a + b * (rho * d + np.sqrt(d**2 + s * s)) - w
        wmin = a + b * s * math.sqrt(1.0 - rho * rho)  # positivity of the whole slice
        out[n] = 1e3 * min(wmin, 0.0)
        return out

    def jac(x: np.ndarray) -> np.ndarray:
        # scipy's bounded "2-point" finite difference (same steps), with the six points evaluated in one array operation
        h = np.sqrt(np.finfo(float).eps) * np.where(x >= 0, 1.0, -1.0) * np.maximum(1.0, np.abs(x))
        below, above = x - lb, ub - x
        violated = (x + h < lb) | (x + h > ub)
        fits = np.abs(h) <= np.maximum(below, above)
        h = np.where(violated & fits, -h, h)
        h = np.where((above >= below) & ~fits, above, h)
        h = np.where((above < below) & ~fits, -below, h)
        pts = np.tile(x, (6, 1))
        pts[np.arange(1, 6), np.arange(5)] = x + h
        a, b, rho, m, s = (pts[:, i : i + 1] for i in range(5))
        d = k - m
        f = np.empty((6, n + 1))
        f[:, :n] = a + b * (rho * d + np.sqrt(d**2 + s * s)) - w
        f[:, n:] = 1e3 * np.minimum(a + b * s * np.sqrt(1.0 - rho * rho), 0.0)
        return np.asfortranarray(((f[1:] - f[0]) / ((x + h) - x)[:, None]).T)

    best, best_cost = None, np.inf
    for m0 in np.quantile(k, (0.25, 0.5, 0.75)):
        for s0 in (0.05 * span, 0.25 * span, span):
            for r0 in (-0.5, 0.0, 0.5):
                x0 = np.array([0.5 * float(w.min()), 0.5 * wmax / span, r0, m0, max(s0, 2e-4)])
                x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
                try:
                    sol = least_squares(resid, x0, jac=jac, bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=400)
                except (ValueError, FloatingPointError):  # pragma: no cover
                    continue
                if sol.cost < best_cost:
                    best, best_cost = sol.x, sol.cost
            if best_cost < 1e-24:
                break
        if best_cost < 1e-24:
            break
    if best is None:  # pragma: no cover
        return {"ok": False}
    a, b, rho, m, s = (float(v) for v in best)
    fit = svi_w(k, a, b, rho, m, s)
    return {"ok": True, "a": a, "b": b, "rho": rho, "m": m, "s": s, "rmse_w": float(np.sqrt(np.mean((fit - w) ** 2))),
            "min_w": a + b * s * math.sqrt(1.0 - rho * rho)}


SVI_PARAMS = CHAIN_PARAMS + [
    P("min_points", "int", 5, 5, 200, description="minimum out-of-the-money quotes needed to fit an expiry"),
    P("extension", "float", 0.2, 0.0, 2.0, description="extra ln(K/F) range beyond the observed strikes for the wing check"),
    P("n_grid", "int", 200, 20, 2000, description="grid points for butterfly / calendar checks"),
]


@dataclass
class Slice:
    label: str
    T: float
    F: float
    k: np.ndarray
    iv: np.ndarray
    fit: dict[str, Any]

    def par(self) -> tuple[float, float, float, float, float]:
        f = self.fit
        return f["a"], f["b"], f["rho"], f["m"], f["s"]


def fit_slices(df: pd.DataFrame, p: dict[str, Any]) -> tuple[list[Slice], list[list[Any]]]:
    out, skipped = [], []
    for lab, g in _otm(df).groupby("expiry", sort=False):
        g = g.sort_values("K")
        T = float(g["T"].iloc[0])
        if len(g) < p["min_points"]:
            skipped.append([lab, f"only {len(g)} out-of-the-money quotes; need {p['min_points']}"])
            continue
        k, iv = g["k"].to_numpy(), g["iv"].to_numpy()
        f = svi_fit(k, iv**2 * T)
        if not f["ok"]:
            skipped.append([lab, "SVI fit failed"])
            continue
        out.append(Slice(lab, T, float(g["F"].iloc[0]), k, iv, f))
    out.sort(key=lambda s: s.T)
    return out, skipped


def vol_rmse(s: Slice) -> float:
    return float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(s.k, *s.par()), 0) / s.T) - s.iv) ** 2)))


def butterfly_check(s: Slice, extension: float, n_grid: int) -> dict[str, Any]:
    k0, k1 = float(s.k.min()), float(s.k.max())
    grid = np.linspace(k0 - extension, k1 + extension, n_grid)
    g = svi_g(grid, *s.par())
    inside = (grid >= k0) & (grid <= k1)
    bad = g < -1e-10
    return {"min_g": float(g.min()), "k_at_min": float(grid[np.argmin(g)]), "n_bad_inside": int((bad & inside).sum()),
            "n_bad_wing": int((bad & ~inside).sum()), "inside": int(inside.sum()), "wing": int((~inside).sum())}


def calendar_check(a: Slice, b: Slice, extension: float, n_grid: int) -> dict[str, Any]:
    lo = max(a.k.min(), b.k.min()) - extension
    hi = min(a.k.max(), b.k.max()) + extension
    if lo >= hi:
        return {"n": 0, "n_bad": 0, "worst": None, "k_worst": None}
    grid = np.linspace(lo, hi, n_grid)
    d = svi_w(grid, *b.par()) - svi_w(grid, *a.par())
    return {"n": n_grid, "n_bad": int((d < -1e-10).sum()), "worst": float(d.min()), "k_worst": float(grid[np.argmin(d)])}


def a_chain_svi(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    prep = prepare_chain(_chain_data(res), p)
    df = with_iv(prep)
    if len(df) == 0:
        raise InsufficientDataError("no quote could be inverted to an implied vol; see the refused list")
    sl, skipped = fit_slices(df, p)
    if not sl:
        raise InsufficientDataError(f"no expiry has {p['min_points']} out-of-the-money implied vols; skipped: {skipped}")
    fit_rows, bf_rows, series = [], [], []
    for s in sl:
        f = s.fit
        lee = f["b"] * (1 + abs(f["rho"])) <= 4.0 / s.T
        fit_rows.append([s.label, s.T, len(s.k), f["a"], f["b"], f["rho"], f["m"], f["s"], f["rmse_w"], vol_rmse(s), f["min_w"], bool(lee)])
        c = butterfly_check(s, p["extension"], p["n_grid"])
        bf_rows.append([s.label, c["min_g"], c["k_at_min"], c["n_bad_inside"], c["inside"], c["n_bad_wing"], c["wing"],
                        "VIOLATION" if (c["n_bad_inside"] or c["n_bad_wing"] or f["min_w"] < 0) else "pass"])
        grid = np.linspace(s.k.min() - p["extension"], s.k.max() + p["extension"], 60)
        series.append(series_block(f"SVI fit vs market, expiry {s.label}",
                           {"fitted implied vol": np.sqrt(np.maximum(svi_w(grid, *s.par()), 0) / s.T)}, x=grid, x_label="ln(K/F)"))
        series.append(series_block(f"Market OTM implied vols, expiry {s.label}", {"market implied vol": s.iv}, x=s.k, x_label="ln(K/F)"))
    cal_rows = []
    for a, b in zip(sl[:-1], sl[1:]):
        c = calendar_check(a, b, p["extension"], p["n_grid"])
        cal_rows.append([a.label, b.label, c["n"], c["n_bad"], c["worst"], c["k_worst"],
                         "no common strike range" if c["n"] == 0 else ("VIOLATION" if c["n_bad"] else "pass")])
    nb = sum(1 for r in bf_rows if r[-1] == "VIOLATION")
    nc = sum(1 for r in cal_rows if r[-1] == "VIOLATION")
    return {
        "tables": [
            table_block("Raw SVI parameters per expiry (total variance w = a + b(rho(k-m) + sqrt((k-m)^2 + s^2)), k = ln(K/F))",
                 ["expiry", "T", "points", "a", "b", "rho", "m", "s", "RMSE (total variance)", "RMSE (implied vol)", "min w",
                  "Lee wing bound b(1+|rho|) <= 4/T"], fit_rows),
            table_block("Butterfly (density) check, Gatheral-Jacquier g(k) >= 0", ["expiry", "min g", "k at min", "violating points in data range",
                                                                            "grid points in data range", "violating points in wings",
                                                                            "grid points in wings", "status"], bf_rows),
            table_block("Calendar-spread check, w(k, T_j) >= w(k, T_i) for consecutive expiries",
                 ["earlier expiry", "later expiry", "grid points", "violations", "worst w(T_j)-w(T_i)", "k at worst", "status"], cal_rows),
            table_block("Expiries not fitted", ["expiry", "reason"], skipped),
            _reject_table(prep.rejects),
        ],
        "series": series,
        "text": prep.notes + [
            CHAIN_TEXT,
            f"Result: butterfly violations in {nb} of {len(bf_rows)} fitted expiries; calendar violations in {nc} of {len(cal_rows)} "
            "consecutive pairs. Violations are reported as found; the fit does not impose no-arbitrage constraints, and nothing is "
            "adjusted to remove them.",
            "SVI is fitted to the out-of-the-money quotes of each expiry independently by unweighted least squares in total variance "
            f"(deterministic multi-start). The wing check extends {p['extension']:g} in ln(K/F) beyond the observed strikes: "
            "violations there are extrapolation artefacts of the parametrisation, not observed quotes.",
            "Raw SVI has a limited number of parameters; a small RMSE does not prove the market surface is arbitrage-free, and a "
            "thin or noisy expiry can make the fit non-identifiable (parameters trade off against each other)."],
    }


def local_vol_grid(a: Slice, b: Slice, n_k: int, max_rmse: float) -> dict[str, Any]:
    """Dupire local vol between two fitted slices; points failing any no-arbitrage test are masked (returned as NaN with a reason)."""
    lo, hi = max(a.k.min(), b.k.min()), min(a.k.max(), b.k.max())
    if lo >= hi:
        return {"n": 0}
    k = np.linspace(lo, hi, n_k)
    wa, wka, wkka = svi_derivs(k, *a.par())
    wb, wkb, wkkb = svi_derivs(k, *b.par())
    ga, gb = svi_g(k, *a.par()), svi_g(k, *b.par())
    dT = b.T - a.T
    dwdT = (wb - wa) / dT
    w, wk, wkk = 0.5 * (wa + wb), 0.5 * (wka + wkb), 0.5 * (wkka + wkkb)
    g = 1.0 - k * wk / w + 0.25 * wk**2 * (-0.25 - 1.0 / w + k**2 / w**2) + 0.5 * wkk
    fit_ok = vol_rmse(a) <= max_rmse and vol_rmse(b) <= max_rmse
    reasons = np.where(ga < 0, "butterfly violated at the earlier slice", "")
    reasons = np.where((reasons == "") & (gb < 0), "butterfly violated at the later slice", reasons)
    reasons = np.where((reasons == "") & ((wa <= 0) | (wb <= 0)), "non-positive total variance", reasons)
    reasons = np.where((reasons == "") & (dwdT <= 0), "calendar spread violated (dw/dT <= 0)", reasons)
    reasons = np.where((reasons == "") & (g <= 0), "interpolated g <= 0", reasons)
    if not fit_ok:
        reasons = np.where(reasons == "", "SVI fit RMSE above max_fit_rmse", reasons)
    good = reasons == ""
    lv = np.full(n_k, np.nan)
    lv[good] = np.sqrt(dwdT[good] / g[good])
    Tm = 0.5 * (a.T + b.T)
    return {"n": n_k, "k": k, "Tm": Tm, "lv": lv, "iv": np.sqrt(np.maximum(w, 0) / Tm), "reasons": reasons,
            "F": a.F * (b.F / a.F) ** ((Tm - a.T) / dT)}


def a_chain_localvol(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    prep = prepare_chain(_chain_data(res), p)
    df = with_iv(prep)
    if len(df) == 0:
        raise InsufficientDataError("no quote could be inverted to an implied vol; see the refused list")
    sl, skipped = fit_slices(df, p)
    if len(sl) < 2:
        raise InsufficientDataError(f"local volatility needs at least two fitted expiries; fitted {len(sl)}; skipped: {skipped}")
    rows, series, summ = [], [], []
    for a, b in zip(sl[:-1], sl[1:]):
        r = local_vol_grid(a, b, p["n_k"], p["max_fit_rmse"])
        if r["n"] == 0:
            summ.append([a.label, b.label, 0, 0, "no common strike range"])
            continue
        ok = np.isfinite(r["lv"])
        summ.append([a.label, b.label, r["n"], int(ok.sum()),
                     "; ".join(sorted({str(x) for x in r["reasons"] if x})) or "all points pass"])
        K = r["F"] * np.exp(r["k"])
        for kk, KK, lv, iv, why in zip(r["k"], K, r["lv"], r["iv"], r["reasons"]):
            rows.append([f"{a.label} - {b.label}", r["Tm"], float(kk), float(KK), None if not np.isfinite(lv) else float(lv), float(iv),
                         why or None])
        series.append(series_block(f"Local vol vs implied vol, T between {a.label} and {b.label}", {"local vol": r["lv"], "implied vol": r["iv"]},
                           x=r["k"], x_label="ln(K/F)"))
    n_pass = sum(1 for r in rows if r[4] is not None)
    return {
        "tables": [
            table_block("Local-vol estimate availability per expiry interval", ["from expiry", "to expiry", "grid points", "points passing all checks",
                                                                         "reasons for masked points"], summ),
            table_block("Dupire local volatility (masked where arbitrage checks fail)",
                 ["interval", "T at mid", "ln(K/F)", "strike K = F(T mid) e^k", "local vol", "implied vol (interpolated)", "why masked"],
                 rows[:MAX_ROWS], f"{n_pass} of {len(rows)} grid points pass"),
            table_block("Expiries not fitted", ["expiry", "reason"], skipped),
            _reject_table(prep.rejects),
        ],
        "series": series,
        "text": prep.notes + [
            CHAIN_TEXT,
            "Local volatility from the fitted SVI surface by Dupire's formula in total variance: sigma_loc^2 = (dw/dT) / g(k, w) with w "
            "linear in T between adjacent expiries, evaluated at the mid maturity, and derivatives in forward log-moneyness at fixed k.",
            "LIMITS: only between the first and last fitted expiry (no extrapolation in T); only on the strike range common to both "
            "slices; a point is shown only if both slices pass the butterfly test there, dw/dT > 0, interpolated g > 0, and both fits "
            "have vol RMSE <= max_fit_rmse. Everything else is masked and the reason is stated; none of it is smoothed or repaired. "
            "The estimate involves a second strike-derivative and a time-derivative of noisy fits, so it is a diagnostic, not a "
            "pricing-grade surface. Piecewise-linear-in-T variance makes the time derivative piecewise constant.",
            f"{n_pass} of {len(rows)} grid points pass."],
    }


# =====================================================================================================================
# registry
# =====================================================================================================================
_WIN = P("window", "int", 21, 2, 1000, description="rolling window in bars")
_RV_COLS = ("Needs a panel selection whose columns include open, high, low and close (names are matched case-insensitively); "
            "rows with a missing value in any of them are dropped and counted.")
_CHAIN_IN = "Input: an uploaded option chain (see the schema in the notes); select the dataset and any two numeric columns (e.g. strike, bid)."

ANALYSES_EXT: list[Analysis] = [
    Analysis("rv_estimators", "Realised volatility: close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang",
             "Five OHLC volatility estimators with the assumptions of each (bias under gaps, drift and discrete sampling) and rolling "
             "volatility. " + _RV_COLS, "panel", 40, [PERIODS, _WIN], a_rv_estimators),
    Analysis("rv_cone", "Volatility cone and realised term structure",
             "Percentile bands of trailing-window realised volatility by horizon and the latest volatility at each horizon (backward "
             "looking, from your history; windows overlap, so long horizons rest on few independent observations). " + _RV_COLS,
             "panel", 60, [PERIODS, _est_param(), P("horizons", "str", "5,10,21,63,126,252", description="comma-separated horizons in bars"),
                           P("bands", "str", "5,25,50,75,95", description="comma-separated percentiles"),
                           P("min_windows", "int", 10, 2, 5000, description="horizons with fewer windows are skipped")], a_rv_cone),
    Analysis("rv_volofvol", "Vol-of-vol of realised volatility",
             "Standard deviation of the log change of rolling realised volatility over non-overlapping windows, with the sampling-noise "
             "floor (a statistic of the series, not a fitted stochastic-volatility parameter). " + _RV_COLS,
             "panel", 120, [PERIODS, _est_param(), _WIN], a_rv_volofvol),
    Analysis("rv_regimes", "Volatility regime table",
             "In-sample quantile bands of rolling realised volatility (low / mid / high) with shares, episodes, durations and one-bar "
             "transition frequencies. Hindsight thresholds: descriptive, not a trading signal. " + _RV_COLS,
             "panel", 80, [PERIODS, _est_param(), _WIN, P("low_q", "float", 1 / 3, 0.01, 0.99), P("high_q", "float", 2 / 3, 0.01, 0.99)],
             a_rv_regimes),
    Analysis("chain_iv", "Option chain: implied vols, smiles, ATM term structure",
             "Black-Scholes implied vols by Brent root-finding from YOUR uploaded chain; arbitrage-violating or un-invertible quotes are "
             "refused with the reason. Smile per expiry and ATM term structure. European model; American quotes carry early-exercise "
             "premium. " + _CHAIN_IN, "panel", 6, CHAIN_PARAMS, a_chain_iv),
    Analysis("chain_parity", "Option chain: put-call parity checks",
             "Parity by strike against bid/ask bounds (or last prices), plus a per-expiry regression recovering the forward and discount "
             "factor implied by the chain. Violations are listed. " + _CHAIN_IN, "panel", 6,
             CHAIN_PARAMS + [P("parity_tol", "float", 1e-4, 0.0, 1.0, description="tolerance as a fraction of spot")], a_chain_parity),
    Analysis("chain_greeks", "Option chain: Black-Scholes Greeks",
             "Analytic delta, gamma, vega, theta, rho, vanna and volga at each quote's own implied vol (sticky-strike; units stated). "
             + _CHAIN_IN, "panel", 6, CHAIN_PARAMS, a_chain_greeks),
    Analysis("chain_svi", "Option chain: SVI fit with butterfly and calendar diagnostics",
             "Raw-SVI fit per expiry to out-of-the-money implied vols, with butterfly (density) and calendar-spread no-arbitrage checks; "
             "violations are reported, not hidden, and the fit is not constrained. " + _CHAIN_IN, "panel", 10, SVI_PARAMS, a_chain_svi),
    Analysis("chain_localvol", "Option chain: Dupire local volatility from the SVI surface",
             "Local volatility between adjacent fitted expiries, shown only where butterfly, calendar and fit-quality checks pass; masked "
             "points carry the reason. Needs at least two expiries; no extrapolation; noisy second-derivative diagnostic. " + _CHAIN_IN,
             "panel", 10, SVI_PARAMS + [P("n_k", "int", 25, 5, 200, description="strike grid points per expiry interval"),
                                        P("max_fit_rmse", "float", 0.01, 1e-6, 1.0, description="largest accepted SVI vol RMSE")],
             a_chain_localvol),
]
