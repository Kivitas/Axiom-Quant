"""Technical indicators computed only from a stored dataset (docs/APP_API.md addendum).

Every function takes float arrays and returns arrays of the same length. **Warm-up stays NaN** (never filled). Conventions:

* Windowed indicators (sma, wma, bollinger, donchian, stochastic, rolling_vol) are exact over their window: a window that
  contains a missing value gives NaN.
* Recursive indicators (ema, rsi, atr, adx, macd, obv, vwap) are computed over the *valid* observations only: a bar whose
  inputs are missing outputs NaN and does not update the recursion (nothing is interpolated).
* All indicators at bar t use bars <= t only (causal), so they can drive a strategy without look-ahead.

Math (n = period):
  SMA_t = mean(x_{t-n+1..t});  WMA_t = sum_{i=1..n} i * x_{t-n+i} / (n(n+1)/2)
  EMA: alpha = 2/(n+1); seed EMA_{n-1} = SMA_{n-1}; EMA_t = alpha x_t + (1-alpha) EMA_{t-1}
  Wilder RMA: seed = SMA of the first n values; RMA_t = ((n-1) RMA_{t-1} + x_t) / n
  RSI = 100 - 100/(1+RMA(gain)/RMA(loss)) on close changes (100 if no losses and some gains, 50 if neither)
  MACD = EMA_fast - EMA_slow; signal = EMA(MACD, signal); histogram = MACD - signal
  Bollinger: middle = SMA_n, bands = middle +- k * population std (ddof=0)
  ATR = RMA(TR), TR = max(h-l, |h-c_prev|, |l-c_prev|) (first bar: h-l)
  Stochastic %K = 100 (c - LL_n)/(HH_n - LL_n) (NaN if HH = LL), optionally smoothed; %D = SMA(%K, d_period)
  ADX: +DM/-DM/TR smoothed with Wilder; DI = 100 DM_s/TR_s; DX = 100 |+DI - -DI|/(+DI + -DI); ADX = RMA(DX)
  Donchian: upper = max high_n, lower = min low_n, middle = their mean (windows include the current bar)
  VWAP = cumsum(typical price * volume) / cumsum(volume), typical = (h+l+c)/3 (close if h/l absent), anchored at the
  start of the data or (anchor='day') at each calendar day
  OBV_t = OBV_{t-1} + sign(c_t - c_{t-1}) * volume_t, OBV_0 = 0
  rolling_vol = std(ln(c_t/c_{t-1}) over n returns, ddof=1) * sqrt(periods_per_year)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from axiom.app.analyses import P, Resolved, _date_index, _require_any_data, numeric_columns, validate_params
from axiom.app.state import AppState, InvalidInputError

NAN = float("nan")


# ------------------------------------------------------------------------------------------------ primitives
def _f(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _nan(n: int) -> np.ndarray:
    return np.full(n, NAN)


def _rolling(x: np.ndarray, n: int, fn: Callable[..., np.ndarray]) -> np.ndarray:
    x = _f(x)
    out = _nan(len(x))
    if n < 1:
        raise InvalidInputError("window must be >= 1")
    if len(x) >= n:
        out[n - 1:] = fn(sliding_window_view(x, n), axis=1)
    return out


def _on_valid(fn: Callable[..., Any], *arrays: np.ndarray) -> Any:
    """Run ``fn`` on the rows where every input is finite and scatter the result back (NaN elsewhere)."""
    arrays = tuple(_f(a) for a in arrays)
    ok = np.ones(len(arrays[0]), bool)
    for a in arrays:
        ok &= np.isfinite(a)
    res = fn(*(a[ok] for a in arrays))
    single = isinstance(res, np.ndarray)
    outs = (res,) if single else tuple(res)
    full = []
    for r in outs:
        o = _nan(len(ok))
        o[ok] = r
        full.append(o)
    return full[0] if single else tuple(full)


def sma(x: Any, n: int) -> np.ndarray:
    return _rolling(x, n, np.mean)


def wma(x: Any, n: int) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=float)
    return _rolling(x, n, lambda win, axis: win @ w / w.sum())


def _ema_core(x: np.ndarray, n: int) -> np.ndarray:
    out = _nan(len(x))
    if len(x) < n:
        return out
    a = 2.0 / (n + 1.0)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def _rma_core(x: np.ndarray, n: int) -> np.ndarray:
    out = _nan(len(x))
    if len(x) < n:
        return out
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        if not np.isfinite(x[i]):
            out[i] = out[i - 1]
        elif not np.isfinite(out[i - 1]):
            out[i] = x[i]
        else:
            out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def ema(x: Any, n: int) -> np.ndarray:
    return _on_valid(lambda v: _ema_core(v, n), x)


def rsi(close: Any, n: int = 14) -> np.ndarray:
    def core(c: np.ndarray) -> np.ndarray:
        out = _nan(len(c))
        if len(c) <= n:
            return out
        d = np.diff(c)
        ag = _rma_core(np.maximum(d, 0.0), n)[n - 1:]
        al = _rma_core(np.maximum(-d, 0.0), n)[n - 1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 100.0 - 100.0 / (1.0 + ag / al)
        val = np.where(al == 0.0, np.where(ag > 0.0, 100.0, 50.0), val)
        out[n:] = val
        return out

    return _on_valid(core, close)


def macd(close: Any, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: Any, n: int = 20, k: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid = sma(close, n)
    sd = _rolling(close, n, lambda w, axis: np.std(w, axis=axis, ddof=0))
    return mid + k * sd, mid, mid - k * sd


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    if len(high) == 0:
        return _nan(0)
    pc = np.concatenate([[NAN], close[:-1]])
    tr = np.fmax(np.fmax(high - low, np.abs(high - pc)), np.abs(low - pc))
    tr[0] = high[0] - low[0]
    return tr


def atr(high: Any, low: Any, close: Any, n: int = 14) -> np.ndarray:
    return _on_valid(lambda h, l, c: _rma_core(true_range(h, l, c), n), high, low, close)


def stochastic(high: Any, low: Any, close: Any, k_period: int = 14, d_period: int = 3,
               smooth_k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    hh = _rolling(high, k_period, np.max)
    ll = _rolling(low, k_period, np.min)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 100.0 * (_f(close) - ll) / (hh - ll)
    k[~np.isfinite(k)] = NAN
    if smooth_k > 1:
        k = sma(k, smooth_k)
    return k, sma(k, d_period)


def adx(high: Any, low: Any, close: Any, n: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (+DI, -DI, ADX). +DI/-DI are first defined at bar n, ADX at bar 2n-1."""

    def core(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(h)
        pdi, mdi, ad = _nan(m), _nan(m), _nan(m)
        if m < 2 * n:
            return pdi, mdi, ad
        up, dn = h[1:] - h[:-1], l[:-1] - l[1:]
        pdm = np.where((up > dn) & (up > 0), up, 0.0)
        mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
        tr = true_range(h, l, c)[1:]
        spdm, smdm, str_ = _rma_core(pdm, n), _rma_core(mdm, n), _rma_core(tr, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_, m_ = 100.0 * spdm / str_, 100.0 * smdm / str_
            dx = np.where(p_ + m_ > 0, 100.0 * np.abs(p_ - m_) / (p_ + m_), 0.0)
        dx = np.where(np.isfinite(p_), dx, NAN)
        pdi[1:], mdi[1:] = p_, m_
        ad[1:] = np.concatenate([_nan(n - 1), _rma_core(dx[n - 1:], n)])
        return pdi, mdi, ad

    return _on_valid(core, high, low, close)


def donchian(high: Any, low: Any, n: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    up, lo = _rolling(high, n, np.max), _rolling(low, n, np.min)
    return up, (up + lo) / 2.0, lo


def obv(close: Any, volume: Any) -> np.ndarray:
    def core(c: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.zeros(len(c))
        out[1:] = np.cumsum(np.sign(np.diff(c)) * v[1:])
        return out

    return _on_valid(core, close, volume)


def vwap(high: Any, low: Any, close: Any, volume: Any, groups: np.ndarray | None = None) -> np.ndarray:
    h, l, c, v = _f(high), _f(low), _f(close), _f(volume)
    tp = (h + l + c) / 3.0
    ok = np.isfinite(tp) & np.isfinite(v)
    out = _nan(len(c))
    g = np.zeros(len(c), dtype=int) if groups is None else np.asarray(groups)
    for key in np.unique(g):
        idx = np.where((g == key) & ok)[0]
        cv = np.cumsum(v[idx])
        with np.errstate(divide="ignore", invalid="ignore"):
            out[idx] = np.where(cv > 0, np.cumsum(tp[idx] * v[idx]) / cv, NAN)
    return out


def rolling_vol(close: Any, n: int = 20, periods_per_year: int = 252) -> np.ndarray:
    c = _f(close)
    if len(c) == 0:
        return _nan(0)
    if np.any(c[np.isfinite(c)] <= 0):
        raise InvalidInputError("rolling_vol needs strictly positive prices (log returns)")
    with np.errstate(invalid="ignore"):
        lr = np.concatenate([[NAN], np.diff(np.log(c))])
    return _rolling(lr, n, lambda w, axis: np.std(w, axis=axis, ddof=1)) * math.sqrt(periods_per_year)


# ------------------------------------------------------------------------------------------------ registry
Cols = dict[str, np.ndarray]


@dataclass(frozen=True)
class Indicator:
    id: str
    label: str
    panel: str  # "price" (overlay) | "separate"
    needs: tuple[str, ...]
    params: list[dict[str, Any]]
    fn: Callable[[Cols, np.ndarray | None, dict[str, Any]], dict[str, np.ndarray]]


def _hl(c: Cols) -> tuple[np.ndarray, np.ndarray]:
    return c.get("high", c["close"]), c.get("low", c["close"])


def _period(default: int = 14, lo: int = 1) -> dict[str, Any]:
    return P("period", "int", default, lo, 5000)


INDICATORS: dict[str, Indicator] = {i.id: i for i in [
    Indicator("sma", "SMA", "price", ("close",), [_period(20)], lambda c, d, p: {"sma": sma(c["close"], p["period"])}),
    Indicator("ema", "EMA", "price", ("close",), [_period(20)], lambda c, d, p: {"ema": ema(c["close"], p["period"])}),
    Indicator("wma", "WMA", "price", ("close",), [_period(20)], lambda c, d, p: {"wma": wma(c["close"], p["period"])}),
    Indicator("rsi", "RSI", "separate", ("close",), [_period(14)], lambda c, d, p: {"rsi": rsi(c["close"], p["period"])}),
    Indicator("macd", "MACD", "separate", ("close",),
              [P("fast", "int", 12, 1, 5000), P("slow", "int", 26, 2, 5000), P("signal", "int", 9, 1, 5000)],
              lambda c, d, p: dict(zip(("macd", "signal", "histogram"), macd(c["close"], p["fast"], p["slow"], p["signal"])))),
    Indicator("bollinger", "Bollinger", "price", ("close",), [_period(20, 2), P("k", "float", 2.0, 0.01, 20)],
              lambda c, d, p: dict(zip(("upper", "middle", "lower"), bollinger(c["close"], p["period"], p["k"])))),
    Indicator("atr", "ATR", "separate", ("high", "low", "close"), [_period(14)],
              lambda c, d, p: {"atr": atr(c["high"], c["low"], c["close"], p["period"])}),
    Indicator("stochastic", "Stochastic", "separate", ("high", "low", "close"),
              [P("k_period", "int", 14, 1, 5000), P("d_period", "int", 3, 1, 5000), P("smooth_k", "int", 1, 1, 5000)],
              lambda c, d, p: dict(zip(("%K", "%D"), stochastic(c["high"], c["low"], c["close"], p["k_period"], p["d_period"],
                                                                 p["smooth_k"])))),
    Indicator("adx", "ADX", "separate", ("high", "low", "close"), [_period(14, 2)],
              lambda c, d, p: dict(zip(("+DI", "-DI", "ADX"), adx(c["high"], c["low"], c["close"], p["period"])))),
    Indicator("donchian", "Donchian", "price", ("close",), [_period(20)],
              lambda c, d, p: dict(zip(("upper", "middle", "lower"), donchian(*_hl(c), p["period"])))),
    Indicator("vwap", "VWAP", "price", ("close", "volume"),
              [P("anchor", "str", "all", choices=["all", "day"], description="cumulate from the first bar, or restart each calendar day")],
              lambda c, d, p: {"vwap": vwap(*_hl(c), c["close"], c["volume"], _day_groups(d, p["anchor"]))}),
    Indicator("obv", "OBV", "separate", ("close", "volume"), [], lambda c, d, p: {"obv": obv(c["close"], c["volume"])}),
    Indicator("rolling_vol", "Rolling volatility (annualised)", "separate", ("close",),
              [_period(20, 2), P("periods_per_year", "int", 252, 1, 100000)],
              lambda c, d, p: {"rolling_vol": rolling_vol(c["close"], p["period"], p["periods_per_year"])}),
]}


def _day_groups(dates: np.ndarray | None, anchor: str) -> np.ndarray | None:
    if anchor != "day":
        return None
    if dates is None:
        raise InvalidInputError("vwap anchor='day' needs a dataset with dates")
    return pd.DatetimeIndex(dates).normalize().asi8


def compute(name: str, cols: Cols, dates: np.ndarray | None, params: Any) -> tuple[dict[str, np.ndarray], dict[str, Any], Indicator]:
    ind = INDICATORS.get(name)
    if ind is None:
        raise InvalidInputError(f"unknown indicator {name!r}; available: {sorted(INDICATORS)}")
    p = validate_params(ind.params, params)
    missing = [k for k in ind.needs if k not in cols]
    if missing:
        raise InvalidInputError(f"indicator {name!r} needs column(s) {missing}, which this dataset does not have "
                                f"(found: {sorted(cols)})")
    if name == "macd" and p["fast"] >= p["slow"]:
        raise InvalidInputError("macd: fast must be smaller than slow")
    return ind.fn(cols, dates, p), p, ind


def list_meta() -> list[dict[str, Any]]:
    return [{"id": i.id, "title": i.label, "panel": i.panel, "needs": list(i.needs), "params": i.params} for i in INDICATORS.values()]


# ------------------------------------------------------------------------------------------------ dataset -> bars
OHLCV = ("open", "high", "low", "close", "volume")


def load_bars(state: AppState, body: dict[str, Any]) -> Resolved:
    """Select OHLCV(+V) columns of a stored dataset. Frame columns are renamed to open/high/low/close/volume.

    The close column is ``body['column']`` if given, else a column named 'close', else the only numeric column. Open/high/low/
    volume are used only when the close column is named 'close' and columns with those exact (case-insensitive) names exist.
    """
    _require_any_data(state)
    did = body.get("dataset_id")
    if not isinstance(did, str):
        raise InvalidInputError("dataset_id (string) is required")
    ds = state.datasets.get(did)
    num = numeric_columns(ds)
    lower = {c.lower(): c for c in num}
    col = body.get("column")
    notes: list[str] = []
    if col is None:
        if "close" in lower:
            col = lower["close"]
        elif len(num) == 1:
            col = num[0]
            notes.append(f"column not given: the only numeric column {col!r} was used as the price")
        else:
            raise InvalidInputError(f"choose a column (price); numeric columns: {num}")
    if col not in num:
        raise InvalidInputError(f"column {col!r} is not a numeric column of dataset {ds.id}; numeric columns: {num}")
    data: dict[str, np.ndarray] = {"close": ds.data[col].to_numpy(dtype=float)}
    if col.lower() == "close":
        for k in ("open", "high", "low", "volume"):
            if k in lower:
                data[k] = ds.data[lower[k]].to_numpy(dtype=float)
    notes.append(f"price column {col!r}; other columns used: {sorted(k for k in data if k != 'close') or 'none'}")
    d = _date_index(ds)
    if d is not None:
        if d.duplicated().any() or d.isna().any():
            raise InvalidInputError("the dataset has duplicate or missing dates; fix them before use")
        idx: pd.Index = pd.DatetimeIndex(d)
        if not idx.is_monotonic_increasing:
            raise InvalidInputError("dates are not in ascending order; re-upload with sort_by_date or sort the file")
    else:
        idx = pd.RangeIndex(len(ds.data))
        notes.append("dataset has no date column: observations are used in file order")
    frame = pd.DataFrame(data, index=idx)[[k for k in OHLCV if k in data]]
    return Resolved([col], frame, [ds], notes, d is not None)


def x_labels(index: pd.Index) -> list[str]:
    if isinstance(index, pd.DatetimeIndex):
        return [t.isoformat()[:10] if t.time().isoformat() == "00:00:00" else t.isoformat() for t in index]
    return [str(i) for i in index]
