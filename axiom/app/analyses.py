"""Registry of analyses the app can run. Every analysis is computed ONLY from a dataset (or datasets) the user fetched with
their own provider key or uploaded (docs/APP_DATA_POLICY.md rule 5): this module has no data of its own, no defaults that look
like data, and never substitutes anything for missing input.

Conventions
* Inputs are validated; ``min_rows`` is the number of usable observations (after dropping missing values and, for
  return-based analyses, after differencing) the analysis needs. Too few -> ``InsufficientDataError`` with the counts.
* Missing values stay NaN in the stored dataset. An analysis that cannot use NaN drops those observations AND says how many
  (``text`` lines + ``missing`` in the result); it never fills them.
* Every result is reproducible: deterministic given (dataset table hash, params, seed, code version); the provenance lists the
  dataset ids and hashes, the params and the code version.
* Models are fit to the user's data. Results are model output, not data, and not investment advice.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

import axiom
from axiom.app import limits
from axiom.app.security import format_redacted
from axiom.app.state import (
    AppState,
    InsufficientDataError,
    InvalidInputError,
    NoDataError,
    StoredDataset,
    UnavailableError,
)
from axiom.core.codehash import package_hash

CODE_VERSION = f"axiom-{axiom.__version__}+app.{package_hash()[:12]}"
log = logging.getLogger("axiom.app.analyses")
NOT_ASSETS = ("open", "high", "low", "volume")  # never chosen as portfolio assets unless the user names them
FIELD_ANALYSES = ("rv_", "chain_", "microstructure")  # ids whose columns are named fields, not assets
PERCENTILES = "1,5,25,50,75,95,99".split(",")  # percentile levels to report (labels, not data)

# --------------------------------------------------------------------------------------------------------------------
# parameter specs
# --------------------------------------------------------------------------------------------------------------------


def P(name: str, typ: str, default: Any, lo: float | None = None, hi: float | None = None, choices: list | None = None,
      description: str = "") -> dict[str, Any]:
    d: dict[str, Any] = {"name": name, "type": typ, "default": default, "min": lo, "max": hi}
    if choices is not None:
        d["choices"] = choices
    if description:
        d["description"] = description
    return d


def validate_params(spec: list[dict[str, Any]], given: Any) -> dict[str, Any]:
    """Coerce/validate ``given`` against ``spec``; unknown names, wrong types or out-of-range values raise InvalidInputError."""
    given = {} if given is None else given
    if not isinstance(given, dict):
        raise InvalidInputError("params must be an object")
    names = {s["name"] for s in spec}
    unknown = sorted(set(given) - names)
    if unknown:
        raise InvalidInputError(f"unknown parameter(s): {', '.join(map(str, unknown))}; allowed: {', '.join(sorted(names))}")
    out: dict[str, Any] = {}
    for s in spec:
        n, t = s["name"], s["type"]
        v = given.get(n, s["default"])
        if v is None:
            if s.get("default") is not None and not s.get("nullable"):
                raise InvalidInputError(f"parameter {n!r} cannot be null")
            out[n] = None
            continue
        if t == "int":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) != int(v):
                raise InvalidInputError(f"parameter {n!r} must be an integer")
            v = int(v)
        elif t == "float":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise InvalidInputError(f"parameter {n!r} must be a finite number")
            v = float(v)
        elif t == "bool":
            if not isinstance(v, bool):
                raise InvalidInputError(f"parameter {n!r} must be true or false")
        elif t == "str":
            if not isinstance(v, str):
                raise InvalidInputError(f"parameter {n!r} must be a string")
        else:  # pragma: no cover
            raise AssertionError(t)
        if t in ("int", "float"):
            if s.get("min") is not None and v < s["min"]:
                raise InvalidInputError(f"parameter {n!r} must be >= {s['min']}")
            if s.get("max") is not None and v > s["max"]:
                raise InvalidInputError(f"parameter {n!r} must be <= {s['max']}")
        if "choices" in s and v not in s["choices"]:
            raise InvalidInputError(f"parameter {n!r} must be one of {s['choices']}")
        out[n] = v
    return out


def clean(o: Any) -> Any:
    """JSON-safe: numpy -> python, NaN/inf -> None (missing is missing; never a number)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, dt.datetime, dt.date)):
        return pd.Timestamp(o).isoformat()
    if o is pd.NaT:
        return None
    return o


# --------------------------------------------------------------------------------------------------------------------
# resolving inputs from stored datasets
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Resolved:
    """A selected series or panel, still containing NaN, plus what was used."""

    names: list[str]
    frame: pd.DataFrame  # index = DatetimeIndex or RangeIndex; float columns
    datasets: list[StoredDataset]
    notes: list[str]
    has_dates: bool


def _date_index(ds: StoredDataset) -> pd.Series | None:
    df = ds.data
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        return df["date"]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return df[c]
    return None


def numeric_columns(ds: StoredDataset) -> list[str]:
    return [str(c) for c in ds.data.columns
            if pd.api.types.is_numeric_dtype(ds.data[c]) and not pd.api.types.is_bool_dtype(ds.data[c])]


def _column_of(ds: StoredDataset, col: Any) -> pd.Series:
    if not isinstance(col, str) or col not in [str(c) for c in ds.data.columns]:
        raise InvalidInputError(f"column {col!r} not in dataset {ds.id}; numeric columns: {numeric_columns(ds)}")
    s = ds.data[col]
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        raise InvalidInputError(f"column {col!r} is not numeric; numeric columns: {numeric_columns(ds)}")
    return s.astype(float)


def _require_any_data(state: AppState) -> None:
    if len(state.datasets) == 0:
        raise NoDataError("no data: connect a provider and fetch a series, or upload a file, before running an analysis")


def resolve_series(state: AppState, body: dict[str, Any]) -> Resolved:
    _require_any_data(state)
    did = body.get("dataset_id")
    if not isinstance(did, str):
        raise InvalidInputError("dataset_id (string) is required")
    ds = state.datasets.get(did)
    notes: list[str] = []
    col = body.get("column")
    if col is None:
        cols = numeric_columns(ds)
        if len(cols) != 1:
            raise InvalidInputError(f"choose a column; numeric columns: {cols}")
        col = cols[0]
        notes.append(f"column not given: the only numeric column {col!r} was used")
    s = _column_of(ds, col)
    d = _date_index(ds)
    if d is not None:
        if d.duplicated().any():
            raise InvalidInputError("the dataset has duplicate dates; remove them before analysis")
        if d.isna().any():
            raise InvalidInputError("the dataset has missing dates")
        idx = pd.DatetimeIndex(d)
        if not idx.is_monotonic_increasing:
            raise InvalidInputError("dates are not in ascending order; re-upload with sort_by_date or sort the file")
        frame = pd.DataFrame({col: s.to_numpy()}, index=idx)
    else:
        frame = pd.DataFrame({col: s.to_numpy()})
        notes.append("dataset has no date column: observations are used in file order")
    return Resolved([col], frame, [ds], notes, d is not None)


def resolve_panel(state: AppState, body: dict[str, Any], assets: bool = True) -> Resolved:
    """``assets=False``: the analysis reads bar / quote fields by name, so every numeric column is its input."""
    _require_any_data(state)
    notes: list[str] = []
    sel = body.get("series")
    if sel is not None:
        if not isinstance(sel, list) or len(sel) < 2:
            raise InvalidInputError("series must be a list of at least two {dataset_id, column} objects")
        parts, used, seen = [], [], set()
        for item in sel:
            if not isinstance(item, dict):
                raise InvalidInputError("each series entry must be an object {dataset_id, column}")
            did_item = item.get("dataset_id")
            if not isinstance(did_item, str):
                raise InvalidInputError("each series entry requires a string dataset_id")
            ds = state.datasets.get(did_item)
            col = item.get("column")
            if col is None:
                cols = numeric_columns(ds)
                if len(cols) != 1:
                    raise InvalidInputError(f"dataset {ds.id}: choose a column; numeric columns: {cols}")
                col = cols[0]
            s = _column_of(ds, col)
            d = _date_index(ds)
            if d is None:
                raise InvalidInputError(f"dataset {ds.id} has no date column; combining datasets needs dates")
            if d.duplicated().any():
                raise InvalidInputError(f"dataset {ds.id} has duplicate dates")
            if d.isna().any():
                raise InvalidInputError(f"dataset {ds.id} has missing dates")
            idx = pd.DatetimeIndex(d)
            if not idx.is_monotonic_increasing:
                raise InvalidInputError(f"dataset {ds.id} dates are not in ascending order; re-upload with sort_by_date or sort the file")
            name = f"{ds.label}:{col}"
            if name in seen:
                raise InvalidInputError(f"{name} selected twice")
            seen.add(name)
            parts.append(pd.Series(s.to_numpy(), index=idx, name=name))
            if ds not in used:
                used.append(ds)
        union = pd.concat(parts, axis=1, join="outer").sort_index()
        n_union = len(union)
        frame = union
        notes.append(f"datasets aligned on date (outer join, {n_union} dates); non-overlapping dates contain missing values")
        return Resolved(list(frame.columns), frame, used, notes, True)
    did = body.get("dataset_id")
    if not isinstance(did, str):
        raise InvalidInputError("dataset_id (string) and columns (list), or series [{dataset_id, column}...], are required")
    ds = state.datasets.get(did)
    cols = body.get("columns")
    if cols is None:
        numeric = numeric_columns(ds)
        lower = {c.lower() for c in numeric}
        skip = () if not assets else ("volume",) if "close" not in lower else NOT_ASSETS
        cols = [c for c in numeric if c.lower() not in skip]
        left_out = [c for c in numeric if c not in cols]
        notes.append(f"columns not given: all numeric columns used ({len(cols)})"
                     + (f"; not treated as assets: {', '.join(left_out)}" if left_out else ""))
        if len(cols) < 2:
            raise InvalidInputError(f"name the columns to analyse with 'columns' (at least two); numeric columns: {numeric}. "
                                    "Volume and other bar fields are not assets, so they are not chosen automatically.")
    if not isinstance(cols, list) or len(cols) < 2 or not all(isinstance(c, str) for c in cols):
        raise InvalidInputError("columns must be a list of at least two column names")
    if len(set(cols)) != len(cols):
        raise InvalidInputError("duplicate column names selected")
    data = {c: _column_of(ds, c).to_numpy() for c in cols}
    d = _date_index(ds)
    if d is not None:
        if d.duplicated().any() or d.isna().any():
            raise InvalidInputError("the dataset has duplicate or missing dates")
        idx = pd.DatetimeIndex(d)
        if not idx.is_monotonic_increasing:
            raise InvalidInputError("dates are not in ascending order")
        frame = pd.DataFrame(data, index=idx)
    else:
        frame = pd.DataFrame(data)
        notes.append("dataset has no date column: observations are used in file order")
    return Resolved(list(cols), frame, [ds], notes, d is not None)


@dataclass
class Prep:
    """Working data after the declared transformations."""

    values: np.ndarray  # 1-D (series) or 2-D (T x N) float, no NaN
    index: list[str] | None  # ISO dates aligned to values
    names: list[str]
    notes: list[str]
    n_missing: int
    n_raw: int


def _iso(idx: pd.Index, positions: np.ndarray | None = None) -> list[str] | None:
    if not isinstance(idx, pd.DatetimeIndex):
        return None
    ii = idx if positions is None else idx[positions]
    return [t.strftime("%Y-%m-%d") if (t.hour, t.minute, t.second) == (0, 0, 0) else t.isoformat() for t in ii]


def prep_series(res: Resolved, input_kind: str) -> Prep:
    """Drop missing observations (reported) and, for ``price`` / ``level``, convert to log returns / first differences."""
    col = res.names[0]
    s = res.frame[col]
    n_raw = len(s)
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
    n_missing = int((~ok).sum())
    notes = list(res.notes)
    if n_missing:
        notes.append(f"{n_missing} of {n_raw} observations are missing/non-finite in {col!r}: dropped for this computation "
                     "(stored dataset unchanged; returns across a dropped gap span the gap)")
    else:
        notes.append(f"no missing observations in {col!r}")
    x = s.to_numpy()[ok]
    idx = res.frame.index[ok]
    if input_kind == "price":
        if np.any(x <= 0):
            raise InvalidInputError("input_kind 'price' requires strictly positive values (log returns); "
                                    "use input_kind 'level' for differences or 'return' if the column already holds returns")
        v = np.diff(np.log(x))
        idx = idx[1:]
        notes.append("transformation: log returns r_t = ln(P_t / P_{t-1})")
    elif input_kind == "level":
        v = np.diff(x)
        idx = idx[1:]
        notes.append("transformation: first differences x_t - x_{t-1}")
    else:
        v = x
        notes.append("column used as given (assumed to already be returns); no transformation")
    return Prep(v, _iso(idx), [col], notes, n_missing, n_raw)


def prep_panel(res: Resolved, input_kind: str) -> Prep:
    """Listwise deletion of rows with any missing value (reported), then simple returns if ``price``."""
    f = res.frame
    n_raw = len(f)
    ok = f.notna().all(axis=1).to_numpy() & np.isfinite(f.to_numpy()).all(axis=1)
    n_missing = int((~ok).sum())
    notes = list(res.notes)
    if n_missing:
        notes.append(f"{n_missing} of {n_raw} rows have a missing value in at least one selected column: rows dropped "
                     "for this computation (stored data unchanged)")
    x = f.to_numpy()[ok]
    idx = f.index[ok]
    if input_kind == "price":
        if np.any(x <= 0):
            raise InvalidInputError("input_kind 'price' requires strictly positive values")
        v = x[1:] / x[:-1] - 1.0
        idx = idx[1:]
        notes.append("transformation: simple returns P_t / P_{t-1} - 1 per column")
    else:
        v = x
        notes.append("columns used as given (assumed to be simple returns)")
    return Prep(v, _iso(idx), list(res.names), notes, n_missing, n_raw)


def _need(n: int, minimum: int, what: str) -> None:
    if n < minimum:
        raise InsufficientDataError(f"{what}: {n} usable observations after cleaning, at least {minimum} required")


def _tab(title: str, columns: list[str], rows: list[list[Any]], note: str = "") -> dict[str, Any]:
    t = {"title": title, "columns": columns, "rows": rows}
    if note:
        t["note"] = note
    return t


def _kv(title: str, d: dict[str, Any], note: str = "") -> dict[str, Any]:
    return _tab(title, ["name", "value"], [[k, v] for k, v in d.items()], note)


def _ser(title: str, cols: dict[str, Any], dates: list[str] | None = None, x: Any = None, x_label: str = "") -> dict[str, Any]:
    s: dict[str, Any] = {"title": title, "columns": cols}
    if dates is not None:
        s["dates"] = dates
    if x is not None:
        s["x"] = x
        s["x_label"] = x_label
    return s


# --------------------------------------------------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------------------------------------------------

INPUT_KIND = P("input_kind", "str", "price", choices=["price", "return", "level"],
               description="price: log returns are computed; return: column already holds returns; level: first differences")
SEED = P("seed", "int", 0, 0, 2**31 - 1, description="seed for every stochastic step (EM starts, Monte Carlo)")
PERIODS = P("periods_per_year", "int", 252, 1, 100000, description="annualisation factor (252 for daily data)")


def _ljung_box(r: np.ndarray, lags: int) -> tuple[np.ndarray, float, float]:
    n = len(r)
    rc = r - r.mean()
    denom = float(np.dot(rc, rc))
    acf = np.array([float(np.dot(rc[k:], rc[:-k]) / denom) for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(acf**2 / (n - np.arange(1, lags + 1))))
    return acf, q, float(stats.chi2.sf(q, lags))


def a_describe(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    r = pr.values
    _need(len(r), 30, "descriptive statistics")
    lags = min(p["acf_lags"], len(r) // 4)
    desc = {
        "n": len(r), "mean": r.mean(), "std": r.std(ddof=1), "skewness": stats.skew(r), "excess_kurtosis": stats.kurtosis(r),
        "min": r.min(), "max": r.max(),
    }
    for q in PERCENTILES:
        desc[f"p{q}"] = float(np.percentile(r, float(q)))
    jb = stats.jarque_bera(r)
    desc["jarque_bera"] = float(jb.statistic)
    desc["jarque_bera_pvalue"] = float(jb.pvalue)
    desc["ann_mean"] = float(r.mean() * p["periods_per_year"])
    desc["ann_vol"] = float(r.std(ddof=1) * math.sqrt(p["periods_per_year"]))
    acf, q1, p1 = _ljung_box(r, lags)
    acf2, q2, p2 = _ljung_box(r**2, lags)
    raw = res.frame[res.names[0]].to_numpy()
    lvl = {"n_observations": pr.n_raw, "n_missing": pr.n_missing, "first": float(np.nanmin(raw[:1])) if np.isfinite(raw[0]) else None,
           "min": float(np.nanmin(raw)), "max": float(np.nanmax(raw))}
    return {
        "tables": [
            _kv(f"Summary of {pr.names[0]} ({'log returns' if p['input_kind'] == 'price' else p['input_kind']})", desc),
            _kv("Raw column", lvl),
            _tab("Autocorrelation", ["lag", "acf returns", "acf squared returns"],
                 [[k + 1, acf[k], acf2[k]] for k in range(lags)]),
            _kv("Ljung-Box", {"lags": lags, "Q returns": q1, "p-value returns": p1, "Q squared returns": q2,
                              "p-value squared returns": p2},
                "H0: no autocorrelation up to the stated lag; squared returns test volatility clustering."),
        ],
        "series": [
            _ser("Returns", {pr.names[0]: r}, pr.index, x=None if pr.index else list(range(len(r)))),
            _ser("Cumulative sum of returns", {pr.names[0]: np.cumsum(r)}, pr.index, x=None if pr.index else list(range(len(r)))),
        ],
        "text": pr.notes,
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def a_volatility(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.econometrics.garch import ewma_variance, fit_garch

    pr = prep_series(res, p["input_kind"])
    r = pr.values
    _need(len(r), 250, "volatility models")
    y = 100.0 * r  # percent units keep the likelihood well scaled
    s2e = ewma_variance(y, p["lam"])
    fit = fit_garch(y, kind="garch", dist=p["dist"])
    ann = math.sqrt(p["periods_per_year"]) / 100.0
    fc = np.sqrt(fit.forecast_variance(p["horizon"])) * ann
    par = fit.params
    names = fit.names
    tab = _tab("GARCH(1,1) estimates (returns scaled to percent)", ["parameter", "estimate", "robust s.e."],
               [[n, par[n], float(fit.se_robust[i])] for i, n in enumerate(names)])
    dg = {"log-likelihood": fit.loglik, "AIC": fit.aic, "BIC": fit.bic, "persistence alpha+beta": fit.persistence,
          "converged": fit.converged, "parameters at bounds": ", ".join(fit.boundary) or "none", "n": fit.n}
    try:
        dg["unconditional annualised vol"] = math.sqrt(fit.uncond_var) * ann
    except Exception:
        dg["unconditional annualised vol"] = None
    lb = _ljung_box(fit.std_resid**2, min(20, len(r) // 5))
    dg["Ljung-Box p-value, squared standardised residuals"] = lb[2]
    x = None if pr.index else list(range(len(r)))
    return {
        "tables": [tab, _kv("Fit diagnostics", dg),
                   _kv("EWMA", {"lambda": p["lam"], "last annualised vol": float(np.sqrt(s2e[-1]) * ann)},
                       "RiskMetrics EWMA variance sigma2_t = lam sigma2_{t-1} + (1-lam) r_{t-1}^2.")],
        "series": [
            _ser("Annualised conditional volatility", {"EWMA": np.sqrt(s2e) * ann, "GARCH(1,1)": np.sqrt(fit.sigma2) * ann},
                 pr.index, x=x),
            _ser("GARCH annualised volatility forecast (steps ahead)", {"vol": fc}, x=list(range(1, p["horizon"] + 1)),
                 x_label="steps ahead"),
        ],
        "text": pr.notes + ["Conditional volatilities are model estimates; GARCH is a fitted analogy to clustering in this series, "
                            "not a statement about the market."],
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def a_regimes(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.econometrics.regime_switching import fit_markov_switching

    pr = prep_series(res, p["input_kind"])
    r = pr.values
    _need(len(r), 200, "Markov-switching regimes")
    y = 100.0 * r
    m = fit_markov_switching(y, K=p["n_regimes"], switch="both", seed=p["seed"], n_starts=p["n_starts"], se=False)
    K = m.K
    ann = math.sqrt(p["periods_per_year"]) / 100.0
    erg, dur = m.ergodic, m.durations
    regimes = _tab("Regimes (ordered by mean; returns in percent)",
                   ["regime", "mean %", "std %", "ann. vol", "ergodic prob.", "expected duration"],
                   [[k, m.mu[k], math.sqrt(m.sigma2[k]), math.sqrt(m.sigma2[k]) * ann * 100.0, erg[k], dur[k]] for k in range(K)])
    trans = _tab("Transition matrix P[i][j] = P(next = j | now = i)", ["from \\ to"] + [f"to {j}" for j in range(K)],
                 [[f"from {i}"] + [m.P[i, j] for j in range(K)] for i in range(K)])
    sm = m.smooth
    state = np.argmax(sm, axis=1)
    x = None if pr.index else list(range(len(r)))
    return {
        "tables": [regimes, trans, _kv("Fit", {"log-likelihood": m.loglik, "AIC": m.aic, "BIC": m.bic, "converged": m.converged,
                                               "n": m.n, "variance floor hit": m.floor_hit})],
        "series": [_ser("Smoothed regime probabilities", {f"P(regime {k})": sm[:, k] for k in range(K)}, pr.index, x=x),
                   _ser("Most likely regime", {"regime": state}, pr.index, x=x)],
        "text": pr.notes + ["Regimes are labels a Gaussian mixture-with-memory assigns to this series; they are model-based, "
                            "in-sample (smoothed) and not a forecast."],
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def a_var_es(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.risk.var_es import (
        acerbi_szekely_z2,
        christoffersen_cc,
        evt_var_es,
        fit_t,
        hist_var_es,
        normal_var_es,
        rolling_forecasts,
        t_var_es,
    )

    pr = prep_series(res, p["input_kind"])
    r = pr.values
    w = p["window"]
    _need(len(r), w + 100, f"VaR/ES back-test with window {w}")
    pl = p["p"]
    fc = rolling_forecasts(r, pl, p["method"], window=w, step=p["step"])
    losses = -r[fc.pos]
    hits = losses > fc.var
    cc = christoffersen_cc(hits, pl)
    z2 = acerbi_szekely_z2(losses, fc.var, fc.es, pl)
    bt = _kv(f"Back-test of rolling 1-day {p['method']} VaR/ES at tail prob. {pl}", {
        "out-of-sample days": int(len(hits)), "violations": int(hits.sum()), "expected violations": len(hits) * pl,
        "non-converged rolling fits": fc.meta.get("n_nonconverged_fits", 0),
        "violation rate": float(hits.mean()),
        "Kupiec POF LR": cc["pof"]["lr"], "Kupiec p-value": cc["pof"]["pvalue"],
        "Christoffersen independence LR": cc["ind"]["lr"], "Christoffersen independence p-value": cc["ind"]["pvalue"],
        "conditional coverage LR": cc["lr"], "conditional coverage p-value": cc["pvalue"],
        "Acerbi-Szekely Z2 (0 under correct ES; >0 = underestimated)": z2},
        "Losses are -returns. Small p-values reject correct coverage / independence of violations.")
    last = -r[-w:]
    nxt: dict[str, Any] = {}
    for name, f in (("historical", lambda: hist_var_es(last, pl)),
                    ("normal", lambda: normal_var_es(float(last.mean()), float(last.std(ddof=1)), pl)),
                    ("student-t", lambda: (lambda d, lo, sc: t_var_es(d, lo, sc, pl))(*fit_t(last))),
                    ("EVT (POT, 95% threshold)", lambda: evt_var_es(last, pl))):
        try:
            v, e = f()
            nxt[name] = [v, e]
        except Exception as exc:  # reported, never replaced
            nxt[name] = [None, None]
            nxt[name + " error"] = str(exc)[:160]
    rows = [[k, v[0], v[1]] for k, v in nxt.items() if isinstance(v, list)]
    errs = [f"{k}: {v}" for k, v in nxt.items() if not isinstance(v, list)]
    dates = None if pr.index is None else [pr.index[i] for i in fc.pos]
    return {
        "tables": [bt, _tab(f"Next-day VaR / ES from the last {w} observations (loss fraction)", ["method", "VaR", "ES"], rows)],
        "series": [_ser("Realised loss vs forecast VaR / ES", {"loss": losses, "VaR": fc.var, "ES": fc.es}, dates,
                        x=None if dates else list(range(len(losses)))),
                   _ser("VaR violations (1 = loss exceeded VaR)", {"violation": hits.astype(int)}, dates,
                        x=None if dates else list(range(len(losses))))],
        "text": pr.notes + errs + ([f"model-meta: {fc.meta}"] if fc.meta else []),
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def a_evt(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.risk.evt import fit_pot, gpd_qq, hill_estimator

    pr = prep_series(res, p["input_kind"])
    r = pr.values
    _need(len(r), 500, "EVT tail fit")
    losses = -r if p["tail"] == "loss" else r
    f = fit_pot(losses, quantile=p["threshold_quantile"])
    if f.n_u < 30:
        raise InsufficientDataError(f"only {f.n_u} exceedances above the threshold; need >= 30: lower threshold_quantile or add data")
    pl = p["p"]
    if pl >= f.zeta:
        raise InvalidInputError(f"p={pl} must be below the exceedance fraction {f.zeta:.4f}; lower threshold_quantile")
    lo, hi = f.var_ci(pl)
    fit = {"threshold u": f.u, "n": f.n, "exceedances": f.n_u, "xi (shape)": f.xi, "xi s.e.": f.se_xi, "beta (scale)": f.beta,
           "beta s.e.": f.se_beta, f"VaR at p={pl}": f.var(pl), "VaR 95% CI low": lo, "VaR 95% CI high": hi,
           f"ES at p={pl}": f.es(pl), "return level (1 in 1000 obs.)": f.return_level(1000.0) if 1 / 1000 < f.zeta else None}
    k = f.n_u
    try:
        hxi, hse = hill_estimator(losses, k)
        fit["Hill xi (k = exceedances)"] = hxi
        fit["Hill s.e."] = hse
    except ValueError as exc:
        fit["Hill xi (k = exceedances)"] = None
        fit["Hill note"] = str(exc)
    stab = []
    for q in np.arange(0.85, 0.981, 0.02):
        try:
            g = fit_pot(losses, quantile=float(q))
            if g.n_u >= 25:
                stab.append([float(q), g.u, g.n_u, g.xi, g.se_xi])
        except Exception:
            continue
    exc = losses[losses > f.u] - f.u
    qm, qe = gpd_qq(exc, f.xi, f.beta)
    return {
        "tables": [_kv(f"GPD peaks-over-threshold fit ({p['tail']} tail)", fit,
                       "xi > 0 = heavy (power-law) tail. Hill and POT agree only when the tail is Pareto-like."),
                   _tab("Threshold stability (xi should be flat if the GPD holds)", ["quantile", "u", "exceedances", "xi", "xi s.e."], stab)],
        "series": [_ser("GPD QQ plot of exceedances", {"empirical excess": qe, "model quantile": qm}, x=list(range(len(qe))),
                        x_label="order statistic")],
        "text": pr.notes + ["The fitted tail is a model of this sample's extremes; extrapolation beyond its largest observation "
                            "is unverified."],
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def _timesfm_unavailable_reason(license_ok: bool) -> str | None:
    if not license_ok:
        return ("unavailable: TimesFM weights are under a non-commercial licence; set timesfm_license_acknowledged=true "
                "to confirm you accept it")
    try:
        from axiom.forecasting.timesfm_wrapper import weights_available
    except Exception as exc:
        return f"unavailable: timesfm wrapper cannot be imported ({type(exc).__name__}: {str(exc)[:120]})"
    try:
        import timesfm3  # noqa: F401
    except Exception as exc:
        return f"unavailable: the timesfm package is not importable ({type(exc).__name__}: {str(exc)[:120]})"
    if not weights_available():
        return "unavailable: TimesFM checkpoint is not in the local model cache (no network download is attempted)"
    return None


def a_forecast(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.forecasting.baselines import AR, LEVELS, Drift, Naive, NaiveEmpQ

    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
    n_missing = int((~ok).sum())
    y = s.to_numpy()[ok]
    notes = list(res.notes)
    notes.append(f"{n_missing} missing observation(s) dropped for this computation" if n_missing else "no missing observations")
    idx = res.frame.index[ok]
    if p["log"]:
        if np.any(y <= 0):
            raise InvalidInputError("log=true needs strictly positive values")
        y = np.log(y)
        notes.append("series modelled in natural logs")
    H, ho = p["horizon"], p["holdout"]
    _need(len(y), 60 + ho, "forecasting")
    models: dict[str, Any] = {"naive": Naive(), "drift": Drift(), "naive_empq": NaiveEmpQ(), "ar_aic": AR(pmax=5)}
    unavailable: list[dict[str, str]] = []
    if p["use_timesfm"]:
        reason = _timesfm_unavailable_reason(p["timesfm_license_acknowledged"])
        if reason:
            unavailable.append({"model": "timesfm", "reason": reason})
        else:
            try:
                from axiom.forecasting.timesfm_wrapper import TimesFMForecaster

                models["timesfm"] = TimesFMForecaster(license_acknowledged=True, local_files_only=True, context_len=min(len(y), 1024))
            except Exception as exc:
                unavailable.append({"model": "timesfm", "reason": f"unavailable: {type(exc).__name__}: {str(exc)[:160]}"})
    q_idx = (0, len(LEVELS) // 2, len(LEVELS) - 1)

    def run(m: Any, hist: np.ndarray, h: int):
        return m.forecast(hist, h)

    fcs: dict[str, Any] = {}
    evals = []
    for name, m in list(models.items()):
        try:
            if ho:
                f_ho = run(m, y[:-ho], ho)
                act = y[-ho:]
                err = act - f_ho.point
                pin = np.mean([np.mean(np.maximum(t * (act - f_ho.quantiles[:, i]), (t - 1) * (act - f_ho.quantiles[:, i])))
                               for i, t in enumerate(LEVELS)])
                cov = float(np.mean((act >= f_ho.quantiles[:, q_idx[0]]) & (act <= f_ho.quantiles[:, q_idx[2]])))
                evals.append([name, float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2))), float(pin), cov])
            fcs[name] = run(m, y, H)
        except Exception as exc:
            models.pop(name)
            unavailable.append({"model": name, "reason": f"failed: {type(exc).__name__}: {str(exc)[:160]}"})
    last_dt = res.frame.index[ok][-1] if res.has_dates else None
    fut_dates = None
    if last_dt is not None and len(idx) > 2:
        step = pd.Series(idx[1:] - idx[:-1]).median()
        fut_dates = [(last_dt + step * (k + 1)).strftime("%Y-%m-%d") for k in range(H)]
        notes.append("future dates are approximate: last date + median spacing of the history (no calendar applied)")
    ser = []
    tail_n = min(len(y), 120)
    ser.append(_ser("History (tail)", {col: y[-tail_n:]}, _iso(idx[-tail_n:]), x=None if res.has_dates else list(range(tail_n))))
    for name, f in fcs.items():
        ser.append(_ser(f"Forecast: {name} (median and 10%-90% band)",
                        {"median": f.point, "q10": f.quantiles[:, q_idx[0]], "q90": f.quantiles[:, q_idx[2]]},
                        fut_dates, x=None if fut_dates else list(range(1, H + 1)), x_label="steps ahead"))
    tabs = []
    if evals:
        tabs.append(_tab(f"Hold-out evaluation (forecast the last {ho} observations from the data before them)",
                         ["model", "MAE", "RMSE", "mean pinball loss", "80% band coverage"], evals,
                         "One window only: a small-sample comparison, not evidence a model is better."))
    tabs.append(_tab("Unavailable / failed models", ["model", "reason"], [[u["model"], u["reason"]] for u in unavailable])
                if unavailable else _tab("Unavailable / failed models", ["model", "reason"], [["(none)", ""]]))
    return {
        "tables": tabs,
        "series": ser,
        "unavailable": unavailable,
        "text": notes + [f"{u['model']}: {u['reason']}" for u in unavailable],
        "missing": {"n_missing": n_missing, "n_observations": len(s)},
    }


def _perf(net: np.ndarray, periods: int) -> dict[str, Any]:
    from axiom.backtest.engine import performance_stats

    return performance_stats(net, periods=periods)


def a_portfolio(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.portfolio.hrp import hrp_weights
    from axiom.portfolio.optimizers import cov_estimate, min_variance

    pr = prep_panel(res, p["input_kind"])
    R = pr.values
    T, N = R.shape
    if N > 50:
        raise InvalidInputError("at most 50 columns")
    n_tr = int(T * p["train_fraction"])
    _need(n_tr, max(60, 2 * N), "portfolio construction (training sample)")
    _need(T - n_tr, 20, "portfolio construction (out-of-sample)")
    tr, te = R[:n_tr], R[n_tr:]
    cov = cov_estimate(tr, p["cov"])
    W = {"equal_weight (1/N)": np.full(N, 1.0 / N), "min_variance (long-only)": min_variance(cov, long_only=True),
         "hrp": hrp_weights(cov)["w"]}
    per = p["periods_per_year"]
    wt = _tab("Weights (fitted on the training sample only)", ["asset"] + list(W), [[pr.names[i]] + [float(w[i]) for w in W.values()]
                                                                             for i in range(N)])
    rows = []
    cum: dict[str, Any] = {}
    for nm, w in W.items():
        for lab, X in (("in-sample", tr), ("out-of-sample", te)):
            st = _perf(X @ w, per)
            rows.append([nm, lab, st["n"], st["ann_return_arith"], st["ann_vol"], st["sharpe"], st["max_drawdown"]])
        cum[nm] = np.cumprod(1.0 + te @ w)
    dates = None if pr.index is None else pr.index[n_tr:]
    return {
        "tables": [wt, _tab("Performance (constant weights, rebalanced every period, no costs)",
                            ["method", "sample", "n", "ann. return (arith.)", "ann. vol", "Sharpe", "max drawdown"], rows,
                            f"Training rows {n_tr}, out-of-sample rows {T - n_tr}; covariance estimator: {p['cov']}. "
                            "Short out-of-sample windows make Sharpe differences statistically weak."),
                   _kv("Split", {"train rows": n_tr, "test rows": T - n_tr, "assets": N,
                                 "train end": (pr.index[n_tr - 1] if pr.index else None)})],
        "series": [_ser("Out-of-sample wealth (start = 1)", cum, dates, x=None if dates else list(range(T - n_tr)))],
        "text": pr.notes + ["Weights use only data before the split (no look-ahead)."],
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


def a_rmt(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.rmt.core import absorption_ratio, inverse_participation_ratio, mp_edges, mp_pdf, sample_corr

    pr = prep_panel(res, p["input_kind"])
    R = pr.values
    T, N = R.shape
    if N < 3 or N > 300:
        raise InvalidInputError("RMT needs between 3 and 300 columns")
    _need(T, max(60, N), "RMT eigen-spectrum (need rows >= columns so that q = N/T <= 1)")
    if np.any(R.std(0, ddof=1) == 0):
        raise InvalidInputError("a selected column is constant after cleaning")
    q = N / T
    C = sample_corr(R)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    lo, hi = mp_edges(q)
    n_out = int((w > hi).sum())
    hist, edges = np.histogram(w, bins=min(40, max(8, N // 2)), density=True)
    cen = 0.5 * (edges[1:] + edges[:-1])
    ip = inverse_participation_ratio(V)
    tab = _kv("Marchenko-Pastur comparison", {
        "rows T": T, "columns N": N, "q = N/T": q, "MP lower edge": lo, "MP upper edge": hi,
        "eigenvalues above upper edge": n_out, "largest eigenvalue": float(w[0]),
        "variance share of top 1": absorption_ratio(w, 1), f"variance share of top {max(1, n_out)}": absorption_ratio(w, max(1, n_out)),
        "IPR of top eigenvector (about 3/N = delocalised)": float(ip[0]), "3/N": 3.0 / N})
    return {
        "tables": [tab],
        "series": [_ser("Sample-correlation eigenvalues (descending)", {"eigenvalue": w, "MP upper edge": np.full(N, hi)},
                        x=list(range(1, N + 1)), x_label="rank"),
                   _ser("Eigenvalue density vs Marchenko-Pastur", {"empirical density": hist, "MP density": mp_pdf(cen, q)},
                        x=cen, x_label="eigenvalue")],
        "text": pr.notes + ["MP edge assumes i.i.d. observations with finite variance; heavy tails and volatility clustering "
                            "push eigenvalues past it even for unstructured data."],
        "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
    }


# ---------------------------------------------------------------------------------------------- paper trading (rules + costs)
RULES = ["buy_hold", "sma_cross", "momentum", "mean_reversion"]


def _sma(x: np.ndarray, n: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def rule_positions(prices: np.ndarray, rule: str, fast: int, slow: int, lookback: int, z_entry: float,
                   allow_short: bool) -> np.ndarray:
    """Target position decided at the CLOSE of bar t using prices[: t + 1] only (so it is held over bar t+1)."""
    n = len(prices)
    pos = np.zeros(n)
    if rule == "buy_hold":
        pos[:] = 1.0
    elif rule == "sma_cross":
        if fast >= slow:
            raise InvalidInputError("fast must be smaller than slow")
        a, b = _sma(prices, fast), _sma(prices, slow)
        ok = np.isfinite(b)
        pos[ok] = np.where(a[ok] > b[ok], 1.0, -1.0 if allow_short else 0.0)
    elif rule == "momentum":
        ok = np.arange(n) >= lookback
        mom = np.full(n, np.nan)
        mom[lookback:] = prices[lookback:] / prices[:-lookback] - 1.0
        pos[ok] = np.where(mom[ok] > 0, 1.0, -1.0 if allow_short else 0.0)
    elif rule == "mean_reversion":
        m = _sma(prices, lookback)
        sd = pd.Series(prices).rolling(lookback).std(ddof=0).to_numpy()
        z = np.where(sd > 0, (prices - m) / np.where(sd > 0, sd, 1.0), 0.0)
        cur = 0.0
        for t in range(lookback - 1, n):
            if z[t] < -z_entry:
                cur = 1.0
            elif z[t] > z_entry:
                cur = -1.0 if allow_short else 0.0
            elif abs(z[t]) < 0.25 * z_entry:
                cur = 0.0
            pos[t] = cur
    else:
        raise InvalidInputError(f"unknown rule {rule!r}")
    return pos


def paper_trade(prices: np.ndarray, rule: str, *, fast: int = 20, slow: int = 100, lookback: int = 60, z_entry: float = 1.5,
                allow_short: bool = False, cost_bps: float = 5.0, slippage_bps: float = 0.0, periods: int = 252) -> dict[str, Any]:
    """Vectorised paper trade (NO real orders). Position set at close t earns the return of bar t+1; every unit of turnover
    pays ``cost_bps + slippage_bps`` basis points of traded notional. Returns arrays and stats (all computed from ``prices``)."""
    pr = np.asarray(prices, dtype=float)
    if pr.ndim != 1 or not np.all(np.isfinite(pr)) or np.any(pr <= 0):
        raise InvalidInputError("prices must be a finite, strictly positive 1-D series")
    ret = pr[1:] / pr[:-1] - 1.0
    pos = rule_positions(pr, rule, fast, slow, lookback, z_entry, allow_short)
    held = pos[:-1]  # position held over bar t+1 decided at close t
    prev = np.concatenate([[0.0], held[:-1]])
    turnover = np.abs(held - prev)
    cost = turnover * (cost_bps + slippage_bps) * 1e-4
    gross = held * ret
    net = gross - cost
    return {"gross": gross, "net": net, "benchmark": ret, "position": held, "turnover": turnover, "cost": cost,
            "stats_net": _perf(net, periods), "stats_benchmark": _perf(ret, periods),
            "n_trades": int((turnover > 0).sum()), "total_turnover": float(turnover.sum()), "total_cost": float(cost.sum())}


PAPER_PARAMS = [
    P("rule", "str", "sma_cross", choices=RULES),
    P("fast", "int", 20, 2, 500, description="sma_cross: fast window"),
    P("slow", "int", 100, 3, 2000, description="sma_cross: slow window"),
    P("lookback", "int", 60, 2, 1000, description="momentum / mean_reversion lookback"),
    P("z_entry", "float", 1.5, 0.1, 6.0, description="mean_reversion entry z-score"),
    P("allow_short", "bool", False),
    P("cost_bps", "float", 5.0, 0.0, 500.0, description="commission per unit traded notional, basis points"),
    P("slippage_bps", "float", 2.0, 0.0, 500.0, description="assumed slippage per unit traded notional, basis points"),
    PERIODS,
]


def paper_result(res: Resolved, p: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
    n_missing = int((~ok).sum())
    px = s.to_numpy()[ok]
    idx = res.frame.index[ok]
    warm = max(p["slow"] if p["rule"] == "sma_cross" else p["lookback"], 2)
    _need(len(px), warm + 60, f"paper trading of rule {p['rule']}")
    out = paper_trade(px, p["rule"], fast=p["fast"], slow=p["slow"], lookback=p["lookback"], z_entry=p["z_entry"],
                      allow_short=p["allow_short"], cost_bps=p["cost_bps"], slippage_bps=p["slippage_bps"],
                      periods=p["periods_per_year"])
    dates = _iso(idx[1:])
    x = None if dates else list(range(len(out["net"])))
    sn, sb = out["stats_net"], out["stats_benchmark"]
    tab = _tab("Performance", ["metric", "rule (net of costs)", "buy and hold (no costs)"],
               [[k, sn[k], sb[k]] for k in ("n", "ann_return_arith", "cagr", "ann_vol", "sharpe", "sharpe_se_hac", "max_drawdown", "hit_rate")])
    act = _kv("Activity and costs", {"rule": p["rule"], "position changes": out["n_trades"], "total turnover (units)": out["total_turnover"],
                                    "total cost (fraction of capital)": out["total_cost"],
                                    "cost + slippage (bps per unit traded)": p["cost_bps"] + p["slippage_bps"],
                                    "gross cumulative return": float(np.prod(1 + out["gross"]) - 1),
                                    "net cumulative return": float(np.prod(1 + out["net"]) - 1),
                                    "buy-and-hold cumulative return": float(np.prod(1 + out["benchmark"]) - 1)})
    result = {
        "tables": [tab, act],
        "series": [_ser("Equity (start = 1)", {"rule net": np.cumprod(1 + out["net"]), "rule gross": np.cumprod(1 + out["gross"]),
                                                "buy and hold": np.cumprod(1 + out["benchmark"])}, dates, x=x),
                   _ser("Position held over each bar", {"position": out["position"]}, dates, x=x)],
        "text": list(res.notes) + [f"{n_missing} missing price(s) dropped for this computation" if n_missing else "no missing prices",
                                   "Signals use data up to the close of bar t and trade over bar t+1 (no look-ahead). "
                                   "Paper trade: no real orders; fills at the close price +/- the stated costs; "
                                   "a past replay on a user-supplied series is not evidence of future performance."],
        "missing": {"n_missing": n_missing, "n_observations": len(s)},
    }
    return result, out


def a_paper(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    return paper_result(res, p)[0]


# --------------------------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    id: str
    title: str
    description: str
    kind: str  # "series" | "panel"
    min_rows: int
    params: list[dict[str, Any]]
    fn: Callable[[Resolved, dict[str, Any]], dict[str, Any]]

    def meta(self) -> dict[str, Any]:
        inp = {"name": "series" if self.kind == "series" else "panel", "kind": self.kind, "min_rows": self.min_rows}
        if self.kind == "panel":
            inp["min_columns"] = 2
        return {"id": self.id, "title": self.title, "description": self.description, "inputs": [inp], "params": self.params}


class _PackDict(dict):
    """Dict that imports extension packs on first read, so pack modules may import axiom.app.strategy etc. without import cycles."""

    def __init__(self, base: dict, loader_name: str) -> None:
        super().__init__(base)
        self._loader_name = loader_name
        self._loading = False
        self._loaded = False
        self._lock = threading.RLock()

    def _ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded or self._loading:
                return
            self._loading = True
            try:
                globals()[self._loader_name](self)
                self._loaded = True
            finally:
                self._loading = False

    def __getitem__(self, k):
        self._ensure()
        return super().__getitem__(k)

    def __contains__(self, k):
        self._ensure()
        return super().__contains__(k)

    def __iter__(self):
        self._ensure()
        return super().__iter__()

    def __len__(self):
        self._ensure()
        return super().__len__()

    def get(self, k, d=None):
        self._ensure()
        return super().get(k, d)

    def keys(self):
        self._ensure()
        return super().keys()

    def values(self):
        self._ensure()
        return super().values()

    def items(self):
        self._ensure()
        return super().items()


_SEED_PARAM = SEED
_BASE_ANALYSES: dict[str, Analysis] = {a.id: a for a in [
    Analysis("describe", "Descriptive statistics and returns",
             "Moments, tails, percentiles, normality and autocorrelation of the returns of one series.", "series", 30,
             [INPUT_KIND, PERIODS, P("acf_lags", "int", 20, 1, 100)], a_describe),
    Analysis("volatility", "Volatility: EWMA and GARCH(1,1)",
             "RiskMetrics EWMA and a QML GARCH(1,1) fit with robust standard errors, diagnostics and a variance forecast.",
             "series", 250, [INPUT_KIND, PERIODS, P("lam", "float", 0.94, 0.5, 0.999), P("dist", "str", "normal", choices=["normal", "t"]),
                             P("horizon", "int", 10, 1, 250)], a_volatility),
    Analysis("regimes", "Markov-switching regimes",
             "Gaussian Markov-switching model (mean and variance) fit by EM + ML; smoothed regime probabilities.", "series", 200,
             [INPUT_KIND, PERIODS, SEED, P("n_regimes", "int", 2, 2, 3), P("n_starts", "int", 3, 1, 12)], a_regimes),
    Analysis("var_es", "VaR / ES with Kupiec and Christoffersen back-tests",
             "Rolling one-day VaR and ES (historical, normal, GARCH-normal or filtered historical) back-tested on your data.",
             "series", 350,
             [INPUT_KIND, P("p", "float", 0.05, 0.005, 0.2, description="tail probability (0.05 = 95% VaR)"),
              P("method", "str", "hist", choices=["hist", "normal", "garch_n", "fhs"]),
              P("window", "int", 250, 100, 5000), P("step", "int", 21, 5, 252, description="GARCH refit interval")], a_var_es),
    Analysis("evt", "Extreme-value tail fit (GPD / POT)",
             "Generalised Pareto fit to exceedances, tail VaR/ES with a confidence interval, Hill estimate, threshold stability.",
             "series", 500,
             [INPUT_KIND, P("tail", "str", "loss", choices=["loss", "gain"]), P("threshold_quantile", "float", 0.95, 0.8, 0.99),
              P("p", "float", 0.01, 0.0005, 0.1)], a_evt),
    Analysis("forecast", "Forecasts: baselines and TimesFM",
             "Naive, drift, empirical-quantile and AR baselines with a hold-out check; TimesFM only if its weights are present "
             "locally (otherwise reported as unavailable with the reason).", "series", 60,
             [P("horizon", "int", 10, 1, 120), P("holdout", "int", 10, 0, 120), P("log", "bool", False),
              P("use_timesfm", "bool", True), P("timesfm_license_acknowledged", "bool", False,
                                                 description="confirm the non-commercial TimesFM licence")], a_forecast),
    Analysis("portfolio", "Portfolio construction (1/N, min-variance, HRP)",
             "Weights fit on the first part of a user-chosen panel, evaluated on the rest.", "panel", 100,
             [INPUT_KIND, PERIODS, P("train_fraction", "float", 0.6, 0.3, 0.9), P("cov", "str", "lw", choices=["sample", "lw", "clip"])],
             a_portfolio),
    Analysis("rmt", "Random-matrix eigen-spectrum",
             "Eigenvalues of the sample correlation matrix against the Marchenko-Pastur noise band.", "panel", 60,
             [INPUT_KIND], a_rmt),
    Analysis("paper_backtest", "Paper-trading backtest of simple rules",
             "Replay buy-and-hold, SMA cross, momentum or mean-reversion rules over your series with costs; no real orders.",
             "series", 100, PAPER_PARAMS, a_paper),
]}


def _load_extension_modules(target: dict) -> None:
    """Analysis packs live in ``axiom/app/analyses_<pack>.py`` and expose ``ANALYSES_EXT: list[Analysis]``.

    They are discovered at import time so that independent packs never edit this file.  A broken pack raises (it is never skipped
    silently), and a duplicate analysis id is an error.
    """
    import importlib
    import pkgutil

    import axiom.app as _pkg

    for mod in sorted(m.name for m in pkgutil.iter_modules(_pkg.__path__) if m.name.startswith("analyses_")):
        ext = getattr(importlib.import_module(f"axiom.app.{mod}"), "ANALYSES_EXT", [])
        for a in ext:
            if dict.__contains__(target, a.id):
                raise RuntimeError(f"duplicate analysis id {a.id!r} from {mod}")
            dict.__setitem__(target, a.id, a)


ANALYSES: dict[str, Analysis] = _PackDict(_BASE_ANALYSES, "_load_extension_modules")


def list_meta() -> list[dict[str, Any]]:
    return [a.meta() for a in ANALYSES.values()]


def dataset_provenance(ds: StoredDataset) -> dict[str, Any]:
    return {**ds.provenance, "dataset_id": ds.id, "label": ds.label, "table_sha256": ds.table_sha256}


def guarded(what: str, state: AppState, fn: Callable, *args: Any) -> Any:
    """Run a computation; a failure on the user's data is a 422 (logged with a redacted traceback), never a 500."""
    try:
        return fn(*args)
    except (InvalidInputError, InsufficientDataError, UnavailableError, NoDataError, KeyError):
        raise
    except MemoryError:
        raise limits.TooLargeError(f"{what}: not enough memory for this input") from None
    except (ArithmeticError, ValueError, TypeError, IndexError, RuntimeError, np.linalg.LinAlgError) as exc:
        log.warning("%s failed on user data\n%s", what, format_redacted(exc, state.keys.scrub))
        raise InvalidInputError(f"{what}: the computation failed on this data ({type(exc).__name__}). Check for constant, "
                                "collinear, non-finite or extreme values, or too few distinct observations.") from None


def run_analysis(state: AppState, analysis_id: str, body: dict[str, Any]) -> dict[str, Any]:
    a = ANALYSES.get(analysis_id)
    if a is None:
        raise KeyError(analysis_id)
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    _require_any_data(state)
    params = validate_params(a.params, body.get("params"))
    res = resolve_series(state, body) if a.kind == "series" else resolve_panel(state, body, assets=not a.id.startswith(FIELD_ANALYSES))
    limits.check_size(a.id, len(res.frame), len(res.names), params, a.kind == "panel")
    result = clean(guarded(a.id, state, a.fn, res, params))
    prov = [dataset_provenance(d) for d in res.datasets]
    prov.append({
        "kind": "analysis", "analysis": a.id, "params": params, "columns": res.names,
        "dataset_ids": [d.id for d in res.datasets], "dataset_sha256": [d.provenance["sha256"] for d in res.datasets],
        "table_sha256": [d.table_sha256 for d in res.datasets], "code_version": CODE_VERSION,
        "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "note": "model output computed only from the dataset(s) above; not market data",
    })
    return {"result": result, "provenance": clean(prov)}
