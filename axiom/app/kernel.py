"""Shared kernel of the app's analyses and simulators: parameter specs, dataset resolution, result blocks, the
``Analysis`` / ``Simulator`` records and pack discovery. It imports no analysis, simulator or route module, so every
pack can import it without an import cycle. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import datetime as dt
import importlib
import logging
import math
import pkgutil
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

import axiom
from axiom.app import catalog, limits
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
log = logging.getLogger("axiom.app.analyses")  # logger name kept from before the split
NOT_ASSETS = ("open", "high", "low", "volume")  # never chosen as portfolio assets unless the user names them
MAX_PATHS_RETURNED = 20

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
    if o is pd.NaT:  # first: NaT is also a datetime instance
        return None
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


def date_index(ds: StoredDataset) -> pd.Series | None:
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


def require_any_data(state: AppState) -> None:
    if len(state.datasets) == 0:
        raise NoDataError("no data: connect a provider and fetch a series, or upload a file, before running an analysis")


def resolve_series(state: AppState, body: dict[str, Any]) -> Resolved:
    require_any_data(state)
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
    d = date_index(ds)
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
    require_any_data(state)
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
            d = date_index(ds)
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
    d = date_index(ds)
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


def iso_dates(idx: pd.Index, positions: np.ndarray | None = None) -> list[str] | None:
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
    return Prep(v, iso_dates(idx), [col], notes, n_missing, n_raw)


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
    return Prep(v, iso_dates(idx), list(res.names), notes, n_missing, n_raw)


def need_rows(n: int, minimum: int, what: str) -> None:
    if n < minimum:
        raise InsufficientDataError(f"{what}: {n} usable observations after cleaning, at least {minimum} required")


def table_block(title: str, columns: list[str], rows: list[list[Any]], note: str = "") -> dict[str, Any]:
    t = {"title": title, "columns": columns, "rows": rows}
    if note:
        t["note"] = note
    return t


def kv_block(title: str, d: dict[str, Any], note: str = "") -> dict[str, Any]:
    return table_block(title, ["name", "value"], [[k, v] for k, v in d.items()], note)


def series_block(title: str, cols: dict[str, Any], dates: list[str] | None = None, x: Any = None, x_label: str = "") -> dict[str, Any]:
    s: dict[str, Any] = {"title": title, "columns": cols}
    if dates is not None:
        s["dates"] = dates
    if x is not None:
        s["x"] = x
        s["x_label"] = x_label
    return s


# --------------------------------------------------------------------------------------------------------------------
# shared parameter specs
# --------------------------------------------------------------------------------------------------------------------

INPUT_KIND = P("input_kind", "str", "price", choices=["price", "return", "level"],
               description="price: log returns are computed; return: column already holds returns; level: first differences")
SEED = P("seed", "int", 0, 0, 2**31 - 1, description="seed for every stochastic step (EM starts, Monte Carlo)")
PERIODS = P("periods_per_year", "int", 252, 1, 100000, description="annualisation factor (252 for daily data)")


# --------------------------------------------------------------------------------------------------------------------
# records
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
        category, shape = catalog.lookup(self.id, self.kind)
        return {"id": self.id, "title": self.title, "description": self.description, "inputs": [inp],
                "params": catalog.with_labels(self.params, self.id), "category": category, "shape": shape}


@dataclass(frozen=True)
class Simulator:
    id: str
    title: str
    description: str
    params: list[dict[str, Any]]
    fn: Callable[[dict[str, Any], int, Resolved | None], dict[str, Any]]
    needs_dataset: bool = False
    accepts_dataset: bool = False
    resolver: Callable[[AppState, dict[str, Any]], Resolved] | None = None  # custom dataset selection (default: one series)
    list_params: dict[str, list[str]] | None = None  # list-of-choices parameters validated outside validate_params

    def meta(self) -> dict[str, Any]:
        lists = [{"name": k, "type": "list", "default": [], "choices": v} for k, v in (self.list_params or {}).items()]
        return {"id": self.id, "title": self.title, "description": self.description, "params": catalog.with_labels(self.params + lists, self.id),
                "needs_dataset": self.needs_dataset, "accepts_dataset": self.accepts_dataset or self.needs_dataset}


# --------------------------------------------------------------------------------------------------------------------
# result helpers, provenance, error guard
# --------------------------------------------------------------------------------------------------------------------

def grid_series(title: str, t: np.ndarray, paths: np.ndarray, n_show: int = MAX_PATHS_RETURNED) -> dict[str, Any]:
    k = min(n_show, paths.shape[0])
    return series_block(title, {f"path {i + 1}": paths[i] for i in range(k)}, x=t, x_label="time")


def index_axis(index: list[str] | None, n: int) -> dict[str, Any]:
    """The x axis of a series block: the dates if there are any, else observation numbers."""
    return {"dates": index} if index else {"x": list(range(n)), "x_label": "observation"}


def indexed_block(title: str, cols: dict[str, Any], index: list[str] | None, n: int) -> dict[str, Any]:
    ax = index_axis(index, n)
    return series_block(title, cols, ax.get("dates"), x=ax.get("x"), x_label=ax.get("x_label", ""))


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


# --------------------------------------------------------------------------------------------------------------------
# pack discovery
# --------------------------------------------------------------------------------------------------------------------


def load_packs(base: dict[str, Any], prefix: str, attr: str, noun: str) -> dict[str, Any]:
    """``base`` plus the ``attr`` list of every ``axiom/app/<prefix>*.py`` module, in module-name order.

    A broken pack raises (it is never skipped silently), and a duplicate id is an error.
    """
    out = dict(base)
    pkg = importlib.import_module("axiom.app")
    for mod in sorted(m.name for m in pkgutil.iter_modules(pkg.__path__) if m.name.startswith(prefix)):
        for item in getattr(importlib.import_module(f"axiom.app.{mod}"), attr, []):
            if item.id in out:
                raise RuntimeError(f"duplicate {noun} id {item.id!r} from {mod}")
            out[item.id] = item
    return out
