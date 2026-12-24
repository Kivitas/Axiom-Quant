"""Workstation extras (docs/APP_API.md addendum 2026-11-27): chart annotations, watchlists, resampling, comparison, report builder.

Policy (docs/APP_DATA_POLICY.md) is unchanged:
* Nothing here creates market data. A *resample* aggregates a dataset the user already loaded into coarser bars and says so in the
  derived dataset's provenance (parent id + hash + transformation); it refuses to upsample and never invents finer bars.
* *Annotations* (drawings) and *watchlists* are small local files under ``$AXIOM_HOME``; a watchlist holds provider + symbol + asset
  class only (any other field, e.g. a price, is rejected), and annotations hold the user's own anchors (date label + price) and text.
* *Comparison* series are model output computed from the datasets named in the request (percent change rebased to 100, ratio,
  OLS-beta spread) and list those datasets' provenance.
* *Reports* combine saved research (already free of raw provider rows) into one document; simulation sections keep their watermark.
All files are written atomically (mode 0600) under ids validated against strict patterns before any path is built.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
import threading
import uuid
from typing import Any

import numpy as np
import pandas as pd

import axiom
from axiom.app import branding, indicators, limits, saves
from axiom.app.kernel import CODE_VERSION, clean, dataset_provenance, date_index, series_block, table_block
from axiom.app.saves import SAVE_MARKER, _atomic_write, axiom_home, esc, md_block, md_text, safe_result
from axiom.app.serialization import preview_rows
from axiom.app.state import AppState, InsufficientDataError, InvalidInputError
from axiom.data.providers import PROVIDERS

log = logging.getLogger("axiom.app.extras")
_STORE_LOCK = threading.RLock()  # serialises read-modify-write and count-then-create on the local files


class NotFoundError(KeyError):
    """A local annotation / watchlist / report file does not exist."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _read_json(p: Any) -> Any:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NotFoundError(p.stem) from None
    except (OSError, ValueError, RecursionError):
        raise NotFoundError(f"{p.stem} (unreadable)") from None
    if not isinstance(d, dict):
        raise NotFoundError(f"{p.stem} (unreadable)")
    return d


def _write_json(p: Any, obj: Any, limit: int) -> int:
    data = json.dumps(clean(obj), ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    if len(data) > limit:
        raise InvalidInputError(f"the file would be {len(data) / 1e6:.2f} MB; the limit is {limit / 1e6:.2f} MB")
    _atomic_write(p, data)
    return len(data)


def _clean_text(v: Any, field: str, max_len: int, required: bool = False) -> str:
    """User text: a string without control characters (newlines become spaces). It is only ever rendered as text, never as markup."""
    if v is None:
        v = ""
    if not isinstance(v, str):
        raise InvalidInputError(f"{field} must be a string")
    v = re.sub(r"[\r\n\t]+", " ", v).strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in v):
        raise InvalidInputError(f"{field} contains control characters")
    if len(v) > max_len:
        raise InvalidInputError(f"{field} is too long (max {max_len} characters)")
    if required and not v:
        raise InvalidInputError(f"{field} is required")
    return v


# ================================================================================================ annotations
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
ANN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
ANN_T_RE = re.compile(r"^[0-9A-Za-z:+\-. T/]{1,40}$")
ANN_TWO_POINT = ("trend", "rect", "fib", "measure")
ANN_ONE_POINT = ("hline", "vline", "text")
ANN_TYPES = ANN_TWO_POINT + ANN_ONE_POINT


def _n_points(typ: str) -> int:
    return len(ANN_TWO_POINT[:1]) + 1 if typ in ANN_TWO_POINT else len(ANN_ONE_POINT[:1])
ANN_COLORS = ("c1", "c2", "c3", "c4", "c5", "c6", "text", "amber")
MAX_ANN = 500
MAX_ANN_TEXT = 280
MAX_ANN_BYTES = 512 * 1024
MAX_ANN_FILES = 2000
ANN_FORMAT = "axiom-annotations/1"


def annotations_dir() -> Any:
    return axiom_home() / "annotations"


def _ann_path(sha: Any) -> Any:
    if not isinstance(sha, str) or not SHA_RE.fullmatch(sha):
        raise InvalidInputError("sha256 must be 64 lowercase hex characters (the dataset's provenance sha256)")
    root = annotations_dir().resolve()
    p = (root / f"{sha}.json").resolve()
    if p.parent != root:
        raise InvalidInputError("invalid sha256")
    return p


def validate_annotations(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        raise InvalidInputError("annotations must be a list")
    if len(items) > MAX_ANN:
        raise InvalidInputError(f"too many annotations (max {MAX_ANN})")
    out, seen = [], set()
    for k, a in enumerate(items):
        where = f"annotation {k + 1}"
        if not isinstance(a, dict):
            raise InvalidInputError(f"{where} must be an object")
        extra = sorted(set(a) - {"id", "type", "points", "text", "color"})
        if extra:
            raise InvalidInputError(f"{where}: unknown field(s) {', '.join(map(str, extra))}")
        aid, typ = a.get("id"), a.get("type")
        if not isinstance(aid, str) or not ANN_ID_RE.fullmatch(aid):
            raise InvalidInputError(f"{where}: id must match [A-Za-z0-9_-]{{1,40}}")
        if aid in seen:
            raise InvalidInputError(f"{where}: duplicate id {aid!r}")
        seen.add(aid)
        if typ not in ANN_TYPES:
            raise InvalidInputError(f"{where}: type must be one of {sorted(ANN_TYPES)}")
        pts = a.get("points")
        if not isinstance(pts, list) or len(pts) != _n_points(typ):
            raise InvalidInputError(f"{where}: a {typ} needs exactly {_n_points(typ)} point(s)")
        clean_pts = []
        for q in pts:
            if not isinstance(q, dict) or set(q) != {"t", "p"}:
                raise InvalidInputError(f"{where}: each point is {{t, p}}")
            t, p = q["t"], q["p"]
            if not isinstance(t, str) or not ANN_T_RE.fullmatch(t):
                raise InvalidInputError(f"{where}: point t must be a date/time label (letters, digits, - : . + space; max 40)")
            if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or abs(float(p)) > 1e15:
                raise InvalidInputError(f"{where}: point p must be a finite number")
            clean_pts.append({"t": t, "p": float(p)})
        row: dict[str, Any] = {"id": aid, "type": typ, "points": clean_pts}
        if typ == "text":
            row["text"] = _clean_text(a.get("text"), f"{where}: text", MAX_ANN_TEXT, required=True)
        elif a.get("text") not in (None, ""):
            raise InvalidInputError(f"{where}: only text notes carry text")
        color = a.get("color")
        if color is not None:
            if color not in ANN_COLORS:
                raise InvalidInputError(f"{where}: color must be one of {list(ANN_COLORS)}")
            row["color"] = color
        out.append(row)
    return out


def get_annotations(sha: str) -> dict[str, Any]:
    p = _ann_path(sha)
    try:
        d = _read_json(p)
    except NotFoundError:
        return {"sha256": sha, "annotations": [], "updated_at": None}
    return {"sha256": sha, "annotations": d.get("annotations", []), "updated_at": d.get("updated_at")}


def put_annotations(sha: str, items: Any) -> dict[str, Any]:
    p = _ann_path(sha)
    anns = validate_annotations(items)
    d = annotations_dir()
    with _STORE_LOCK:
        if not p.exists() and d.is_dir() and sum(1 for _ in d.glob("*.json")) >= MAX_ANN_FILES:
            raise InvalidInputError(f"too many annotation files (max {MAX_ANN_FILES}); delete some drawings first")
        doc = {"format": ANN_FORMAT, "sha256": sha, "updated_at": _now(), "annotations": anns}
        _write_json(p, doc, MAX_ANN_BYTES)
    return {"sha256": sha, "annotations": anns, "updated_at": doc["updated_at"]}


def delete_annotations(sha: str) -> dict[str, Any]:
    p = _ann_path(sha)
    with _STORE_LOCK:
        existed = p.exists()
        if existed:
            p.unlink()
    return {"deleted": sha, "existed": existed}


# ================================================================================================ watchlists
WL_ID_RE = re.compile(r"^wl_[A-Za-z0-9_-]{1,70}$")
WL_SYMBOL_RE = re.compile(r"^[A-Za-z0-9._^:/=+\- ]{1,64}$")
WL_CLASSES = ("stock", "etf", "index", "crypto", "fx", "commodity", "macro")
MAX_WL = 50
MAX_WL_ITEMS = 200
MAX_WL_BYTES = 128 * 1024


def watchlists_dir() -> Any:
    return axiom_home() / "watchlists"


def _wl_path(wid: Any) -> Any:
    if not isinstance(wid, str) or not WL_ID_RE.fullmatch(wid):
        raise InvalidInputError("invalid watchlist id")
    root = watchlists_dir().resolve()
    p = (root / f"{wid}.json").resolve()
    if p.parent != root:
        raise InvalidInputError("invalid watchlist id")
    return p


def validate_items(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list) or len(items) > MAX_WL_ITEMS:
        raise InvalidInputError(f"items must be a list of at most {MAX_WL_ITEMS} entries")
    out, seen = [], set()
    for k, it in enumerate(items):
        where = f"item {k + 1}"
        if not isinstance(it, dict):
            raise InvalidInputError(f"{where} must be an object")
        extra = sorted(set(it) - {"provider", "symbol", "asset_class"})
        if extra:  # a watchlist never holds market data: no prices, no numbers, nothing but the three fields
            raise InvalidInputError(f"{where}: unknown field(s) {', '.join(map(str, extra))}; a watchlist holds provider, symbol "
                                    "and asset_class only (never prices or other market data)")
        prov, sym, ac = it.get("provider"), it.get("symbol"), it.get("asset_class")
        if not isinstance(prov, str) or prov not in PROVIDERS:
            raise InvalidInputError(f"{where}: provider must be one of {sorted(PROVIDERS)}")
        if not isinstance(sym, str) or not WL_SYMBOL_RE.fullmatch(sym.strip()):
            raise InvalidInputError(f"{where}: symbol must be 1-64 characters of letters, digits and . _ ^ : / = + - space")
        if ac is not None and not isinstance(ac, str):
            raise InvalidInputError(f"{where}: asset_class must be one of {list(WL_CLASSES)} or empty")
        if ac in ("", None):
            ac = None
        elif ac not in WL_CLASSES:
            raise InvalidInputError(f"{where}: asset_class must be one of {list(WL_CLASSES)} or empty")
        key = (prov, sym.strip(), ac)
        if key in seen:
            raise InvalidInputError(f"{where}: duplicate entry {prov}:{sym.strip()}")
        seen.add(key)
        out.append({"provider": prov, "symbol": sym.strip(), "asset_class": ac})
    return out


def list_watchlists() -> list[dict[str, Any]]:
    d = watchlists_dir()
    out = []
    if d.is_dir():
        for p in d.glob("*.json"):
            if not WL_ID_RE.fullmatch(p.stem):
                continue
            try:
                w = json.loads(p.read_text(encoding="utf-8"))
                row = {k: w[k] for k in ("id", "name", "items", "created_at", "updated_at")}
                if not (isinstance(row["items"], list) and all(isinstance(row[k], str) for k in ("id", "name", "created_at"))):
                    raise ValueError("wrong field types")
                out.append(row)
            except (OSError, ValueError, KeyError, TypeError, RecursionError):
                log.warning("skipping unreadable watchlist file %s", p.name)
    return sorted(out, key=lambda w: (w["created_at"], w["id"]))


def create_watchlist(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    extra = sorted(set(body) - {"name", "items"})
    if extra:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, extra))}")
    name = _clean_text(body.get("name"), "name", 60, required=True)
    items = validate_items(body.get("items", []))
    with _STORE_LOCK:
        if len(list_watchlists()) >= MAX_WL:
            raise InvalidInputError(f"too many watchlists (max {MAX_WL})")
        wid = f"wl_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
        now = _now()
        w = {"id": wid, "name": name, "items": items, "created_at": now, "updated_at": now}
        _write_json(_wl_path(wid), w, MAX_WL_BYTES)
    return w


def update_watchlist(wid: str, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    extra = sorted(set(body) - {"name", "items"})
    if extra:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, extra))}")
    p = _wl_path(wid)
    changes: dict[str, Any] = {}
    if "name" in body:
        changes["name"] = _clean_text(body["name"], "name", 60, required=True)
    if "items" in body:
        changes["items"] = validate_items(body["items"])
    with _STORE_LOCK:
        w = {**_read_json(p), **changes, "updated_at": _now()}
        _write_json(p, w, MAX_WL_BYTES)
    return w


def delete_watchlist(wid: str) -> dict[str, Any]:
    p = _wl_path(wid)
    with _STORE_LOCK:
        if not p.exists():
            raise NotFoundError(wid)
        p.unlink()
    return {"deleted": wid}


# ================================================================================================ resample
# rule -> (kind, nominal seconds, pandas floor frequency or None).  Calendar rules (week, month) use periods.
RESAMPLE_RULES: dict[str, tuple[str, int, str | None]] = {
    "1m": ("fixed", 60, "1min"), "5m": ("fixed", 300, "5min"), "15m": ("fixed", 900, "15min"), "30m": ("fixed", 1800, "30min"),
    "1h": ("fixed", 3600, "1h"), "2h": ("fixed", 7200, "2h"), "4h": ("fixed", 14400, "4h"), "1d": ("fixed", 86400, "1D"),
    "1w": ("week", 7 * 86400, None), "1mo": ("month", 28 * 86400, None),
}
OHLCV_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def _native_seconds(idx: pd.DatetimeIndex) -> float:
    secs = np.diff(idx.to_numpy().astype("datetime64[s]").astype("int64"))
    secs = secs[secs > 0]
    return float(np.median(secs)) if len(secs) else 0.0


def resample_dataset(state: AppState, body: Any) -> dict[str, Any]:
    """Aggregate a stored dataset to coarser bars -> a new DERIVED dataset (never finer bars, never invented rows)."""
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    extra = sorted(set(body) - {"dataset_id", "rule"})
    if extra:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, extra))}")
    rule = body.get("rule")
    if not isinstance(rule, str) or rule not in RESAMPLE_RULES:
        raise InvalidInputError(f"rule must be one of {list(RESAMPLE_RULES)}")
    did = body.get("dataset_id")
    if not isinstance(did, str):
        raise InvalidInputError("dataset_id (string) is required")
    ds = state.datasets.get(did)
    dcol_s = date_index(ds)
    if dcol_s is None:
        raise InvalidInputError("resampling needs a dataset with a date/time column (this one has none)")
    dname = str(dcol_s.name)
    df = ds.data
    ts = pd.DatetimeIndex(dcol_s)
    notes: list[str] = []
    if ts.isna().any() or ts.duplicated().any():
        raise InvalidInputError("the dataset has missing or duplicate dates; fix them before resampling")
    if not ts.is_monotonic_increasing:
        raise InvalidInputError("dates are not in ascending order; re-upload with sort_by_date or sort the file")
    if len(ts) < 2:
        raise InsufficientDataError("resampling needs at least 2 bars")
    if ts.tz is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
        notes.append("timestamps carry a time zone: bars are bucketed on UTC wall-clock time")
    kind, target, freq = RESAMPLE_RULES[rule]
    native = _native_seconds(ts)
    if target <= native:
        raise InvalidInputError(
            f"cannot upsample: the dataset's bar size is about {native:g} s and {rule} is not coarser. Resampling only aggregates "
            "to coarser bars; it never creates finer or additional bars.")
    if kind == "fixed":
        key = ts.floor(freq)
    elif kind == "week":
        key = ts.to_period("W-SUN").start_time  # weeks start on Monday
    else:
        key = ts.to_period("M").start_time
    num = [str(c) for c in df.columns if c != dname and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    dropped = [str(c) for c in df.columns if c != dname and str(c) not in num]
    if not num:
        raise InvalidInputError("the dataset has no numeric columns to aggregate")
    agg: dict[str, str] = {}
    for c in num:
        agg[c] = OHLCV_AGG.get(c.lower(), "last")
    if dropped:
        notes.append(f"non-numeric column(s) dropped: {', '.join(dropped)}")
    others = [c for c in num if c.lower() not in OHLCV_AGG]
    if others:
        notes.append(f"column(s) {', '.join(others)} are not OHLCV: the last value of each bar is kept")
    work = df[num].copy()
    work.index = pd.DatetimeIndex(key)
    g = work.groupby(level=0, sort=True)
    cols = {}
    for c in num:
        if agg[c] == "sum":
            cols[c] = g[c].sum(min_count=1)  # a bar whose volumes are all missing stays missing
        else:
            cols[c] = getattr(g[c], agg[c])()  # first/last skip missing values; max/min ignore them
    out = pd.DataFrame(cols)
    counts = g.size()
    out.insert(0, dname, out.index)
    out = out.reset_index(drop=True)
    first, last = ts[0], ts[-1]
    notes.append(f"the first bar ({pd.Timestamp(out[dname].iloc[0]).isoformat()[:19]}) and last bar may be partial: they contain only "
                 f"the source bars that fall inside the bucket (first {first.isoformat()[:19]}, last {last.isoformat()[:19]})")
    transformations = [f"resampled to {rule} bars (left-labelled by bar start; weeks start Monday, months on the 1st)",
                       "aggregation: " + ", ".join(f"{c}={a}" for c, a in agg.items()),
                       f"{len(df)} source bars -> {len(out)} bars; buckets with no source bars are not created"] + notes
    prov = {
        "parent": {"dataset_id": ds.id, "label": ds.label, "kind": ds.kind, "sha256": ds.provenance.get("sha256"),
                   "table_sha256": ds.table_sha256},
        "origin_kind": ds.provenance.get("origin_kind", ds.kind),
        "transformation": {"type": "resample", "rule": rule, "source_bar_seconds": native, "target_bar_seconds": target,
                           "aggregation": agg, "bucket": "left-labelled bar start (week = Monday start, month = day 1)",
                           "source_bars": int(len(df)), "bars_per_bucket_min": int(counts.min()), "bars_per_bucket_max": int(counts.max())},
        "transformations": transformations, "derived_at": _now(), "code_version": CODE_VERSION,
        "parent_provenance": ds.provenance,
        "note": "Aggregated from the parent dataset only. No finer bars and no additional observations were created.",
    }
    new = state.datasets.add_derived(f"{ds.label} [{rule}]", out, prov)
    return {"dataset_id": new.id, "label": new.label, "columns": [str(c) for c in new.data.columns], "rows": int(new.data.shape[0]),
            "preview_rows": preview_rows(new.data), "provenance": [dataset_provenance(new)]}


# ================================================================================================ compare / overlay / ratio / spread
MAX_COMPARE = 5


def compare(state: AppState, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    items = body.get("datasets")
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_COMPARE:
        raise InvalidInputError(f"datasets must be a list of 2 to {MAX_COMPARE} items {{dataset_id, column?}}")
    frames, labels, dss, seen = [], [], [], set()
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("dataset_id"), str):
            raise InvalidInputError("each item needs a dataset_id")
        res = indicators.load_bars(state, {"dataset_id": it["dataset_id"], "column": it.get("column")})
        limits.check_size("compare", len(res.frame), 1, {}, False)
        if not res.has_dates:
            raise InvalidInputError(f"dataset {it['dataset_id']} has no dates: comparing needs dated data (rows are matched by timestamp)")
        key = (it["dataset_id"], res.names[0])
        if key in seen:
            raise InvalidInputError("the same dataset column was selected twice")
        seen.add(key)
        ds = res.datasets[0]
        frames.append(res.frame["close"].rename(len(frames)))
        lbl = f"{ds.label} [{res.names[0]}]"
        if lbl in labels:
            # Disambiguate earlier collision too if not yet suffixed
            idx_prev = labels.index(lbl)
            labels[idx_prev] = f"{lbl} ({dss[idx_prev].id})"
            lbl = f"{lbl} ({ds.id})"
        labels.append(lbl)
        dss.append(ds)
    both = pd.concat(frames, axis=1, join="inner")
    n_common = len(both)
    both = both.dropna()
    dropped = n_common - len(both)
    if len(both) < 3:
        raise InsufficientDataError(
            f"only {len(both)} timestamp(s) are common to all selected datasets; need at least 3 (rows are matched on exact timestamps)")
    x = both.to_numpy(float)
    if not np.isfinite(x).all() or (x[0] == 0).any():
        raise InvalidInputError("the first common value of a selected series is zero: cannot rebase to 100")
    idx = both.index
    lab = indicators.x_labels(idx)
    series = [series_block(f"Percent change, rebased to 100 at {lab[0]}", {labels[k]: 100.0 * x[:, k] / x[0, k] for k in range(x.shape[1])},
                   dates=lab)]
    tables: list[dict[str, Any]] = []
    text = [f"{len(both)} common timestamps from {lab[0]} to {lab[-1]}; rows are matched on exact timestamps (nothing is interpolated)."]
    if dropped:
        text.append(f"{dropped} common timestamp(s) with a missing value in a selected column were dropped for this comparison.")
    a = x[:, 0]
    ratio, spread, rows = {}, {}, []
    for k in range(1, x.shape[1]):
        b = x[:, k]
        name = f"{labels[0]} / {labels[k]}"
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / b
        ratio[name] = r
        vb = float(np.var(b))
        if vb > 0:
            beta = float(np.cov(a, b, ddof=0)[0, 1] / vb)
            alpha = float(a.mean() - beta * b.mean())
            s = a - beta * b
            resid = a - (alpha + beta * b)
            ss_tot = float(((a - a.mean()) ** 2).sum())
            r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else None
            spread[f"{labels[0]} - {beta:.4g} x {labels[k]}"] = s
            rows.append([f"{labels[0]} vs {labels[k]}", beta, alpha, r2, float(s.mean()), float(s.std(ddof=1)), len(a)])
        else:
            rows.append([f"{labels[0]} vs {labels[k]}", None, None, None, None, None, len(a)])
    series.append(series_block(f"Ratio (first / other) from {lab[0]}", ratio, dates=lab))
    if spread:
        series.append(series_block("Spread: A - beta x B (OLS beta)", spread, dates=lab))
    tables.append(table_block("OLS hedge ratio (A on B, with intercept)", ["pair", "beta", "alpha (not in spread)", "R squared", "spread mean",
                                                                     "spread std", "n"], rows,
                       "beta = cov(A, B) / var(B) over the whole common window (in sample). The spread is A - beta B. Because beta "
                       "uses the entire window it is descriptive, not a tradable signal; a stable-looking spread says nothing about "
                       "cointegration (run a test) or about the future."))
    text.append("Ratio and spread are computed for the first selected series (A) against each of the others (B).")
    prov = [dataset_provenance(d) for d in dss] + [{
        "kind": "compare", "dataset_ids": [d.id for d in dss], "dataset_sha256": [d.provenance["sha256"] for d in dss],
        "table_sha256": [d.table_sha256 for d in dss], "columns": [lb for lb in labels], "common_rows": int(len(both)),
        "dropped_rows": int(dropped), "code_version": CODE_VERSION, "axiom_version": axiom.__version__, "computed_at": _now(),
        "note": "model output computed only from the datasets above; not market data"}]
    return clean({"result": {"tables": tables, "series": series, "text": text}, "labels": labels,
                  "beta": {r[0]: r[1] for r in rows}, "provenance": prov})


# ================================================================================================ reports
RP_ID_RE = re.compile(r"^rp_[A-Za-z0-9_-]{1,80}$")
RP_FORMAT = "axiom-report/1"
MAX_REPORT_SECTIONS = 30
MAX_REPORT_BYTES = 30 * 1024 * 1024
RP_FORMATS = {"json": "application/json", "md": "text/markdown; charset=utf-8", "html": "text/html; charset=utf-8"}


MAX_REPORTS = 200


def reports_dir() -> Any:
    return axiom_home() / "reports"


def _rp_path(rid: Any) -> Any:
    if not isinstance(rid, str) or not RP_ID_RE.fullmatch(rid):
        raise InvalidInputError("invalid report id")
    root = reports_dir().resolve()
    p = (root / f"{rid}.json").resolve()
    if p.parent != root:
        raise InvalidInputError("invalid report id")
    return p


def _section(index: int, sv: dict[str, Any]) -> dict[str, Any]:
    sv = saves.safe_doc(sv)
    sim = sv.get("kind") in saves.SIM_KINDS or bool(sv.get("watermark"))
    return {
        "index": index, "save_id": sv.get("save_id"), "kind": sv.get("kind"), "title": sv.get("title"), "notes": sv.get("notes", ""),
        "saved_at": sv.get("saved_at"), "code_version": sv.get("code_version"), "request": sv.get("request", {}),
        "result": sv["response"]["result"], "sections": sv["response"]["sections"],
        "provenance": sv["provenance"], "notices": sv["notices"], "simulation": sim,
        "watermark": sv.get("watermark"), "watermark_secondary": sv.get("watermark_secondary"), "banner": sv.get("banner"),
        "omitted_raw_data": sv.get("omitted_raw_data", []),
    }


def _safe_report(r: dict[str, Any]) -> dict[str, Any]:
    keys = ("index", "save_id", "kind", "title", "notes", "saved_at", "code_version", "request", "watermark",
            "watermark_secondary", "banner", "simulation")
    sections = [{**dict.fromkeys(keys), **s, "result": safe_result(s.get("result")),
                 "sections": [{**x, "result": safe_result(x.get("result"))} for x in saves._list(s.get("sections")) if isinstance(x, dict)],
                 "provenance": saves._list(s.get("provenance")),
                 "notices": saves._list(s.get("notices"))} for s in saves._list(r.get("sections")) if isinstance(s, dict)]
    head = dict.fromkeys(("title", "report_id", "created_at", "axiom_version", "code_version"), "")
    return {**head, **r, "sections": sections, "notices": saves._list(r.get("notices")),
            "simulation_sections": saves._list(r.get("simulation_sections"))}


def _drop_section_series(rep: dict[str, Any]) -> None:
    """Keep every table and note of a too-large report; replace the bundle sections' series by a statement."""
    for s in rep["sections"]:
        for sec in s["sections"]:
            result = sec.get("result") or {}
            result["series"] = [{"title": x.get("title", ""), "omitted": "left out to keep the report within the size limit; "
                                 "see the saved item"} for x in saves._list(result.get("series")) if isinstance(x, dict)]
    rep["notices"].append("Charts of bundle sections were left out to keep this report within the size limit.")


def create_report(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    extra = sorted(set(body) - {"title", "notes", "save_ids"})
    if extra:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, extra))}")
    title = _clean_text(body.get("title"), "title", 200, required=True)
    notes = body.get("notes") or ""
    if not isinstance(notes, str) or len(notes) > 20000:
        raise InvalidInputError("notes must be a string (max 20000 characters)")
    ids = body.get("save_ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_REPORT_SECTIONS or len(set(map(str, ids))) != len(ids):
        raise InvalidInputError(f"save_ids must be a list of 1 to {MAX_REPORT_SECTIONS} distinct saved-item ids")
    sections = [_section(i + 1, saves.load(saves.validate_id(sid))) for i, sid in enumerate(ids)]
    notices = []
    providers = sorted({p for s in sections for p in saves._provider_names(s["provenance"])})

    if providers:
        notices.append(saves.PROVIDER_NOTICE.format(providers=", ".join(providers)))
    sims = [s["index"] for s in sections if s["simulation"]]
    rid = f"rp_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"
    rep = {"format": RP_FORMAT, "marker": SAVE_MARKER, "header": branding.HEADER, "app": branding.APP_NAME, "developer": branding.DEVELOPER,
           "report_id": rid, "title": title, "notes": notes, "created_at": _now(), "code_version": CODE_VERSION,
           "axiom_version": axiom.__version__, "sections": sections, "notices": notices, "contains_simulation": bool(sims),
           "simulation_sections": sims,
           "raw_data": "No raw provider rows are included: each section carries derived results only.",
           "not_a_dataset": "A report is never data and can never be loaded as a dataset."}
    with _STORE_LOCK:
        d = reports_dir()
        if d.is_dir() and sum(1 for _ in d.glob("*.json")) >= MAX_REPORTS:
            raise InvalidInputError(f"too many reports (max {MAX_REPORTS}); delete some first")
        if len(json.dumps(clean(rep), ensure_ascii=False, indent=1).encode("utf-8")) > MAX_REPORT_BYTES:
            _drop_section_series(rep)
        _write_json(_rp_path(rid), rep, MAX_REPORT_BYTES)
    return {"report_id": rid, "created_at": rep["created_at"], "sections": len(sections)}


def load_report(rid: str) -> dict[str, Any]:
    p = _rp_path(rid)
    try:
        return _read_json(p)
    except NotFoundError:
        raise NotFoundError(f"no report with id {rid!r}") from None


def list_reports() -> list[dict[str, Any]]:
    d = reports_dir()
    out = []
    if d.is_dir():
        for p in d.glob("*.json"):
            if not RP_ID_RE.fullmatch(p.stem):
                continue
            try:
                r = json.loads(p.read_text(encoding="utf-8"))
                row = {"report_id": r["report_id"], "title": r["title"], "created_at": r["created_at"],
                       "sections": len(r["sections"]), "contains_simulation": bool(r.get("contains_simulation"))}
                if not all(isinstance(row[k], str) for k in ("report_id", "title", "created_at")):
                    raise ValueError("wrong field types")
                out.append(row)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                log.warning("skipping unreadable report file %s", p.name)
    return sorted(out, key=lambda r: r["created_at"], reverse=True)


def delete_report(rid: str) -> dict[str, Any]:
    p = _rp_path(rid)
    if not p.exists():
        raise NotFoundError(f"no report with id {rid!r}")
    p.unlink()
    return {"deleted": rid}


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", s.lower()).strip().replace(" ", "-")


def report_md(r: dict[str, Any]) -> bytes:
    r = _safe_report(r)
    L: list[str] = [f"# {branding.HEADER}", "", f"<!-- {SAVE_MARKER} -->", "", f"## {md_text(r['title'])}", "",
                    f"- **Report id:** {md_text(r['report_id'])}", f"- **Created:** {md_text(r['created_at'])}",
                    f"- **AXIOM version:** {md_text(r['axiom_version'])}",
                    f"- **Code version:** {md_text(r['code_version'])}", f"- **Sections:** {len(r['sections'])}", ""]
    if r.get("contains_simulation"):
        L += ["> **" + saves.WATERMARK + "** / **" + saves.WATERMARK_REAL + "**", ">",
              "> Sections " + ", ".join(map(str, r["simulation_sections"])) + " are simulation output. Simulations are not market data; "
              "each carries its own watermark below.", ""]
    if r.get("notes"):
        L += ["### Notes", "", *md_block(r["notes"]), ""]
    L += ["### Table of contents", ""]
    for s in r["sections"]:
        h = f"{s['index']}. {s['title']}"
        L.append(f"{s['index']}. [{md_text(s['title']).replace('[', '(').replace(']', ')')}](#{_slug(h)}) - {md_text(s['kind'])}" + (" (SIMULATION)" if s["simulation"] else ""))
    L.append("")
    for n in r.get("notices", []):
        L += [f"> Notice: {md_text(n)}", ""]
    for s in r["sections"]:
        L += ["---", "", f"## {s['index']}. {md_text(s['title'])}", ""]
        if s["simulation"]:
            wm = s.get("watermark") or saves.WATERMARK
            L += [f"> **{md_text(wm)}**" + (f" / **{md_text(s['watermark_secondary'])}**" if s.get("watermark_secondary") else ""), ">",
                  f"> {md_text(s.get('banner', ''))}", ""]
        L += [f"- **Kind:** {md_text(s['kind'])}", f"- **Saved:** {md_text(s['saved_at'])} (save id {md_text(s['save_id'])})",
              f"- **Code version:** {md_text(s['code_version'])}", ""]
        if s.get("notes"):
            L += ["**Notes:**", "", *md_block(s["notes"]), ""]
        for n in s.get("notices", []):
            L += [f"> Notice: {md_text(n)}", ""]
        L += ["**Parameters (request):**", "", "```json", json.dumps(s["request"], indent=2, ensure_ascii=False), "```", "", "**Provenance:**", ""]
        for p in s["provenance"]:
            L += ["```json", json.dumps(p, indent=2, ensure_ascii=False), "```"]
        res = s.get("result") or {}
        L += ["", "**Results:**", ""]
        L += saves.md_sections(s["sections"])
        for t in res.get("tables", []) or []:
            L += [f"#### {md_text(t.get('title', ''))}", ""]
            cols = [saves._md_cell(c) for c in t.get("columns", [])]
            L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            L += ["| " + " | ".join(saves._md_cell(v) for v in row) + " |" for row in t.get("rows", [])]
            if t.get("note"):
                L += ["", f"_{md_text(t['note'])}_"]
            L.append("")
        for ser in res.get("series", []) or []:
            if ser.get("omitted"):
                L += [f"#### {md_text(ser.get('title', ''))} (omitted: {md_text(ser['omitted'])})", ""]
                continue
            L += [f"#### Series: {md_text(ser.get('title', ''))}", "", "| column | points | missing | first | last | min | max |", "|---|---|---|---|---|---|---|"]
            L += ["| " + " | ".join(saves._md_cell(v) for v in row) + " |" for row in saves._series_stats(ser)]
            L += ["", "_Summary only; the full series is in the JSON export._", ""]
        if res.get("text"):
            L += ["**Notes from the run:**", ""] + [f"- {md_text(t)}" for t in res["text"]] + [""]
        if s["simulation"]:
            L += [f"**{md_text(s.get('watermark') or saves.WATERMARK)}** - {md_text(s.get('banner', ''))}", ""]
    L += ["---", f"{branding.HEADER} - report kept on this computer. {md_text(r.get('raw_data', ''))}"]
    return ("\n".join(L) + "\n").encode("utf-8")


def report_html(r: dict[str, Any]) -> bytes:
    r = _safe_report(r)
    h: list[str] = [
        "<!doctype html>", '<html lang="en"><head><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">",
        f"<title>{esc(r['title'])} - {esc(branding.HEADER)}</title>",
        "<style>body{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}"
        "table{border-collapse:collapse;margin:.5rem 0}td,th{border:1px solid #ccc;padding:.2rem .5rem;text-align:right}"
        "th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}.wm{background:#fff0f0;border:2px solid #c00;color:#900;"
        "padding:.6rem 1rem;margin:1rem 0}.notice{background:#fff8e1;border-left:4px solid #e0a800;padding:.4rem .8rem;margin:.6rem 0}"
        "pre{background:#f6f6f6;padding:.6rem;overflow:auto;white-space:pre-wrap;font-size:12px}.small{color:#666;font-size:12px}"
        "svg{max-width:100%;height:auto}section{border-top:2px solid #ddd;margin-top:2rem;padding-top:.5rem}nav.toc li{margin:.2rem 0}"
        ".tag{font:12px monospace;border:1px solid #999;border-radius:9px;padding:0 .5rem;margin-left:.4rem}"
        ".tag.sim{border-color:#c00;color:#900}</style></head><body>",
        f"<!-- {esc(SAVE_MARKER)} -->", f"<h1>{esc(branding.HEADER)}</h1>", f"<h2>{esc(r['title'])}</h2>",
        f"<ul><li><strong>Report id:</strong> {esc(r['report_id'])}</li><li><strong>Created:</strong> {esc(r['created_at'])}</li>"
        f"<li><strong>AXIOM version:</strong> {esc(r['axiom_version'])}</li><li><strong>Code version:</strong> {esc(r['code_version'])}</li>"
        f"<li><strong>Sections:</strong> {len(r['sections'])}</li></ul>"]
    if r.get("contains_simulation"):
        h.append(f'<div class="wm"><strong>{esc(saves.WATERMARK)}</strong> &middot; <strong>{esc(saves.WATERMARK_REAL)}</strong><br>'
                 f"Sections {esc(', '.join(map(str, r['simulation_sections'])))} are simulation output. Simulations are not market data; "
                 "each one carries its own watermark.</div>")
    if r.get("notes"):
        h.append(f"<h3>Notes</h3><p style=\"white-space:pre-wrap\">{esc(r['notes'])}</p>")
    h += [f'<div class="notice">{esc(n)}</div>' for n in r.get("notices", [])]
    h.append('<nav class="toc" aria-label="Table of contents"><h3>Table of contents</h3><ol>')
    for s in r["sections"]:
        h.append(f'<li><a href="#sec-{s["index"]}">{esc(s["title"])}</a><span class="tag{" sim" if s["simulation"] else ""}">'
                 f'{esc(s["kind"])}{" | SIMULATION" if s["simulation"] else ""}</span></li>')
    h.append("</ol></nav>")
    for s in r["sections"]:
        wm, wm2 = s.get("watermark"), s.get("watermark_secondary")
        mark = (f"{wm} / {wm2}" if wm2 else wm) if wm else (saves.WATERMARK if s["simulation"] else None)
        h.append(f'<section id="sec-{s["index"]}"><h2>{s["index"]}. {esc(s["title"])}</h2>')
        if s["simulation"]:
            h.append(f'<div class="wm"><strong>{esc(wm or saves.WATERMARK)}</strong>' + (f" &middot; <strong>{esc(wm2)}</strong>" if wm2 else "")
                     + f"<br>{esc(s.get('banner', ''))}</div>")
        h.append(f'<p class="small">{esc(s["kind"])} | saved {esc(s["saved_at"])} | save id {esc(s["save_id"])} | code {esc(s["code_version"])}</p>')
        if s.get("notes"):
            h.append(f"<h3>Notes</h3><p style=\"white-space:pre-wrap\">{esc(s['notes'])}</p>")
        h += [f'<div class="notice">{esc(n)}</div>' for n in s.get("notices", [])]
        h.append("<h3>Parameters (request)</h3><pre>" + esc(json.dumps(s["request"], indent=2, ensure_ascii=False)) + "</pre>")
        h.append("<h3>Provenance</h3>" + "".join("<pre>" + esc(json.dumps(p, indent=2, ensure_ascii=False)) + "</pre>" for p in s["provenance"]))
        res = s.get("result") or {}
        h.append("<h3>Results</h3>")
        h += saves.html_sections(s["sections"], mark)
        for t in res.get("tables", []) or []:
            h.append(f"<h4>{esc(t.get('title', ''))}</h4><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in t.get("columns", [])) + "</tr>")
            for row in t.get("rows", []):
                h.append("<tr>" + "".join(f"<td>{esc(saves._num(v))}</td>" for v in row) + "</tr>")
            h.append("</table>")
            if t.get("note"):
                h.append(f'<p class="small">{esc(t["note"])}</p>')
        for ser in res.get("series", []) or []:
            h.append(f"<h4>{esc(ser.get('title', ''))}</h4>")
            h.append(f"<p class=\"small\">{esc('omitted: ' + str(ser['omitted']))}</p>" if ser.get("omitted") else saves._svg(ser, mark))
        if res.get("text"):
            h.append("<h3>Notes from the run</h3><ul>" + "".join(f"<li>{esc(t)}</li>" for t in res["text"]) + "</ul>")
        if s["simulation"]:
            h.append(f'<div class="wm"><strong>{esc(wm or saves.WATERMARK)}</strong><br>{esc(s.get("banner", ""))}</div>')
        h.append("</section>")
    h.append(f'<p class="small">{esc(branding.HEADER)} - report kept on this computer. {esc(r.get("raw_data", ""))}</p></body></html>')
    return "\n".join(h).encode("utf-8")


def export_report(rid: str, fmt: str) -> tuple[bytes, str, str]:
    if fmt not in RP_FORMATS:
        raise InvalidInputError(f"format must be one of {sorted(RP_FORMATS)}")
    r = load_report(rid)
    body = {"json": lambda x: (json.dumps(clean(x), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
            "md": report_md, "html": report_html}[fmt](r)
    return body, RP_FORMATS[fmt], f"axiom-report-{rid}.{fmt}"


__all__ = ["NotFoundError", "get_annotations", "put_annotations", "delete_annotations", "validate_annotations", "create_watchlist",
           "list_watchlists", "update_watchlist", "delete_watchlist", "resample_dataset", "compare", "create_report", "load_report",
           "list_reports", "delete_report", "export_report"]
