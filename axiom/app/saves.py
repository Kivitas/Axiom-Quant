"""Saved research: local files only (``$AXIOM_HOME`` or ``~/.axiom``, then ``saves/<id>.json``). Never a cloud service.

Policy (docs/APP_DATA_POLICY.md, docs/APP_API.md addendum):
* Raw provider rows are NOT saved. Dataset views, ``preview_rows``, series flagged ``raw_data`` and any list that equals a whole
  column of a referenced dataset are replaced by an omission note. ``include_data=true`` is accepted only when every referenced
  dataset is the user's own upload; then the upload's table is stored under ``data``.
* A save of a simulation or strategy test always carries the watermark and the banner (stored, and printed on top of every
  export and inside every exported chart). A save is never a dataset: nothing here touches the dataset store except to *read*
  provenance/columns, no endpoint turns a save into a dataset, and uploads that carry ``SAVE_MARKER`` are refused.
* Every save records the code version and the provenance (dataset ids and hashes, provider, endpoint, retrieved-at).
* Files are written atomically (temp file in the same directory, fsync, ``os.replace``) with mode 0600.
* Save ids are generated here and validated against a strict pattern before any path is built (no path traversal).
* Exports escape all user text (HTML) and contain no script.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import logging
import os
import pathlib
import re
import threading
import uuid
from typing import Any

import numpy as np

import axiom
from axiom.app import branding
from axiom.app.kernel import CODE_VERSION, clean, dataset_provenance
from axiom.app.serialization import to_series
from axiom.app.simlab import BANNER_PURE, BANNER_REAL, WATERMARK, WATERMARK_REAL
from axiom.app.state import AppState, InvalidInputError
from axiom.core.paths import axiom_home

log = logging.getLogger("axiom.app.saves")
_COUNT_LOCK = threading.Lock()

SAVE_FORMAT = "axiom-save/1"
SAVE_MARKER = SAVE_FORMAT  # appears in every export; uploads containing it are refused
KINDS = ("analysis", "simulation", "strategy_test", "research_bundle")
SIM_KINDS = ("simulation", "strategy_test")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
MAX_BYTES = 20 * 1024 * 1024
MAX_SAVES = 500
MAX_NUMERIC_LISTS = 50_000  # numeric lists of 5+ items checked against the raw columns in one save
FORMATS = {"json": "application/json", "md": "text/markdown; charset=utf-8", "html": "text/html; charset=utf-8"}
PROVIDER_NOTICE = ("This save contains output derived from data retrieved from {providers} with your own API key. Redistribution of "
                   "that data or of output derived from it is subject to the provider's terms of service (UNVERIFIED per provider). "
                   "Raw provider rows are not included.")


class SaveNotFoundError(KeyError):
    pass


class SaveTooLargeError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ paths and files
def saves_dir() -> pathlib.Path:
    return axiom_home() / "saves"


def validate_id(save_id: Any) -> str:
    if not isinstance(save_id, str) or not ID_RE.fullmatch(save_id) or save_id in (".", ".."):
        raise InvalidInputError("invalid save id (letters, digits, '_' and '-' only, max 80 characters)")
    return save_id


def _path(save_id: str) -> pathlib.Path:
    sid = validate_id(save_id)
    root = saves_dir().resolve()
    p = (root / f"{sid}.json").resolve()
    if p.parent != root:  # defence in depth: the pattern already excludes separators and dots
        raise InvalidInputError("invalid save id")
    return p


def _atomic_write(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ------------------------------------------------------------------------------------------------ building a save
def _walk_ids(o: Any, out: set[str]) -> None:
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "dataset_id" and isinstance(v, str):
                out.add(v)
            elif k in ("dataset_ids", "datasets") and isinstance(v, list):
                out.update(x for x in v if isinstance(x, str))
                _walk_ids(v, out)
            else:
                _walk_ids(v, out)
    elif isinstance(o, list):
        for v in o:
            _walk_ids(v, out)


def _scrub(o: Any, state: AppState) -> Any:
    if isinstance(o, str):
        return state.keys.scrub(o)
    if isinstance(o, dict):
        return {state.keys.scrub(str(k)): _scrub(v, state) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub(v, state) for v in o]
    return o


def _numlist(v: Any) -> np.ndarray | None:
    """A list of >= 5 numbers/None as a float array (None -> NaN), else None."""
    if not isinstance(v, list) or len(v) < 5:
        return None
    if not all(x is None or (isinstance(x, (int, float)) and not isinstance(x, bool)) for x in v):
        return None
    return np.array([np.nan if x is None else float(x) for x in v], dtype=float)


def strip_raw(o: Any, raw_cols: list[np.ndarray], omitted: list[str], path: str = "") -> Any:
    """Copy of ``o`` with raw dataset content removed (see module docstring); what was removed is appended to ``omitted``."""
    return _strip(o, _RawIndex(raw_cols), omitted, path)


def _strip(o: Any, raw: "_RawIndex", omitted: list[str], path: str) -> Any:
    if isinstance(o, dict):
        if o.get("raw_data") is True and "columns" in o:
            omitted.append(f"{path or 'series'}: series '{o.get('title', '')}' is raw price data")
            return {"title": o.get("title"), "omitted": "raw data (not saved by default)"}
        out = {}
        is_dataset_view = "total_rows" in o and isinstance(o.get("series"), dict)
        for k, v in o.items():
            if k == "preview_rows" or (k == "series" and is_dataset_view):
                omitted.append(f"{path}/{k}: raw rows")
                continue
            out[k] = _strip(v, raw, omitted, f"{path}/{k}")
        return out
    if isinstance(o, list):
        arr = _numlist(o)
        if arr is not None and raw.contains(arr):
            omitted.append(f"{path}: list equal to (part of) a raw dataset column")
            return {"omitted": "raw data (not saved by default)", "length": len(o)}
        return [_strip(v, raw, omitted, f"{path}[]") for v in o]
    return o


def _provider_names(prov: Any) -> list[str]:
    """Provider names named anywhere in ``prov``, following the parent chain of derived datasets."""
    found: set[str] = set()
    todo = list(prov) if isinstance(prov, list) else [prov]
    while todo:
        p = todo.pop()
        if not isinstance(p, dict):
            continue
        if p.get("kind") == "provider" and p.get("provider"):
            found.add(str(p["provider"]))
        todo.append(p.get("parent_provenance"))
    return sorted(found)


_WINDOW = 5  # the shortest list that is compared (see _numlist)
MAX_SCAN_BYTES = 2_000_000_000  # total of the linear searches in one save
_SEPARATOR = np.array([0x7FF8DEADBEEF0001], np.uint64)  # a NaN payload that no canonicalised value has
_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)


def _bits(a: np.ndarray) -> np.ndarray:
    """Bit patterns with one spelling for NaN and for zero, so equal values are equal bytes."""
    a = np.asarray(a, dtype=float) + 0.0
    a[np.isnan(a)] = np.nan
    return a.view(np.uint64)


def _window_hash(v: np.ndarray) -> np.ndarray:
    h = v[: len(v) - _WINDOW + 1].copy()
    for k in range(1, _WINDOW):
        h = h * _MULTIPLIER + v[k : len(v) - _WINDOW + 1 + k]
    return h


class _RawIndex:
    """The raw columns joined into one array, indexed by a hash of every run of ``_WINDOW`` values: finding a list costs a
    binary search instead of a scan of every column."""

    def __init__(self, raw_cols: list[np.ndarray]) -> None:
        self.cols = raw_cols
        self.data: np.ndarray | None = None
        self.bytes: bytes | None = None
        self.seen = 0
        self.scanned = 0

    def contains(self, arr: np.ndarray) -> bool:
        """True if ``arr`` is a contiguous run of one of the columns (NaN matches NaN)."""
        self.seen += 1
        if self.seen > MAX_NUMERIC_LISTS:
            raise InvalidInputError(f"the save holds more than {MAX_NUMERIC_LISTS} numeric lists; save a smaller result")
        if not self.cols:
            return False
        if self.data is None:
            self.data = np.concatenate([x for c in self.cols for x in (_bits(c), _SEPARATOR)])
            if len(self.data) >= _WINDOW:
                h = _window_hash(self.data)
                self.order = np.argsort(h).astype(np.int32)
                self.hashes = h[self.order]
        m, need = len(arr), _bits(arr)
        if m > len(self.data):
            return False
        key = _window_hash(need[:_WINDOW])[0]
        lo, hi = np.searchsorted(self.hashes, key, "left"), np.searchsorted(self.hashes, key, "right")
        if hi - lo <= 64:
            return any(np.array_equal(self.data[i : i + m], need) for i in self.order[lo:hi])
        self.bytes = self.bytes if self.bytes is not None else self.data.tobytes()  # very common run: one linear search
        self.scanned += len(self.bytes)
        if self.scanned > MAX_SCAN_BYTES:
            raise InvalidInputError("the save holds too many lists to compare with the raw data; save a smaller result")
        needle, at = need.tobytes(), 0
        while (at := self.bytes.find(needle, at)) >= 0:
            if at % 8 == 0:
                return True
            at += 1
        return False


def _is_slice(arr: np.ndarray, col: np.ndarray) -> bool:
    return _RawIndex([col]).contains(arr)


def _check_result_shape(r: Any, where: str) -> None:
    """``tables`` / ``series`` / ``text`` must be the lists the exporters expect."""
    if not isinstance(r, dict):
        return
    ok = True
    for key in ("tables", "series", "text"):
        ok &= r.get(key) is None or isinstance(r[key], list)
    if ok:
        for t in r.get("tables") or []:
            ok &= isinstance(t, dict) and isinstance(t.get("columns", []), list) and isinstance(t.get("rows", []), list)
            ok = ok and all(isinstance(row, list) for row in t.get("rows", []))
        for ser in r.get("series") or []:
            ok &= isinstance(ser, dict) and isinstance(ser.get("columns") or {}, dict)
    if not ok:
        raise InvalidInputError(f"{where} is malformed: tables, series and text must have the shapes an analysis returns")


def build_save(state: AppState, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    unknown = sorted(set(body) - {"kind", "title", "notes", "request", "response", "include_data"})
    if unknown:
        raise InvalidInputError(f"unknown field(s): {', '.join(map(str, unknown))}")
    kind = body.get("kind")
    if kind not in KINDS:
        raise InvalidInputError(f"kind must be one of {list(KINDS)}")
    title = body.get("title")
    if not isinstance(title, str) or not title.strip() or len(title) > 200:
        raise InvalidInputError("title must be a non-empty string (max 200 characters)")
    notes = body.get("notes", "")
    if notes is None:
        notes = ""
    if not isinstance(notes, str) or len(notes) > 20000:
        raise InvalidInputError("notes must be a string (max 20000 characters)")
    req, resp = body.get("request"), body.get("response")
    if not isinstance(req, dict) or not isinstance(resp, dict):
        raise InvalidInputError("request and response must be JSON objects")
    include_data = body.get("include_data", False)
    if not isinstance(include_data, bool):
        raise InvalidInputError("include_data must be true or false")
    _check_result_shape(resp.get("result"), "response.result")
    for sec in resp.get("sections") if isinstance(resp.get("sections"), list) else []:
        if isinstance(sec, dict):
            _check_result_shape(sec.get("result"), "response.sections[].result")
    result_obj = resp.get("result") if isinstance(resp.get("result"), dict) else {}
    raw_sections = resp.get("sections") if isinstance(resp.get("sections"), list) else []
    prov: list[Any] = list(resp.get("provenance")) if isinstance(resp.get("provenance"), list) else []
    sec_has_sim = any(
        isinstance(sec, dict) and (
            "watermark" in sec
            or (isinstance(sec.get("result"), dict) and "watermark" in sec["result"])
            or (isinstance(sec.get("provenance"), list) and any(isinstance(p, dict) and p.get("kind") == "simulation" for p in sec["provenance"]))
        )
        for sec in raw_sections
    )
    prov_has_sim = any(isinstance(p, dict) and p.get("kind") == "simulation" for p in prov)
    is_sim_response = "watermark" in resp or "watermark" in result_obj or prov_has_sim or sec_has_sim
    if kind not in SIM_KINDS and is_sim_response:
        raise InvalidInputError("this response is a simulation: save it with kind 'simulation' or 'strategy_test'")

    # provenance: whatever the response carries plus the stored datasets' own provenance
    ids: set[str] = set()
    _walk_ids(req, ids)
    _walk_ids(resp, ids)
    _walk_ids(prov, ids)
    known = {}
    for did in sorted(ids):
        try:
            known[did] = state.datasets.get(did)
        except KeyError:
            continue
    own_uploads = {p["dataset_id"] for p in prov if isinstance(p, dict) and p.get("kind") == "upload"
                   and isinstance(p.get("dataset_id"), str)}
    unresolved = ids - set(known) - own_uploads  # raw rows of the user's own (unloaded) upload may be referred to
    if unresolved:
        missing = ", ".join(sorted(unresolved)[:5])
        raise InvalidInputError(f"dataset(s) {missing} are no longer loaded, so raw data cannot be told apart from derived "
                                "results; load the data again before saving")
    have = {p.get("dataset_id") for p in prov if isinstance(p, dict) and isinstance(p.get("dataset_id"), str)}
    for did, ds in known.items():
        if did not in have:
            prov.append(dataset_provenance(ds))
    prov_kinds = [p.get("kind") for p in prov if isinstance(p, dict)]
    provider_ds = [d for d in known.values() if d.kind == "provider" or _provider_names(d.provenance)]
    if include_data:
        if provider_ds or "provider" in prov_kinds:
            raise InvalidInputError("include_data is allowed only for your own uploads, not for provider data "
                                    "(provider terms usually forbid redistribution)")
        uploads = [d for d in known.values() if d.kind == "upload"]
        if not uploads:
            raise InvalidInputError("include_data needs the upload this result was computed from to still be loaded")

    raw_cols: list[np.ndarray] = []
    if not include_data:
        for ds in known.values():
            for c in ds.data.columns:
                if np.issubdtype(ds.data[c].dtype, np.number):
                    raw_cols.append(ds.data[c].to_numpy(dtype=float))
    omitted: list[str] = []
    resp_clean = strip_raw(clean(resp), raw_cols, omitted) if not include_data else clean(resp)
    resp_clean.pop("provenance", None)

    save_id = f"sv_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}"
    saved_at = dt.datetime.now(dt.timezone.utc).isoformat()
    notices: list[str] = []
    providers = _provider_names(prov + [d.provenance for d in known.values()])
    if providers:
        notices.append(PROVIDER_NOTICE.format(providers=", ".join(providers)))
    if omitted:
        notices.append(f"Raw data omitted from this save ({len(omitted)} item(s)); only derived results are kept.")
    save: dict[str, Any] = {
        "format": SAVE_FORMAT, "header": branding.HEADER, "app": branding.APP_NAME, "developer": branding.DEVELOPER,
        "save_id": save_id, "kind": kind, "title": title.strip(), "notes": notes, "saved_at": saved_at,
        "code_version": CODE_VERSION, "axiom_version": axiom.__version__, "include_data": include_data,
        "request": clean(req), "response": resp_clean, "provenance": clean(prov), "notices": notices,
        "omitted_raw_data": omitted,
    }
    if kind in SIM_KINDS:
        sim0 = next((p for p in prov if isinstance(p, dict) and p.get("kind") == "simulation"), {})
        on_real = bool(sim0.get("on_real_data")) or kind == "strategy_test" or "watermark_secondary" in result_obj
        save["watermark"] = WATERMARK
        save["watermark_secondary"] = WATERMARK_REAL if on_real else None
        save["banner"] = BANNER_REAL if on_real else BANNER_PURE
        save["not_a_dataset"] = "A saved simulation is never data and can never be loaded as a dataset."
    if include_data:
        save["data"] = [{"dataset_id": d.id, "label": d.label, "provenance": d.provenance, "series": to_series(d.data)}
                        for d in known.values() if d.kind == "upload"]
        save["notices"].append("Includes your uploaded data: " + ", ".join(str(d.label) for d in known.values()) + ".")
    return _scrub(save, state)


def create(state: AppState, body: Any) -> dict[str, Any]:
    save = build_save(state, body)
    data = json.dumps(clean(save), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise SaveTooLargeError(f"the save is {len(data) / 1e6:.1f} MB; the limit is {MAX_BYTES // 2**20} MB")
    with _COUNT_LOCK:
        d = saves_dir()
        if d.is_dir() and sum(1 for _ in d.glob("*.json")) >= MAX_SAVES:
            raise InvalidInputError(f"too many saved items (max {MAX_SAVES}); delete some first")
        _atomic_write(_path(save["save_id"]), data)
    return {"save_id": save["save_id"], "saved_at": save["saved_at"]}


# ------------------------------------------------------------------------------------------------ reading
def load(save_id: str) -> dict[str, Any]:
    p = _path(save_id)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SaveNotFoundError(f"no saved research with id {save_id!r}") from None
    except (OSError, ValueError, RecursionError):
        raise SaveNotFoundError(f"saved research {save_id!r} is unreadable") from None
    if not isinstance(d, dict):
        raise SaveNotFoundError(f"saved research {save_id!r} is unreadable")
    return d


def list_saves() -> list[dict[str, Any]]:
    d = saves_dir()
    out = []
    if d.is_dir():
        for p in d.glob("*.json"):
            if not ID_RE.fullmatch(p.stem):
                continue
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
                row = {"save_id": s["save_id"], "kind": s["kind"], "title": s["title"], "saved_at": s["saved_at"]}
                if not all(isinstance(v, str) for v in row.values()):
                    raise ValueError("wrong field types")
                if s.get("watermark"):
                    row["watermark"] = s["watermark"]
                out.append(row)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
                log.warning("skipping unreadable save file %s", p.name)
    return sorted(out, key=lambda r: r["saved_at"], reverse=True)


def delete(save_id: str) -> None:
    p = _path(save_id)
    try:
        p.unlink()
    except FileNotFoundError:
        raise SaveNotFoundError(f"no saved research with id {save_id!r}") from None


# ------------------------------------------------------------------------------------------------ export
def _num(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _list(v: Any) -> list[Any]:
    return v if isinstance(v, list) else []


def safe_result(r: Any) -> dict[str, Any]:
    """Only the well-typed parts of a stored result (files written by hand or by older versions must still export)."""
    r = r if isinstance(r, dict) else {}
    tables = [{**t, "columns": _list(t.get("columns")), "rows": [x for x in _list(t.get("rows")) if isinstance(x, list)]}
              for t in _list(r.get("tables")) if isinstance(t, dict)]
    series = [{**s, "columns": s["columns"] if isinstance(s.get("columns"), dict) else {}, "dates": _list(s.get("dates")),
               "x": _list(s.get("x")), "markers": _list(s.get("markers"))}
              for s in _list(r.get("series")) if isinstance(s, dict)]
    return {"tables": tables, "series": series, "text": _list(r.get("text"))}


def safe_doc(s: dict[str, Any]) -> dict[str, Any]:
    """A stored save with response, provenance and notices forced to their expected types."""
    resp = s.get("response") if isinstance(s.get("response"), dict) else {}
    sections = [{**x, "result": safe_result(x.get("result"))} for x in _list(resp.get("sections")) if isinstance(x, dict)]
    return {**s, "provenance": _list(s.get("provenance")), "notices": _list(s.get("notices")),
            "response": {**resp, "result": safe_result(resp.get("result")), "sections": sections}}


def _result(save: dict[str, Any]) -> dict[str, Any]:
    return save["response"]["result"]


def _header_lines(s: dict[str, Any]) -> list[tuple[str, str]]:
    rows = [("Saved", str(s.get("saved_at", ""))), ("Kind", str(s.get("kind", ""))),
            ("AXIOM version", str(s.get("axiom_version", ""))), ("Code version", str(s.get("code_version", "")))]
    return rows


def _safe_float(x: Any) -> float:
    if x is None or isinstance(x, (str, bool, dict, list, tuple)):
        return float("nan")
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _series_stats(ser: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, vals in (ser.get("columns") or {}).items():
        a = _numlist(vals) if isinstance(vals, list) else None
        if a is None and isinstance(vals, list):
            a = np.array([_safe_float(x) for x in vals], float)
        if a is None or len(a) == 0:
            rows.append([name, 0, None, None, None, None, None])
            continue
        f = a[np.isfinite(a)]
        rows.append([name, len(a), int(len(a) - len(f)), float(f[0]) if len(f) else None, float(f[-1]) if len(f) else None,
                     float(f.min()) if len(f) else None, float(f.max()) if len(f) else None])
    return rows


def export_json(s: dict[str, Any]) -> bytes:
    return (json.dumps(clean(s), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def md_text(v: Any) -> str:
    """User or provider text as inert Markdown: no raw HTML, no links or images, no new block structure."""
    t = str(v).replace("\r", " ").replace("\n", " ")
    t = t.replace("\\", "\\\\").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return t.replace("](", "]\\(").replace("][", "]\\[").replace("]:", "]\\:")


def md_block(v: Any) -> list[str]:
    """Multi-line free text, escaped line by line; leading fence or heading characters are neutralised."""
    out = []
    for line in str(v).splitlines():
        esc_line = md_text(line)
        if esc_line.lstrip().startswith(("```", "~~~", "#")):
            esc_line = "\\" + esc_line.lstrip()
        out.append(esc_line)
    return out


def _md_cell(v: Any) -> str:
    return md_text(_num(v)).replace("|", "\\|")


def export_md(s: dict[str, Any]) -> bytes:
    s = safe_doc(s)
    L: list[str] = [f"# {branding.HEADER}", "", f"<!-- {SAVE_MARKER} -->", ""]
    if s.get("watermark"):
        L += [f"> **{md_text(s['watermark'])}**" + (f" / **{md_text(s['watermark_secondary'])}**" if s.get("watermark_secondary") else ""), ">",
              f"> {md_text(s.get('banner', ''))}", ""]
    L += [f"## {md_text(s.get('title', ''))}", ""]
    L += [f"- **{k}:** {md_text(v)}" for k, v in _header_lines(s)] + [""]
    if s.get("notes"):
        L += ["### Notes", "", *md_block(s["notes"]), ""]
    for n in s.get("notices", []):
        L += [f"> Notice: {md_text(n)}", ""]
    L += ["### Parameters (request)", "", "```json", json.dumps(s.get("request", {}), indent=2, ensure_ascii=False), "```", ""]
    L += ["### Provenance", ""]
    for p in s.get("provenance", []):
        L += ["```json", json.dumps(p, indent=2, ensure_ascii=False), "```"]
    res = _result(s)
    L += ["", "### Results", ""]
    resp_sections = (s.get("response") or {}).get("sections") if isinstance(s.get("response"), dict) else None
    if isinstance(resp_sections, list) and resp_sections:
        for sec in resp_sections:
            if not isinstance(sec, dict):
                continue
            status = md_text(sec.get("status", ""))
            sid = md_text(sec.get("title") or sec.get("id") or sec.get("analysis_id", ""))
            L += [f"#### Section: {sid} ({status})", ""]
            if sec.get("status") != "ok":
                if sec.get("reason"):
                    L += [f"_Reason: {_md_cell(sec['reason'])}_", ""]
                continue
            sres = sec.get("result") if isinstance(sec.get("result"), dict) else {}
            for t in (sres.get("tables") if isinstance(sres.get("tables"), list) else []):
                if not isinstance(t, dict):
                    continue
                L += [f"##### {md_text(t.get('title', ''))}", ""]
                cols = [_md_cell(c) for c in t.get("columns", [])]
                if cols:
                    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                    for row in (t.get("rows") if isinstance(t.get("rows"), list) else []):
                        if isinstance(row, list):
                            L += ["| " + " | ".join(_md_cell(v) for v in row) + " |"]
                L += [""]
            for ser in (sres.get("series") if isinstance(sres.get("series"), list) else []):
                if not isinstance(ser, dict):
                    continue
                if ser.get("omitted"):
                    L += [f"##### {md_text(ser.get('title', ''))} (omitted: {_md_cell(ser['omitted'])})", ""]
                else:
                    L += [f"##### Series: {md_text(ser.get('title', ''))}", "", "| column | points | missing | first | last | min | max |", "|---|---|---|---|---|---|---|"]
                    L += ["| " + " | ".join(_md_cell(v) for v in r) + " |" for r in _series_stats(ser)] + [""]
            if isinstance(sres.get("text"), list) and sres["text"]:
                L += [f"- {md_text(tx)}" for tx in sres["text"]] + [""]
    for t in res.get("tables", []) or []:
        L += [f"#### {md_text(t.get('title', ''))}", ""]
        cols = [_md_cell(c) for c in t.get("columns", [])]
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        L += ["| " + " | ".join(_md_cell(v) for v in row) + " |" for row in t.get("rows", [])]
        if t.get("note"):
            L += ["", f"_{md_text(t['note'])}_"]
        L += [""]
    for ser in res.get("series", []) or []:
        if ser.get("omitted"):
            L += [f"#### {md_text(ser.get('title', ''))} (omitted: {md_text(ser['omitted'])})", ""]
            continue
        L += [f"#### Series: {md_text(ser.get('title', ''))}", "", "| column | points | missing | first | last | min | max |", "|---|---|---|---|---|---|---|"]
        L += ["| " + " | ".join(_md_cell(v) for v in r) + " |" for r in _series_stats(ser)]
        L += ["", "_Summary only; the full series is in the JSON export._", ""]
    if res.get("text"):
        L += ["### Notes from the run", ""] + [f"- {md_text(t)}" for t in res["text"]] + [""]
    if s.get("watermark"):
        L += ["---", f"**{md_text(s['watermark'])}** - {md_text(s.get('banner', ''))}", ""]
    L += ["---", f"{branding.HEADER} - saved research kept on this computer."]
    return ("\n".join(L) + "\n").encode("utf-8")


# ---- HTML (no script; every user string passes through esc) ----
_E = html.escape
COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#7f7f7f")  # fixed chart palette (not data)


def esc(v: Any) -> str:
    return _E(str(v), quote=True)


def _svg(ser: dict[str, Any], watermark: str | None) -> str:
    cols = ser.get("columns") or {}
    xs = ser.get("dates") or ser.get("x") or []
    W, H, PAD = 720, 260, 44
    arrs = {}
    for name, vals in cols.items():
        if isinstance(vals, list):
            arrs[str(name)] = np.array([_safe_float(x) for x in vals], float)
    n = max((len(a) for a in arrs.values()), default=0)
    allv = np.concatenate([a[np.isfinite(a)] for a in arrs.values()]) if arrs else np.array([])
    if n < 2 or len(allv) == 0:
        return f"<p><em>{esc('no plottable points')}</em></p>"
    lo, hi = float(allv.min()), float(allv.max())
    if hi == lo:
        hi, lo = hi + 1.0, lo - 1.0
    step = max(1, n // 500)
    px = lambda i: PAD + (W - 2 * PAD) * i / (n - 1)  # noqa: E731
    py = lambda v: H - PAD + (2 * PAD - H) * (v - lo) / (hi - lo)  # noqa: E731
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(ser.get("title", ""))}">',
             f'<rect width="{W}" height="{H}" fill="#fff" stroke="#ccc"/>']
    legend = []
    for k, (name, a) in enumerate(arrs.items()):
        col = COLORS[k % len(COLORS)]
        d, pen = [], False
        for i in range(0, len(a), step):
            if np.isfinite(a[i]):
                d.append(f"{'L' if pen else 'M'}{px(i):.1f},{py(a[i]):.1f}")
                pen = True
            else:
                pen = False
        parts.append(f'<path d="{" ".join(d)}" fill="none" stroke="{col}" stroke-width="1.3"/>')
        legend.append(f'<tspan fill="{col}">&#9632; {esc(name)}  </tspan>')
    idx = {str(x): i for i, x in enumerate(xs)}
    for m in ser.get("markers") or []:
        price = m.get("price") if isinstance(m, dict) else None
        if (isinstance(m, dict) and str(m.get("x")) in idx
                and isinstance(price, (int, float)) and not isinstance(price, bool)
                and np.isfinite(price) and lo <= price <= hi):
            col = "#2ca02c" if m.get("side") == "buy" else "#d62728"
            parts.append(f'<circle cx="{px(idx[str(m["x"])]):.1f}" cy="{py(price):.1f}" r="2.6" fill="{col}"/>')
    parts += [f'<text x="{PAD}" y="14" font-size="11" fill="#333">{"".join(legend)}</text>',
              f'<text x="4" y="{PAD}" font-size="10" fill="#555">{esc(_num(hi))}</text>',
              f'<text x="4" y="{H - PAD + 4}" font-size="10" fill="#555">{esc(_num(lo))}</text>']
    if xs:
        parts.append(f'<text x="{PAD}" y="{H - 8}" font-size="10" fill="#555">{esc(xs[0])}</text>')
        parts.append(f'<text x="{W - PAD}" y="{H - 8}" font-size="10" fill="#555" text-anchor="end">{esc(xs[-1])}</text>')
    if watermark:
        parts.append(f'<text x="{W / 2}" y="{H / 2}" font-size="26" font-weight="700" fill="#c00" fill-opacity="0.22" '
                     f'text-anchor="middle" transform="rotate(-12 {W / 2} {H / 2})">{esc(watermark)}</text>')
        parts.append(f'<text x="{W - 6}" y="{H - 26}" font-size="10" fill="#c00" text-anchor="end">{esc(watermark)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def export_html(s: dict[str, Any]) -> bytes:
    s = safe_doc(s)
    wm = s.get("watermark")
    wm2 = s.get("watermark_secondary")
    chart_mark = (f"{wm} / {wm2}" if wm2 else wm) if wm else None
    h: list[str] = [
        "<!doctype html>", '<html lang="en"><head><meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; img-src data:\">",
        f"<title>{esc(s.get('title', ''))} - {esc(branding.HEADER)}</title>",
        "<style>body{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#222}"
        "table{border-collapse:collapse;margin:.5rem 0}td,th{border:1px solid #ccc;padding:.2rem .5rem;text-align:right}"
        "th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}.wm{background:#fff0f0;border:2px solid #c00;"
        "color:#900;padding:.6rem 1rem;margin:1rem 0}.notice{background:#fff8e1;border-left:4px solid #e0a800;padding:.4rem .8rem;"
        "margin:.6rem 0}pre{background:#f6f6f6;padding:.6rem;overflow:auto;white-space:pre-wrap}.small{color:#666;font-size:12px}"
        "svg{max-width:100%;height:auto}</style></head><body>",
        f"<!-- {esc(SAVE_MARKER)} -->", f"<h1>{esc(branding.HEADER)}</h1>"]
    if wm:
        h.append(f'<div class="wm"><strong>{esc(wm)}</strong>' + (f" &middot; <strong>{esc(wm2)}</strong>" if wm2 else "")
                 + f"<br>{esc(s.get('banner', ''))}</div>")
    h.append(f"<h2>{esc(s.get('title', ''))}</h2><ul>")
    h += [f"<li><strong>{esc(k)}:</strong> {esc(v)}</li>" for k, v in _header_lines(s)] + ["</ul>"]
    if s.get("notes"):
        h.append(f"<h3>Notes</h3><p style=\"white-space:pre-wrap\">{esc(s['notes'])}</p>")
    h += [f'<div class="notice">{esc(n)}</div>' for n in s.get("notices", [])]
    h.append("<h3>Parameters (request)</h3><pre>" + esc(json.dumps(s.get("request", {}), indent=2, ensure_ascii=False)) + "</pre>")
    h.append("<h3>Provenance</h3>" + "".join("<pre>" + esc(json.dumps(p, indent=2, ensure_ascii=False)) + "</pre>"
                                              for p in s.get("provenance", [])))
    res = _result(s)
    h.append("<h3>Results</h3>")
    resp_sections = (s.get("response") or {}).get("sections") if isinstance(s.get("response"), dict) else None
    if isinstance(resp_sections, list) and resp_sections:
        for sec in resp_sections:
            if not isinstance(sec, dict):
                continue
            status = str(sec.get("status", ""))
            sid = sec.get("title") or sec.get("id") or sec.get("analysis_id", "")
            h.append(f"<h4>Section: {esc(sid)} ({esc(status)})</h4>")
            if status != "ok":
                if sec.get("reason"):
                    h.append(f'<p class="small">{esc(sec["reason"])}</p>')
                continue
            sres = sec.get("result") if isinstance(sec.get("result"), dict) else {}
            for t in (sres.get("tables") if isinstance(sres.get("tables"), list) else []):
                if not isinstance(t, dict):
                    continue
                cols = t.get("columns") if isinstance(t.get("columns"), list) else []
                rows = t.get("rows") if isinstance(t.get("rows"), list) else []
                h.append(f"<h5>{esc(t.get('title', ''))}</h5><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr>")
                for row in rows:
                    if isinstance(row, list):
                        h.append("<tr>" + "".join(f"<td>{esc(_num(v))}</td>" for v in row) + "</tr>")
                h.append("</table>")
            for ser in (sres.get("series") if isinstance(sres.get("series"), list) else []):
                if not isinstance(ser, dict):
                    continue
                h.append(f"<h5>{esc(ser.get('title', ''))}</h5>")
                h.append(f"<p class=\"small\">{esc('omitted: ' + str(ser['omitted']))}</p>" if ser.get("omitted") else _svg(ser, chart_mark))
            if isinstance(sres.get("text"), list) and sres["text"]:
                h.append("<ul>" + "".join(f"<li>{esc(tx)}</li>" for tx in sres["text"]) + "</ul>")
    for t in res.get("tables", []) or []:
        h.append(f"<h4>{esc(t.get('title', ''))}</h4><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in t.get("columns", [])) + "</tr>")
        for row in t.get("rows", []):
            h.append("<tr>" + "".join(f"<td>{esc(_num(v))}</td>" for v in row) + "</tr>")
        h.append("</table>")
        if t.get("note"):
            h.append(f'<p class="small">{esc(t["note"])}</p>')
    for ser in res.get("series", []) or []:
        h.append(f"<h4>{esc(ser.get('title', ''))}</h4>")
        h.append(f"<p class=\"small\">{esc('omitted: ' + str(ser['omitted']))}</p>" if ser.get("omitted") else _svg(ser, chart_mark))
    if res.get("text"):
        h.append("<h3>Notes from the run</h3><ul>" + "".join(f"<li>{esc(t)}</li>" for t in res["text"]) + "</ul>")
    if wm:
        h.append(f'<div class="wm"><strong>{esc(wm)}</strong><br>{esc(s.get("banner", ""))}</div>')
    h.append(f'<p class="small">{esc(branding.HEADER)} - saved research kept on this computer.</p></body></html>')
    return "\n".join(h).encode("utf-8")


def export(save_id: str, fmt: str) -> tuple[bytes, str, str]:
    if fmt not in FORMATS:
        raise InvalidInputError(f"format must be one of {sorted(FORMATS)}")
    s = load(save_id)
    body = {"json": export_json, "md": export_md, "html": export_html}[fmt](s)
    return body, FORMATS[fmt], f"axiom-{validate_id(save_id)}.{fmt}"


__all__ = ["create", "load", "list_saves", "delete", "export", "validate_id", "saves_dir", "SAVE_MARKER"]
