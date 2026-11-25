"""AXIOM app HTTP server (contract: docs/APP_API.md). ``create_app()`` returns a FastAPI app with its own empty state.

Policy (docs/APP_DATA_POLICY.md): the server holds no data of its own. Datasets enter only through ``/api/providers/{name}/fetch``
(user's own key) or ``/api/uploads``. Errors are returned as ``{"error": {"type", "message"}}`` and shown verbatim by the UI;
nothing is substituted for a failed call. Provider keys stay in process memory and are never echoed, logged or put in a message.
"""

from __future__ import annotations

import logging
import pathlib
import re
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

import axiom
from axiom.app import analyses, simlab
from axiom.app.state import (
    AppState,
    DatasetNotFoundError,
    InsufficientDataError,
    InvalidInputError,
    NoDataError,
    ProviderFactory,
    StoredDataset,
    UnavailableError,
)
from axiom.app.uploads import MAX_BYTES, UploadError, parse_upload
from axiom.data.providers import (
    PROVIDERS,
    MissingApiKeyError,
    ProviderError,
    ProviderRateLimitError,
)

log = logging.getLogger("axiom.app")
STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
PREVIEW_ROWS = 20
_SECRETISH = re.compile(r"(?i)(key|token|secret|password|auth)")
_PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_KEY_OK = re.compile(r"^[\x21-\x7e]{1,512}$")  # printable, no whitespace/control characters


BODY = Body(...)
FILE = File(...)
FORM_NONE = Form(None)
FORM_FALSE = Form(False)
Q_LIMIT = Query(1000, ge=1, le=100000)
Q_OFFSET = Query(0, ge=0)


class _Err(Exception):
    def __init__(self, status: int, type_: str, message: str):
        super().__init__(message)
        self.status, self.type_, self.message = status, type_, message


def _json(status: int, payload: Any) -> JSONResponse:
    return JSONResponse(analyses.clean(payload), status_code=status, headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------------ table -> JSON series
def _cell(v: Any) -> Any:
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (str, bytes)):
        return v.decode(errors="replace") if isinstance(v, bytes) else v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def to_series(df: pd.DataFrame, offset: int = 0, limit: int | None = None) -> dict[str, Any]:
    """``{"dates": [...], "columns": {name: [value|null]}}``; missing stays null. Without a date column dates are row numbers."""
    sub = df.iloc[offset: None if limit is None else offset + limit]
    dcol = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        dcol = "date"
    if dcol is not None:
        dates = [None if pd.isna(t) else pd.Timestamp(t).isoformat()[:10] if pd.Timestamp(t).time().isoformat() == "00:00:00"
                 else pd.Timestamp(t).isoformat() for t in sub[dcol]]
    else:
        dates = [str(i) for i in range(offset, offset + len(sub))]
    cols = {str(c): [_cell(v) for v in sub[c].tolist()] for c in df.columns if c != dcol}
    return {"dates": dates, "columns": cols}


def preview_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    sub = df.head(PREVIEW_ROWS)
    return [{str(c): _cell(v) for c, v in row.items()} for row in sub.to_dict(orient="records")]


def _dataset_prov(ds: StoredDataset) -> list[dict[str, Any]]:
    return [analyses.dataset_provenance(ds)]


# ------------------------------------------------------------------------------------------------ app factory
def create_app(provider_factory: ProviderFactory | None = None, static_dir: pathlib.Path | None = None) -> FastAPI:
    """Create a fresh app with empty state. ``provider_factory(name, cls)`` lets tests inject a mock HTTP transport."""
    app = FastAPI(title="AXIOM app", version=axiom.__version__, docs_url=None, redoc_url=None, openapi_url=None)
    state = AppState(provider_factory)
    app.state.axiom = state

    # ---- errors ----
    def err(status: int, type_: str, message: str) -> JSONResponse:
        return _json(status, {"error": {"type": type_, "message": state.keys.scrub(str(message))}})

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # never echo the offending input (it may be a key): name only the fields
        bad = sorted({".".join(str(x) for x in e.get("loc", ()) if x != "body") or "body" for e in exc.errors()})
        return err(422, "InvalidInput", f"invalid or missing request field(s): {', '.join(bad)}")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return err(exc.status_code, "NotFound" if exc.status_code == 404 else "HTTPError", str(exc.detail))

    @app.exception_handler(_Err)
    async def _own(request: Request, exc: _Err):
        return err(exc.status, exc.type_, exc.message)

    @app.exception_handler(NoDataError)
    async def _nodata(request: Request, exc: NoDataError):
        return err(409, "NoDataError", str(exc))

    @app.exception_handler(DatasetNotFoundError)
    async def _dsnf(request: Request, exc: DatasetNotFoundError):
        return err(404, "DatasetNotFound", exc.args[0] if exc.args else "dataset not found")

    @app.exception_handler(InvalidInputError)
    async def _inv(request: Request, exc: InvalidInputError):
        return err(422, "InvalidInput", str(exc))

    @app.exception_handler(InsufficientDataError)
    async def _insuf(request: Request, exc: InsufficientDataError):
        return err(422, "InsufficientDataError", str(exc))

    @app.exception_handler(UnavailableError)
    async def _unav(request: Request, exc: UnavailableError):
        return err(501, "Unavailable", str(exc))

    @app.exception_handler(UploadError)
    async def _upl(request: Request, exc: UploadError):
        return err(422, "UploadError", str(exc))

    @app.exception_handler(ProviderError)
    async def _prov(request: Request, exc: ProviderError):
        status = 401 if isinstance(exc, MissingApiKeyError) else 429 if isinstance(exc, ProviderRateLimitError) else 502
        return err(status, type(exc).__name__, str(exc))

    @app.exception_handler(Exception)
    async def _any(request: Request, exc: Exception):
        log.error("unhandled %s on %s %s", type(exc).__name__, request.method, request.url.path)  # no message: may carry user data
        return err(500, "InternalError", f"{type(exc).__name__} while handling the request")

    def _provider_name(name: str) -> str:
        if name not in PROVIDERS:
            raise _Err(404, "UnknownProvider", f"unknown provider {name!r}; available: {', '.join(sorted(PROVIDERS))}")
        return name

    # ---- meta ----
    @app.get("/api/health")
    def health():
        return _json(200, {"ok": True, "version": axiom.__version__, "code_version": analyses.CODE_VERSION})

    @app.get("/api/state")
    def get_state():
        return _json(200, {"datasets": [d.summary() for d in state.datasets.list()], "providers": state.provider_listing()})

    # ---- provider keys ----
    @app.post("/api/providers/{name}/key")
    def set_key(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        key = body.get("key")
        if not isinstance(key, str) or not _KEY_OK.match(key.strip()):
            raise _Err(422, "InvalidInput", "key must be a non-empty string of printable characters without spaces (max 512)")
        state.keys.set(name, key.strip())
        return _json(200, {"key_present": True})

    @app.delete("/api/providers/{name}/key")
    def clear_key(name: str):
        _provider_name(name)
        state.keys.clear(name)
        return _json(200, {"key_present": state.key_present(name), "session_key_cleared": True})

    @app.post("/api/providers/{name}/fetch")
    def fetch(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        symbol = body.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 64:
            raise _Err(422, "InvalidInput", "symbol must be a non-empty string (max 64 characters)")
        dates = {}
        for k in ("start", "end"):
            v = body.get(k)
            if v is None or v == "":
                dates[k] = None
                continue
            try:
                dates[k] = pd.Timestamp(v).strftime("%Y-%m-%d")
            except (ValueError, TypeError):
                raise _Err(422, "InvalidInput", f"{k} is not a valid date") from None
        extra = body.get("params") or {}
        if not isinstance(extra, dict):
            raise _Err(422, "InvalidInput", "params must be an object")
        for k, v in extra.items():
            if not isinstance(k, str) or not _PARAM_NAME.match(k) or _SECRETISH.search(k):
                raise _Err(422, "InvalidInput", f"parameter name {k!r} is not allowed (keys are never sent as parameters)")
            if not isinstance(v, (str, int, float, bool)) or (isinstance(v, str) and len(v) > 200):
                raise _Err(422, "InvalidInput", f"parameter {k!r} must be a short string, number or boolean")
        prov = state.provider(name)
        res = prov.fetch_series(symbol.strip(), dates["start"], dates["end"], **extra)  # typed errors propagate, no fallback
        ds = state.datasets.add_provider_result(f"{name}:{symbol.strip()}", res)
        return _json(200, {"dataset_id": ds.id, "label": ds.label, "columns": [str(c) for c in ds.data.columns],
                           "rows": int(ds.data.shape[0]), "preview_rows": preview_rows(ds.data), "provenance": _dataset_prov(ds)})

    # ---- uploads / datasets ----
    @app.post("/api/uploads")
    def upload(file: UploadFile = FILE, sheet: str | None = FORM_NONE, date_column: str | None = FORM_NONE,
               sort_by_date: bool = FORM_FALSE):
        content = file.file.read(MAX_BYTES + 1)
        name = file.filename or "upload"
        sh: str | int | None = sheet if sheet not in (None, "") else None
        dc = date_column if date_column not in (None, "") else None
        up = parse_upload(name, content, date_column=dc, sheet=sh, sort_by_date=sort_by_date)
        if dc is None and "date" in [str(c) for c in up.data.columns]:  # an explicit column named 'date' is parsed, and it is reported
            up = parse_upload(name, content, date_column="date", sheet=sh, sort_by_date=sort_by_date)
        ds = state.datasets.add_upload(up.provenance.filename, up.data, up.provenance)
        return _json(200, {"dataset_id": ds.id, "label": ds.label, "columns": [str(c) for c in ds.data.columns],
                           "rows": int(ds.data.shape[0]), "preview_rows": preview_rows(ds.data), "provenance": _dataset_prov(ds)})

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, limit: int = Q_LIMIT, offset: int = Q_OFFSET):
        ds = state.datasets.get(dataset_id)
        return _json(200, {"series": to_series(ds.data, offset, limit), "total_rows": int(ds.data.shape[0]), "offset": offset,
                           "limit": limit, "dataset": {k: v for k, v in ds.summary().items() if k != "provenance"},
                           "provenance": _dataset_prov(ds)})

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        state.datasets.delete(dataset_id)
        return _json(200, {"deleted": dataset_id})

    # ---- analyses ----
    @app.get("/api/analyses")
    def list_analyses():
        return _json(200, analyses.list_meta())

    @app.post("/api/analyses/{analysis_id}/run")
    def run_analysis(analysis_id: str, body: dict[str, Any] = BODY):
        if analysis_id not in analyses.ANALYSES:
            raise _Err(404, "UnknownAnalysis", f"unknown analysis {analysis_id!r}; available: {sorted(analyses.ANALYSES)}")
        return _json(200, analyses.run_analysis(state, analysis_id, body))

    # ---- simulation lab (separate area; never touches the dataset store) ----
    @app.get("/api/simlab/simulators")
    def list_sims():
        return _json(200, simlab.list_meta())

    @app.post("/api/simlab/run")
    def run_sim(body: dict[str, Any] = BODY):
        return _json(200, simlab.run_simulation(state, body))

    sd = static_dir or STATIC_DIR
    if (sd / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(sd), html=True), name="static")
    return app
