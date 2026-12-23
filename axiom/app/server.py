"""AXIOM app HTTP server (contract: docs/APP_API.md). ``create_app()`` returns a FastAPI app with its own empty state.

Policy (docs/APP_DATA_POLICY.md): the server holds no data of its own. Datasets enter only through ``/api/providers/{name}/fetch``
(user's own key) or ``/api/uploads``. Errors are returned as ``{"error": {"type", "message"}}`` and shown verbatim by the UI;
nothing is substituted for a failed call. Provider keys stay in process memory and are never echoed, logged or put in a message.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import logging
import pathlib
import re
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

import axiom
from axiom.app import analyses, branding, bundle, extras, indicators, limits, replay, saves, security, simlab
from axiom.app.serialization import preview_rows, to_series
from axiom.app.state import (
    TV_WEBHOOK_KEY,
    AppState,
    DatasetLimitError,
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
    PROVIDER_META,
    PROVIDERS,
    MissingApiKeyError,
    ProviderError,
    ProviderRateLimitError,
)

log = logging.getLogger("axiom.app")
STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
_SECRETISH = re.compile(r"(?i)(key|token|secret|password|auth)")
_PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_KEY_OK = re.compile(r"^[\x21-\x7e]{1,512}$")  # printable, no whitespace/control characters
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,20}$")
MAX_INDICATORS = 20
MAX_JSON_DEPTH = 40
MAX_PARALLEL_PROVIDER_CALLS = 8
PROVIDER_WAIT_S = 10.0
BATCH_DEADLINE_S = 90.0
_RESERVED_PARAMS = ("self", "symbol", "start", "end")


def _check_json(obj: Any) -> None:
    """Refuse what later code cannot handle: deep nesting, text that is not valid Unicode, absurd integers."""
    stack = [(obj, 0)]
    while stack:
        v, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise InvalidInputError(f"the request is nested more than {MAX_JSON_DEPTH} levels deep")
        if isinstance(v, str):
            try:
                v.encode("utf-8")
            except UnicodeEncodeError:
                raise InvalidInputError("the request contains text that is not valid Unicode (lone surrogate)") from None
        elif isinstance(v, int) and not -(2**63) <= v < 2**63:
            raise InvalidInputError("the request contains an integer outside the 64-bit range")
        elif isinstance(v, dict):
            stack.extend((x, depth + 1) for kv in v.items() for x in kv)
        elif isinstance(v, list):
            stack.extend((x, depth + 1) for x in v)


def _checked_body(body: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
    _check_json(body)
    return body


BODY = Depends(_checked_body)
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


def _require_rows(res: Any, symbol: str) -> None:
    if len(res.data) == 0:
        raise ProviderError(f"{res.provenance.provider}: no data for {symbol!r} in this range")


def _dataset_prov(ds: StoredDataset) -> list[dict[str, Any]]:
    return [analyses.dataset_provenance(ds)]


# ------------------------------------------------------------------------------------------------ app factory
def create_app(provider_factory: ProviderFactory | None = None, static_dir: pathlib.Path | None = None,
               allowed_hosts: list[str] | None = None, webhook_hosts: list[str] | None = None) -> FastAPI:
    """Create a fresh app with empty state. ``provider_factory(name, cls)`` lets tests inject a mock HTTP transport.

    Loopback names are always accepted as ``Host``; ``allowed_hosts`` / ``AXIOM_ALLOWED_HOSTS`` add names with full access
    and ``webhook_hosts`` / ``AXIOM_WEBHOOK_HOSTS`` add names that may only post TradingView alerts.
    """
    app = FastAPI(title="AXIOM app", version=axiom.__version__, docs_url=None, redoc_url=None, openapi_url=None)
    state = AppState(provider_factory)
    app.state.axiom = state
    app.add_middleware(security.RemoteGZip)  # added first, so it runs inside the security checks
    app.add_middleware(
        security.SecurityMiddleware,
        allowed_hosts=[*(allowed_hosts or []), *security.env_hosts("AXIOM_ALLOWED_HOSTS")],
        webhook_hosts=[*(webhook_hosts or []), *security.env_hosts("AXIOM_WEBHOOK_HOSTS")],
        scrub=state.keys.scrub,
    )
    outbound = threading.BoundedSemaphore(MAX_PARALLEL_PROVIDER_CALLS)  # keeps slow providers from using every worker

    @contextmanager
    def provider_slot():
        if not outbound.acquire(timeout=PROVIDER_WAIT_S):
            raise _Err(503, "Busy", "too many provider requests are in progress; try again in a moment")
        try:
            yield
        finally:
            outbound.release()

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
        unsupported = any(c.__name__ == "UnsupportedRequestError" for c in type(exc).__mro__)
        status = (401 if isinstance(exc, MissingApiKeyError) else 429 if isinstance(exc, ProviderRateLimitError)
                  else 422 if unsupported else 502)
        return err(status, type(exc).__name__, str(exc))

    @app.exception_handler(saves.SaveNotFoundError)
    async def _snf(request: Request, exc: saves.SaveNotFoundError):
        return err(404, "SaveNotFound", exc.args[0] if exc.args else "save not found")

    @app.exception_handler(saves.SaveTooLargeError)
    async def _stl(request: Request, exc: saves.SaveTooLargeError):
        return err(413, "SaveTooLarge", str(exc))

    @app.exception_handler(extras.NotFoundError)
    async def _xnf(request: Request, exc: extras.NotFoundError):
        return err(404, "NotFound", f"not found: {exc.args[0] if exc.args else ''}")

    @app.exception_handler(limits.TooLargeError)
    async def _big(request: Request, exc: limits.TooLargeError):
        return err(422, "DataTooLarge", str(exc))

    @app.exception_handler(limits.BusyError)
    async def _busy(request: Request, exc: limits.BusyError):
        return err(503, "Busy", str(exc))

    @app.exception_handler(DatasetLimitError)
    async def _dslimit(request: Request, exc: DatasetLimitError):
        return err(409, "DatasetLimit", str(exc))

    # anything else is handled (and logged, redacted) by security.SecurityMiddleware

    def _provider_name(name: str) -> str:
        if name not in PROVIDERS:
            raise _Err(404, "UnknownProvider", f"unknown provider {name!r}; available: {', '.join(sorted(PROVIDERS))}")
        return name

    # ---- meta ----
    @app.get("/api/health")
    async def health():  # async: answers even when every worker thread is busy
        return _json(200, {"ok": True, "version": axiom.__version__, "code_version": analyses.CODE_VERSION,
                           "app": branding.APP_NAME, "developer": branding.DEVELOPER})

    @app.get("/api/state")
    def get_state():
        return _json(200, {"datasets": [d.summary() for d in state.datasets.list()], "providers": state.provider_listing()})

    # ---- provider keys ----
    @app.post("/api/providers/{name}/key")
    def set_key(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        key = body.get("key")
        has_sec = "secret" in body and body.get("secret") is not None
        sec = body.get("secret") if has_sec else None
        key_clean = key.strip() if isinstance(key, str) else None
        sec_clean = sec.strip() if isinstance(sec, str) else None
        if key_clean is not None and key_clean != "":
            if not _KEY_OK.match(key_clean):
                raise _Err(422, "InvalidInput", "key must be a non-empty string of printable characters without spaces (max 512)")
        elif not (has_sec and state.keys.get(name) or (has_sec and getattr(PROVIDERS[name], "env_var_secondary", None))):
            raise _Err(422, "InvalidInput", "key must be a non-empty string of printable characters without spaces (max 512)")
        if has_sec and (sec_clean is None or not _KEY_OK.match(sec_clean)):
            raise _Err(422, "InvalidInput", "secret must be a non-empty string of printable characters without spaces (max 512)")
        if key_clean:
            state.keys.set(name, key_clean)
        if has_sec and sec_clean:
            state.keys.set_secret(name, sec_clean)
        return _json(200, {"key_present": state.key_present(name)})

    @app.delete("/api/providers/{name}/key")
    def clear_key(name: str):
        _provider_name(name)
        state.keys.clear(name)
        return _json(200, {"key_present": state.key_present(name), "session_key_cleared": True})

    def _validate_fetch_args(body: dict[str, Any]) -> tuple[dict[str, str | None], dict[str, Any], dict[str, Any]]:
        dates: dict[str, str | None] = {}
        for k in ("start", "end"):
            v = body.get(k)
            if v is None or v == "":
                dates[k] = None
                continue
            try:
                if not isinstance(v, str):
                    raise TypeError
                dates[k] = pd.Timestamp(v).strftime("%Y-%m-%d")
            except (ValueError, TypeError, OverflowError):
                raise _Err(422, "InvalidInput", f"{k} is not a valid date") from None
        extra = body.get("params") or {}
        if not isinstance(extra, dict):
            raise _Err(422, "InvalidInput", "params must be an object")
        for k, v in extra.items():
            if k in _RESERVED_PARAMS:
                raise _Err(422, "InvalidInput", f"parameter name {k!r} is reserved; give it at the top level")
            if not isinstance(k, str) or not _PARAM_NAME.match(k) or _SECRETISH.search(k):
                raise _Err(422, "InvalidInput", f"parameter name {k!r} is not allowed (keys are never sent as parameters)")
            if not isinstance(v, (str, int, float, bool)) or (isinstance(v, str) and len(v) > 200):
                raise _Err(422, "InvalidInput", f"parameter {k!r} must be a short string, number or boolean")
            if isinstance(v, float) and not np.isfinite(v):
                raise _Err(422, "InvalidInput", f"parameter {k!r} must be a finite number")
        multi: dict[str, Any] = {}
        for k in ("asset_class", "interval"):
            v = body.get(k)
            if v is None or v == "":
                continue
            if not isinstance(v, str) or not _TOKEN.match(v):
                raise _Err(422, "InvalidInput", f"{k} must be a short string")
            if k in extra:
                raise _Err(422, "InvalidInput", f"give {k} at the top level, not inside params")
            multi[k] = v
        return dates, multi, extra

    @app.post("/api/providers/{name}/fetch")
    def fetch(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        symbol = body.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 64:
            raise _Err(422, "InvalidInput", "symbol must be a non-empty string (max 64 characters)")
        dates, multi, extra = _validate_fetch_args(body)
        prov = state.provider(name)
        # asset_class/interval go to the adapter, which raises UnsupportedRequestError (HTTP 422) for what it does not serve
        with provider_slot():
            res = prov.fetch_series(symbol.strip(), dates["start"], dates["end"], **multi, **extra)  # typed errors, no fallback
        _require_rows(res, symbol.strip())
        label = f"{name}:{symbol.strip()}" + (f" ({multi['interval']})" if multi.get("interval") not in (None, "1d") else "")
        ds = state.datasets.add_provider_result(label, res)
        return _json(200, {"dataset_id": ds.id, "label": ds.label, "columns": [str(c) for c in ds.data.columns],
                           "rows": int(ds.data.shape[0]), "preview_rows": preview_rows(ds.data), "provenance": _dataset_prov(ds)})

    @app.post("/api/providers/{name}/test")
    def test_provider_key(name: str):
        _provider_name(name)
        with provider_slot():
            return _json(200, state.provider(name).test_key())

    @app.post("/api/providers/batch-fetch")
    def batch_fetch(body: dict[str, Any] = BODY):
        pname = body.get("provider")
        if not isinstance(pname, str):
            raise _Err(422, "InvalidInput", "provider is required")
        _provider_name(pname)
        symbols = body.get("symbols")
        if not isinstance(symbols, list) or not (1 <= len(symbols) <= 10):
            raise _Err(422, "InvalidInput", "symbols must be a list of 1 to 10 tickers")
        cleaned: list[str] = []
        seen_syms: set[str] = set()
        for s in symbols:
            if not isinstance(s, str) or not s.strip() or len(s) > 64:
                raise _Err(422, "InvalidInput", "each symbol must be a non-empty string (max 64 characters)")
            st = s.strip()
            if st.upper() not in seen_syms:
                seen_syms.add(st.upper())
                cleaned.append(st)
        dates, multi, extra = _validate_fetch_args(body)
        prov = state.provider(pname)
        extra_secrets: list[str] = []
        for fn_name in ("_resolve_key", "_resolve_secret"):
            try:
                val = getattr(prov, fn_name)()
                if isinstance(val, str) and len(val) >= 4:
                    extra_secrets.append(val)
            except Exception:
                pass
        from axiom.data.providers import MissingApiKeyError, ProviderRateLimitError

        out: list[dict[str, Any]] = []
        aborted_msg: str | None = None
        deadline = time.monotonic() + BATCH_DEADLINE_S
        for sym in cleaned:
            if aborted_msg is None and time.monotonic() > deadline:
                aborted_msg = f"the batch exceeded {BATCH_DEADLINE_S:g} s"
            if aborted_msg is not None:
                out.append({"symbol": sym, "ok": False, "error": f"Skipped: {aborted_msg}"})
                continue
            try:
                with provider_slot():
                    res = prov.fetch_series(sym, dates["start"], dates["end"], **multi, **extra)
                _require_rows(res, sym)
                label = f"{pname}:{sym}" + (f" ({multi['interval']})" if multi.get("interval") not in (None, "1d") else "")
                ds = state.datasets.add_provider_result(label, res)
                out.append({"symbol": sym, "ok": True, "dataset_id": ds.id, "label": ds.label, "rows": int(ds.data.shape[0])})
            except Exception as exc:
                raw_msg = state.keys.scrub(str(exc))
                for sec_val in sorted(extra_secrets, key=len, reverse=True):
                    raw_msg = raw_msg.replace(sec_val, "***")
                msg = raw_msg[:200]
                out.append({"symbol": sym, "ok": False, "error": f"{type(exc).__name__}: {msg}"})
                if isinstance(exc, (MissingApiKeyError, ProviderRateLimitError)):
                    aborted_msg = f"{type(exc).__name__}: {msg}"
        return _json(200, {"provider": pname, "results": out})

    @app.get("/api/providers/capabilities")
    def capabilities():
        out = {}
        for pname, cls in sorted(PROVIDERS.items()):
            cap = dict(getattr(cls, "CAPABILITIES", None) or {})
            out[pname] = {"asset_classes": list(cap.get("asset_classes", [])), "intervals": list(cap.get("intervals", [])),
                          "search": bool(cap.get("search", False)), "verified": cap.get("verified", "unverified")}
        return _json(200, {"providers": out, "meta": {k: PROVIDER_META[k] for k in sorted(PROVIDER_META) if k in out}})

    @app.get("/api/providers/{name}/search")
    def provider_search(name: str, q: str = Query("", max_length=100), asset_class: str | None = Query(None, max_length=20)):
        _provider_name(name)
        if not q.strip():
            raise _Err(422, "InvalidInput", "q (search text) is required")
        if asset_class is not None and not _TOKEN.match(asset_class):
            raise _Err(422, "InvalidInput", "asset_class must be a short string")
        with provider_slot():
            rows, pv = state.provider(name).search_result(q.strip(), asset_class or None)  # provider's own endpoint only
        keys = ("symbol", "name", "asset_class", "exchange", "currency")
        prov = {"kind": "provider", "provider": pv.provider, "endpoint": pv.endpoint, "params": dict(pv.params),
                "retrieved_at": pv.retrieved_at, "sha256": pv.response_sha256, "rows": int(pv.rows)}
        return _json(200, {"results": [{k: r.get(k) for k in keys} for r in rows], "provenance": [prov]})

    # ---- TradingView integration info & isolated Pine alert webhook inbox ----
    @app.get("/api/integrations/tradingview")
    def tradingview_info():
        return _json(200, {
            "public_ohlcv_api": False,
            "official_statement": "TradingView does not offer a public retail REST API key for OHLCV market data. Scraping violates TradingView Terms of Service.",
            "supported_workflows": [
                "Upload TradingView CSV exports directly (time + open,high,low,close[,Volume] auto-detected).",
                "Receive Pine alert webhooks in the isolated alert inbox below (alerts are never added to Datasets).",
                "Use a keyed market-data provider (Alpaca, Massive/Polygon, Twelve Data, Finnhub, Alpha Vantage, Tiingo, EODHD, FMP, FRED).",
            ],
            "official_capabilities": ["Charting Libraries (bring your own data)", "Broker REST API (for brokers)", "Alert Webhooks (POST)", "Official MCP Server (OAuth 2.1, display-only)"],
            "webhook_endpoint": "/api/webhooks/tradingview",
            "webhook_header": "X-Axiom-Webhook-Token",
            "webhook_enabled": bool(state.keys.get(TV_WEBHOOK_KEY)),
            "alert_count": len(state.webhooks.list(200)),
        })

    @app.post("/api/webhooks/tradingview/token")
    def set_tv_webhook_token(body: dict[str, Any] = BODY):
        tok = body.get("token")
        if not isinstance(tok, str) or len(tok.strip()) < 16 or not _KEY_OK.match(tok.strip()):
            raise _Err(422, "InvalidInput", "token must be 16-512 printable non-space characters")
        state.keys.set(TV_WEBHOOK_KEY, tok.strip())
        return _json(200, {"enabled": True})

    @app.delete("/api/webhooks/tradingview/token")
    def clear_tv_webhook_token():
        state.keys.clear(TV_WEBHOOK_KEY)
        return _json(200, {"enabled": False})

    @app.post("/api/webhooks/tradingview")
    async def receive_tv_webhook(request: Request):
        expected = state.keys.get(TV_WEBHOOK_KEY)
        if not expected:
            raise _Err(403, "WebhookDisabled", "TradingView webhook inbox is disabled; configure a token first")
        supplied = request.headers.get("x-axiom-webhook-token", "")
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            raise _Err(401, "Unauthorized", "invalid or missing X-Axiom-Webhook-Token header")
        if not state.webhooks.check_rate_limit():
            raise _Err(429, "RateLimited", "webhook rate limit exceeded (max 60 alerts/minute)")
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                cl_int = int(cl)
                if cl_int < 0 or cl_int > 65536:
                    raise _Err(413, "PayloadTooLarge", "webhook payload exceeds 64 KB limit")
            except ValueError:
                raise _Err(400, "InvalidInput", "invalid Content-Length header") from None
        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > 65536:
                raise _Err(413, "PayloadTooLarge", "webhook payload exceeds 64 KB limit")
            chunks.append(chunk)
        raw = b"".join(chunks)
        raw_sha = hashlib.sha256(raw).hexdigest()
        text = state.keys.scrub(raw.decode("utf-8", errors="replace"))
        parsed: dict[str, Any] = {}
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                parsed = obj
            else:
                parsed = {"message": text[:2000]}
        except (ValueError, RecursionError):
            parsed = {"message": text[:2000]}

        def _clean_field(key: str, limit: int, default: str = "") -> str:
            val = parsed.get(key)
            if val is None:
                s = default
            elif isinstance(val, (str, int, float, bool)):
                s = str(val)
            elif isinstance(val, dict):
                s = "<object>"
            elif isinstance(val, list):
                s = "<array>"
            else:
                s = ""
            return state.keys.scrub(s)[:limit]

        alert_id = "alt_" + uuid.uuid4().hex[:12]
        entry = {
            "alert_id": alert_id,
            "received_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "ticker": _clean_field("ticker", 64),
            "interval": _clean_field("interval", 20),
            "action": _clean_field("action", 40),
            "price": _clean_field("price", 40),
            "message": _clean_field("message", 2000, default=text[:500]),
            "raw_sha256": raw_sha,
        }
        state.webhooks.add(entry)
        return _json(200, {"accepted": True, "alert_id": alert_id})

    @app.get("/api/webhooks/tradingview")
    def list_tv_webhooks(limit: int = Query(100, ge=1, le=200)):
        return _json(200, {"alerts": state.webhooks.list(limit), "note": "Alert events only — never loaded as OHLCV datasets."})

    @app.delete("/api/webhooks/tradingview")
    def clear_tv_webhooks():
        return _json(200, {"cleared": state.webhooks.clear()})

    # ---- indicators ----
    @app.post("/api/indicators")
    def run_indicators(body: dict[str, Any] = BODY):
        return analyses.guarded("indicators", state, _indicators, body)

    def _indicators(body: dict[str, Any]):
        items = body.get("indicators")
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_INDICATORS:
            raise _Err(422, "InvalidInput", f"indicators must be a list of 1 to {MAX_INDICATORS} items {{name, params}}")
        res = indicators.load_bars(state, body)
        cols = {k: res.frame[k].to_numpy(float) for k in res.frame.columns}
        dates = res.frame.index.to_numpy() if res.has_dates else None
        labels = indicators.x_labels(res.frame.index)
        series, used = [], []
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("name"), str):
                raise _Err(422, "InvalidInput", "each indicator must be an object with a name")
            out, p, spec = indicators.compute(it["name"], cols, dates, it.get("params"))
            series.append({"title": f"{spec.label}({', '.join(str(v) for v in p.values())})", "panel": spec.panel,
                           "columns": out, "x": labels, "dates": labels})
            used.append({"name": spec.id, "params": p})
        ds = res.datasets[0]
        prov = _dataset_prov(ds) + [{
            "kind": "indicators", "indicators": used, "column": res.names[0], "dataset_ids": [ds.id],
            "dataset_sha256": [ds.provenance["sha256"]], "table_sha256": [ds.table_sha256], "code_version": analyses.CODE_VERSION,
            "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "notes": res.notes,
            "note": "computed only from the dataset above; warm-up and missing values are null"}]
        return _json(200, {"series": series, "provenance": prov})

    # ---- saved research (local files) ----
    @app.post("/api/saves")
    def create_save(body: dict[str, Any] = BODY):
        return _json(200, saves.create(state, body))

    @app.get("/api/saves")
    def list_saves():
        return _json(200, saves.list_saves())

    @app.get("/api/saves/{save_id}/export")
    def export_save(save_id: str, format: str = Query("json")):  # noqa: A002
        data, mime, fname = saves.export(save_id, format)
        return Response(data, media_type=mime, headers={
            "Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})

    @app.get("/api/saves/{save_id}")
    def get_save(save_id: str):
        return _json(200, saves.load(save_id))

    @app.delete("/api/saves/{save_id}")
    def delete_save(save_id: str):
        saves.delete(save_id)
        return _json(200, {"deleted": save_id})

    # ---- uploads / datasets ----
    @app.post("/api/uploads")
    def upload(file: UploadFile = FILE, sheet: str | None = FORM_NONE, date_column: str | None = FORM_NONE,
               sort_by_date: bool = FORM_FALSE):
        content = file.file.read(MAX_BYTES + 1)
        name = file.filename or "upload"
        if saves.SAVE_MARKER.encode() in content:
            raise UploadError("this file is AXIOM saved research (a simulation or analysis export), never data: it cannot be loaded as a dataset")
        sh: str | int | None = None
        if sheet not in (None, ""):
            sh = int(sheet) if len(sheet) <= 4 and sheet.isascii() and sheet.isdigit() else sheet
        dc = date_column if date_column not in (None, "") else None
        up = parse_upload(name, content, date_column=dc, sheet=sh, sort_by_date=sort_by_date)
        # Only re-parse an explicit 'date' column if TradingView auto-detection did not already convert 'time' -> datetime64 'date'
        if dc is None and "date" in [str(c) for c in up.data.columns] and not pd.api.types.is_datetime64_any_dtype(up.data["date"]):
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
        with limits.slot():
            return _json(200, analyses.run_analysis(state, analysis_id, body))

    @app.post("/api/research/bundle")
    def run_research_bundle(body: dict[str, Any] = BODY):
        with limits.slot():
            return _json(200, bundle.run_bundle(state, body))

    # ---- simulation lab (separate area; never touches the dataset store) ----
    @app.get("/api/simlab/simulators")
    def list_sims():
        return _json(200, simlab.list_meta())

    @app.post("/api/simlab/run")
    def run_sim(body: dict[str, Any] = BODY):
        with limits.slot():
            return _json(200, analyses.guarded("simulation", state, simlab.run_simulation, state, body))

    # ---- annotations (drawings), per dataset sha256, local files ----
    @app.get("/api/annotations/{sha}")
    def get_annotations(sha: str):
        return _json(200, extras.get_annotations(sha))

    @app.put("/api/annotations/{sha}")
    def put_annotations(sha: str, body: dict[str, Any] = BODY):
        extra = sorted(set(body) - {"annotations"})
        if extra:
            raise _Err(422, "InvalidInput", f"unknown field(s): {', '.join(extra)}")
        return _json(200, extras.put_annotations(sha, body.get("annotations")))

    @app.delete("/api/annotations/{sha}")
    def delete_annotations(sha: str):
        return _json(200, extras.delete_annotations(sha))

    # ---- watchlists (provider + symbol + asset class only; no market data) ----
    @app.get("/api/watchlists")
    def list_watchlists():
        return _json(200, {"watchlists": extras.list_watchlists()})

    @app.post("/api/watchlists")
    def create_watchlist(body: dict[str, Any] = BODY):
        return _json(200, extras.create_watchlist(body))

    @app.put("/api/watchlists/{wid}")
    def update_watchlist(wid: str, body: dict[str, Any] = BODY):
        return _json(200, extras.update_watchlist(wid, body))

    @app.delete("/api/watchlists/{wid}")
    def delete_watchlist(wid: str):
        return _json(200, extras.delete_watchlist(wid))

    # ---- resample (derived dataset) and compare ----
    @app.post("/api/resample")
    def resample(body: dict[str, Any] = BODY):
        return _json(200, analyses.guarded("resample", state, extras.resample_dataset, state, body))

    @app.post("/api/compare")
    def compare(body: dict[str, Any] = BODY):
        return _json(200, analyses.guarded("compare", state, extras.compare, state, body))

    # ---- bar replay (the client only ever receives bars up to the session cursor) ----
    rm = replay.ReplayManager()
    app.state.replay = rm

    @app.post("/api/replay/sessions")
    def replay_start(body: dict[str, Any] = BODY):
        return _json(200, analyses.guarded("replay", state, rm.start, state, body))

    @app.post("/api/replay/sessions/{rid}/step")
    def replay_step(rid: str, body: dict[str, Any] = BODY):
        return _json(200, analyses.guarded("replay", state, rm.step, rid, body))

    @app.post("/api/replay/sessions/{rid}/orders")
    def replay_order(rid: str, body: dict[str, Any] = BODY):
        return _json(200, analyses.guarded("replay", state, rm.order, rid, body))

    @app.get("/api/replay/sessions/{rid}")
    def replay_get(rid: str):
        s = rm.get(rid)
        with s.lock:
            return _json(200, rm._reply(s, with_bars=False))

    @app.delete("/api/replay/sessions/{rid}")
    def replay_delete(rid: str):
        rm.delete(rid)
        return _json(200, {"deleted": rid})

    # ---- reports (several saved items -> one document) ----
    @app.post("/api/reports")
    def create_report(body: dict[str, Any] = BODY):
        return _json(200, extras.create_report(body))

    @app.get("/api/reports")
    def list_reports():
        return _json(200, extras.list_reports())

    @app.get("/api/reports/{rid}/export")
    def export_report(rid: str, format: str = Query("html")):  # noqa: A002
        data, mime, fname = extras.export_report(rid, format)
        return Response(data, media_type=mime, headers={
            "Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})

    @app.get("/api/reports/{rid}")
    def get_report(rid: str):
        return _json(200, extras.load_report(rid))

    @app.delete("/api/reports/{rid}")
    def delete_report(rid: str):
        return _json(200, extras.delete_report(rid))

    sd = static_dir or STATIC_DIR
    if (sd / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(sd), html=True), name="static")
    return app
