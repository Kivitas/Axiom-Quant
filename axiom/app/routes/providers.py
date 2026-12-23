"""Provider keys, fetch, batch fetch, capabilities and symbol search. Nothing is substituted for a failed provider call."""

from __future__ import annotations

import re
import threading
import time
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query

from axiom.app.routes.common import BODY, KEY_OK, ApiError, dataset_prov, json_reply
from axiom.app.serialization import preview_rows
from axiom.app.state import AppState
from axiom.data.providers import (
    PROVIDER_META,
    PROVIDERS,
    MissingApiKeyError,
    ProviderError,
    ProviderRateLimitError,
)

_SECRETISH = re.compile(r"(?i)(key|token|secret|password|auth)")
_PARAM_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,20}$")
MAX_PARALLEL_PROVIDER_CALLS = 8
PROVIDER_WAIT_S = 10.0
BATCH_DEADLINE_S = 90.0
_RESERVED_PARAMS = ("self", "symbol", "start", "end")


def _require_rows(res: Any, symbol: str) -> None:
    if len(res.data) == 0:
        raise ProviderError(f"{res.provenance.provider}: no data for {symbol!r} in this range")


def router(state: AppState) -> APIRouter:
    r = APIRouter()
    outbound = threading.BoundedSemaphore(MAX_PARALLEL_PROVIDER_CALLS)  # keeps slow providers from using every worker

    @contextmanager
    def provider_slot():
        if not outbound.acquire(timeout=PROVIDER_WAIT_S):
            raise ApiError(503, "Busy", "too many provider requests are in progress; try again in a moment")
        try:
            yield
        finally:
            outbound.release()

    def _provider_name(name: str) -> str:
        if name not in PROVIDERS:
            raise ApiError(404, "UnknownProvider", f"unknown provider {name!r}; available: {', '.join(sorted(PROVIDERS))}")
        return name

    # ---- provider keys ----
    @r.post("/api/providers/{name}/key")
    def set_key(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        key = body.get("key")
        has_sec = "secret" in body and body.get("secret") is not None
        sec = body.get("secret") if has_sec else None
        key_clean = key.strip() if isinstance(key, str) else None
        sec_clean = sec.strip() if isinstance(sec, str) else None
        if key_clean is not None and key_clean != "":
            if not KEY_OK.fullmatch(key_clean):
                raise ApiError(422, "InvalidInput", "key must be a non-empty string of printable characters without spaces (max 512)")
        elif not (has_sec and state.keys.get(name) or (has_sec and getattr(PROVIDERS[name], "env_var_secondary", None))):
            raise ApiError(422, "InvalidInput", "key must be a non-empty string of printable characters without spaces (max 512)")
        if has_sec and (sec_clean is None or not KEY_OK.fullmatch(sec_clean)):
            raise ApiError(422, "InvalidInput", "secret must be a non-empty string of printable characters without spaces (max 512)")
        if key_clean:
            state.keys.set(name, key_clean)
        if has_sec and sec_clean:
            state.keys.set_secret(name, sec_clean)
        return json_reply(200, {"key_present": state.key_present(name)})

    @r.delete("/api/providers/{name}/key")
    def clear_key(name: str):
        _provider_name(name)
        state.keys.clear(name)
        return json_reply(200, {"key_present": state.key_present(name), "session_key_cleared": True})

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
                raise ApiError(422, "InvalidInput", f"{k} is not a valid date") from None
        extra = body.get("params") or {}
        if not isinstance(extra, dict):
            raise ApiError(422, "InvalidInput", "params must be an object")
        for k, v in extra.items():
            if k in _RESERVED_PARAMS:
                raise ApiError(422, "InvalidInput", f"parameter name {k!r} is reserved; give it at the top level")
            if not isinstance(k, str) or not _PARAM_NAME.fullmatch(k) or _SECRETISH.search(k):
                raise ApiError(422, "InvalidInput", f"parameter name {k!r} is not allowed (keys are never sent as parameters)")
            if not isinstance(v, (str, int, float, bool)) or (isinstance(v, str) and len(v) > 200):
                raise ApiError(422, "InvalidInput", f"parameter {k!r} must be a short string, number or boolean")
            if isinstance(v, float) and not np.isfinite(v):
                raise ApiError(422, "InvalidInput", f"parameter {k!r} must be a finite number")
        multi: dict[str, Any] = {}
        for k in ("asset_class", "interval"):
            v = body.get(k)
            if v is None or v == "":
                continue
            if not isinstance(v, str) or not _TOKEN.fullmatch(v):
                raise ApiError(422, "InvalidInput", f"{k} must be a short string")
            if k in extra:
                raise ApiError(422, "InvalidInput", f"give {k} at the top level, not inside params")
            multi[k] = v
        return dates, multi, extra

    @r.post("/api/providers/{name}/fetch")
    def fetch(name: str, body: dict[str, Any] = BODY):
        _provider_name(name)
        symbol = body.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip() or len(symbol) > 64:
            raise ApiError(422, "InvalidInput", "symbol must be a non-empty string (max 64 characters)")
        dates, multi, extra = _validate_fetch_args(body)
        prov = state.provider(name)
        # asset_class/interval go to the adapter, which raises UnsupportedRequestError (HTTP 422) for what it does not serve
        with provider_slot():
            res = prov.fetch_series(symbol.strip(), dates["start"], dates["end"], **multi, **extra)  # typed errors, no fallback
        _require_rows(res, symbol.strip())
        label = f"{name}:{symbol.strip()}" + (f" ({multi['interval']})" if multi.get("interval") not in (None, "1d") else "")
        ds = state.datasets.add_provider_result(label, res)
        return json_reply(200, {"dataset_id": ds.id, "label": ds.label, "columns": [str(c) for c in ds.data.columns],
                           "rows": int(ds.data.shape[0]), "preview_rows": preview_rows(ds.data), "provenance": dataset_prov(ds)})

    @r.post("/api/providers/{name}/test")
    def test_provider_key(name: str):
        _provider_name(name)
        with provider_slot():
            return json_reply(200, state.provider(name).test_key())

    @r.post("/api/providers/batch-fetch")
    def batch_fetch(body: dict[str, Any] = BODY):
        pname = body.get("provider")
        if not isinstance(pname, str):
            raise ApiError(422, "InvalidInput", "provider is required")
        _provider_name(pname)
        symbols = body.get("symbols")
        if not isinstance(symbols, list) or not (1 <= len(symbols) <= 10):
            raise ApiError(422, "InvalidInput", "symbols must be a list of 1 to 10 tickers")
        cleaned: list[str] = []
        seen_syms: set[str] = set()
        for s in symbols:
            if not isinstance(s, str) or not s.strip() or len(s) > 64:
                raise ApiError(422, "InvalidInput", "each symbol must be a non-empty string (max 64 characters)")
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
        return json_reply(200, {"provider": pname, "results": out})

    @r.get("/api/providers/capabilities")
    def capabilities():
        out = {}
        for pname, cls in sorted(PROVIDERS.items()):
            cap = dict(getattr(cls, "CAPABILITIES", None) or {})
            out[pname] = {"asset_classes": list(cap.get("asset_classes", [])), "intervals": list(cap.get("intervals", [])),
                          "search": bool(cap.get("search", False)), "verified": cap.get("verified", "unverified")}
        return json_reply(200, {"providers": out, "meta": {k: PROVIDER_META[k] for k in sorted(PROVIDER_META) if k in out}})

    @r.get("/api/providers/{name}/search")
    def provider_search(name: str, q: str = Query("", max_length=100), asset_class: str | None = Query(None, max_length=20)):
        _provider_name(name)
        if not q.strip():
            raise ApiError(422, "InvalidInput", "q (search text) is required")
        if asset_class is not None and not _TOKEN.fullmatch(asset_class):
            raise ApiError(422, "InvalidInput", "asset_class must be a short string")
        with provider_slot():
            rows, pv = state.provider(name).search_result(q.strip(), asset_class or None)  # provider's own endpoint only
        keys = ("symbol", "name", "asset_class", "exchange", "currency")
        prov = {"kind": "provider", "provider": pv.provider, "endpoint": pv.endpoint, "params": dict(pv.params),
                "retrieved_at": pv.retrieved_at, "sha256": pv.response_sha256, "rows": int(pv.rows)}
        return json_reply(200, {"results": [{k: r.get(k) for k in keys} for r in rows], "provenance": [prov]})

    return r
