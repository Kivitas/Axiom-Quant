"""TradingView integration notes and the isolated Pine-alert inbox (alerts are never datasets)."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import uuid
from typing import Any

from fastapi import APIRouter, Query, Request

from axiom.app.routes.common import BODY, KEY_OK, ApiError, json_reply
from axiom.app.state import TV_WEBHOOK_KEY, AppState


def router(state: AppState) -> APIRouter:
    r = APIRouter()

    # ---- TradingView integration info & isolated Pine alert webhook inbox ----
    @r.get("/api/integrations/tradingview")
    def tradingview_info():
        return json_reply(200, {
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

    @r.post("/api/webhooks/tradingview/token")
    def set_tv_webhook_token(body: dict[str, Any] = BODY):
        tok = body.get("token")
        if not isinstance(tok, str) or len(tok.strip()) < 16 or not KEY_OK.fullmatch(tok.strip()):
            raise ApiError(422, "InvalidInput", "token must be 16-512 printable non-space characters")
        state.keys.set(TV_WEBHOOK_KEY, tok.strip())
        return json_reply(200, {"enabled": True})

    @r.delete("/api/webhooks/tradingview/token")
    def clear_tv_webhook_token():
        state.keys.clear(TV_WEBHOOK_KEY)
        return json_reply(200, {"enabled": False})

    @r.post("/api/webhooks/tradingview")
    async def receive_tv_webhook(request: Request):
        expected = state.keys.get(TV_WEBHOOK_KEY)
        if not expected:
            raise ApiError(403, "WebhookDisabled", "TradingView webhook inbox is disabled; configure a token first")
        supplied = request.headers.get("x-axiom-webhook-token", "")
        if not supplied or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            raise ApiError(401, "Unauthorized", "invalid or missing X-Axiom-Webhook-Token header")
        if not state.webhooks.check_rate_limit():
            raise ApiError(429, "RateLimited", "webhook rate limit exceeded (max 60 alerts/minute)")
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                cl_int = int(cl)
                if cl_int < 0 or cl_int > 65536:
                    raise ApiError(413, "PayloadTooLarge", "webhook payload exceeds 64 KB limit")
            except ValueError:
                raise ApiError(400, "InvalidInput", "invalid Content-Length header") from None
        chunks: list[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > 65536:
                raise ApiError(413, "PayloadTooLarge", "webhook payload exceeds 64 KB limit")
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
        return json_reply(200, {"accepted": True, "alert_id": alert_id})

    @r.get("/api/webhooks/tradingview")
    def list_tv_webhooks(limit: int = Query(100, ge=1, le=200)):
        return json_reply(200, {"alerts": state.webhooks.list(limit), "note": "Alert events only — never loaded as OHLCV datasets."})

    @r.delete("/api/webhooks/tradingview")
    def clear_tv_webhooks():
        return json_reply(200, {"cleared": state.webhooks.clear()})

    return r
