"""Alpaca Markets historical bars adapter (stocks, ETFs, crypto), auth via key + secret headers.

Docs verified (https://docs.alpaca.markets/us/docs/historical-api, /us/reference/stockbarsingle-1,
/us/reference/get-v2-assets-1):
- Equities/ETFs: ``GET https://data.alpaca.markets/v2/stocks/{symbol}/bars``
- Auth headers: ``APCA-API-KEY-ID`` and ``APCA-API-SECRET-KEY``
- Assets list (used for local filtering in ``search``): ``GET https://paper-api.alpaca.markets/v2/assets``
- Free Basic plan: 200 calls/min, IEX real-time & SIP 15-minute delayed historical (``feed='iex'`` default).

UNVERIFIED live: crypto endpoint ``/v1beta3/crypto/us/bars``, exact response field defaults on all tiers,
and paper vs live asset endpoint entitlements were not called live in this environment (no keys present).
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import pandas as pd

from .base import (
    Provider,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    caps,
    clip,
    is_intraday,
    need,
    need_list,
    rows_to_frame,
    search_row,
)  # fmt: skip

_TF = {
    "1m": "1Min",
    "5m": "5Min",
    "15m": "15Min",
    "30m": "30Min",
    "1h": "1Hour",
    "1d": "1Day",
    "1w": "1Week",
    "1mo": "1Month",
}
_SYM_OK = re.compile(r"^[A-Za-z0-9._/-]{1,20}$")
_SAFE_FEEDS = {"iex", "sip", "otc"}
_SAFE_ADJ = {"raw", "split", "dividend", "spin-off", "all"}
_OHLCV = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"}


def _check_symbol(symbol: str, provider_name: str, asset_class: str = "stock") -> str:
    s = (symbol or "").strip().upper()
    if not s or s in (".", "..") or ".." in s or not _SYM_OK.match(s):
        raise ProviderRequestError(f"{provider_name}: invalid symbol format {str(symbol)[:24]!r}")
    if asset_class != "crypto" and "/" in s:
        raise ProviderRequestError(f"{provider_name}: '/' not allowed in {asset_class} symbol {str(symbol)[:24]!r}")
    return s


def _rfc3339(val: Any, end: bool = False) -> str | None:
    if val is None or val == "":
        return None
    t = pd.Timestamp(val)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    if end and t == t.normalize():
        t = t + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class Alpaca(Provider):
    name = "alpaca"
    env_var = "ALPACA_API_KEY"
    env_var_secondary = "ALPACA_SECRET_KEY"
    terms_note = "UNVERIFIED: Free Basic plan offers IEX real-time / 15-min delayed SIP (200 calls/min); check Alpaca terms."
    SUPPORT = {c: list(_TF) for c in ("stock", "etf", "crypto")}
    CAPABILITIES = caps(SUPPORT, search=True, verified="unverified")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        sym = _check_symbol(symbol, self.name, asset_class=asset_class)
        tf = _TF[interval]
        # Explicit case-insensitive allowlist (no parameter pollution / override bypass)
        low_p = {str(k).lower(): v for k, v in params.items()}
        feed = str(low_p.get("feed", "iex")).lower()
        if feed not in _SAFE_FEEDS:
            raise ProviderRequestError(f"alpaca: invalid feed {feed!r} (expected one of {sorted(_SAFE_FEEDS)})")
        adj = str(low_p.get("adjustment", "raw")).lower()
        if adj not in _SAFE_ADJ:
            raise ProviderRequestError(f"alpaca: invalid adjustment {adj!r}")
        p: dict[str, Any] = {
            "timeframe": tf,
            "start": _rfc3339(start, end=False),
            "end": _rfc3339(end, end=True),
            "limit": 10000,
        }
        if asset_class == "crypto":
            p["symbols"] = sym
            url = "https://data.alpaca.markets/v1beta3/crypto/us/bars"
        else:
            p["adjustment"] = adj
            p["feed"] = feed
            url = f"https://data.alpaca.markets/v2/stocks/{quote(sym, safe='')}/bars"
        return RequestSpec(
            url,
            p,
            key_header="APCA-API-KEY-ID",
            secret_header="APCA-API-SECRET-KEY",
        )

    def check_body(self, payload):
        if isinstance(payload, dict) and "message" in payload and "bars" not in payload and "symbol" not in payload:
            raise ProviderRequestError(f"alpaca: {payload['message']}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        sym = _check_symbol(symbol, self.name, asset_class=asset_class)
        if not isinstance(payload, dict):
            raise ProviderSchemaError("schema drift: expected JSON object from alpaca")
        if payload.get("next_page_token"):
            raise ProviderRequestError(
                "alpaca: response truncated (next_page_token present); narrow the date range or use a coarser interval",
                200,
            )
        bars_obj = need(payload, "bars", "alpaca response")
        if asset_class == "crypto":
            if not isinstance(bars_obj, dict):
                raise ProviderSchemaError("schema drift: expected 'bars' object for alpaca crypto")
            rows = bars_obj.get(sym)
            if rows is None:
                rows = []
            rows = need_list(rows, "alpaca crypto bars")
        else:
            rows = [] if bars_obj is None else need_list(bars_obj, "alpaca stock bars")
        df = rows_to_frame(rows, "t", _OHLCV, "alpaca bars", intraday=is_intraday(interval))
        return clip(df, start, end, intraday=is_intraday(interval))

    def build_search(self, q, asset_class):
        if asset_class is not None and asset_class not in ("stock", "etf", "crypto"):
            raise self.unsupported(f"search for asset_class {asset_class!r} (supported: stock, etf, crypto)")
        ac_param = "crypto" if asset_class == "crypto" else "us_equity"
        return RequestSpec(
            "https://paper-api.alpaca.markets/v2/assets",
            {"status": "active", "asset_class": ac_param},
            key_header="APCA-API-KEY-ID",
            secret_header="APCA-API-SECRET-KEY",
        )

    def parse_search(self, payload, q, asset_class):
        rows = need_list(payload, "alpaca assets")
        needle = q.strip().lower()
        out = []
        for r in rows:
            if not isinstance(r, dict):
                raise ProviderSchemaError("schema drift: expected object in alpaca assets")
            sym = str(need(r, "symbol", "alpaca asset") or "")
            name = str(r.get("name") or "")
            if needle and needle not in sym.lower() and needle not in name.lower():
                continue
            cls_raw = str(r.get("class") or r.get("asset_class") or "").lower()
            if cls_raw == "crypto":
                ac = "crypto"
            elif asset_class == "etf" or "etf" in name.lower().split():
                ac = "etf"
            else:
                ac = "stock"
            if asset_class == "etf" and "etf" not in name.lower():
                continue
            out.append(search_row(sym, r.get("name"), ac, r.get("exchange"), None, "alpaca assets"))
            if len(out) >= 50:
                break
        return out

    def build_test_request(self) -> RequestSpec:
        return RequestSpec(
            "https://paper-api.alpaca.markets/v2/clock",
            {},
            key_header="APCA-API-KEY-ID",
            secret_header="APCA-API-SECRET-KEY",
        )
