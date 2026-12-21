"""Polygon.io, now served as Massive: base ``https://api.massive.com``; key via ``Authorization: Bearer <key>`` (never in the URL).

VERIFIED from massive.com/docs/rest (quickstart, stocks/crypto/forex/indices custom-bars, all-tickers pages, read 2026-11-25):
* Auth: query ``apiKey`` or header ``Authorization: Bearer <key>``; this adapter uses the header.
* ``GET /v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{from}/{to}`` (same path for stocks, crypto, forex, indices);
  ``timespan`` in second minute hour day week month quarter year; ``from``/``to`` YYYY-MM-DD inclusive; ``adjusted`` (default
  true), ``sort`` asc|desc, ``limit`` (default 5000, max 50000); response ``{ticker, queryCount, resultsCount, status,
  results:[{t (ms epoch, window start, UTC), o, h, l, c, v, vw, n}], next_url?}``. Tickers: ``AAPL``; crypto ``X:BTCUSD``;
  forex ``C:EURUSD``; index ``I:NDX`` (index bars carry no ``v``: volume stays NaN).
* ``GET /v3/reference/tickers``: ``search``, ``market`` (stocks crypto fx otc indices), ``active``, ``limit`` (max 1000); hits
  ``{ticker, name, market, locale, primary_exchange, type, currency_name, active}``.
A response with ``next_url`` (more rows than ``limit``) raises ProviderRequestError instead of silently truncating: narrow the
window. NOT offered: commodities. UNCONFIRMED: the error-in-body convention (``status`` ERROR/NOT_AUTHORIZED with
``error``/``message``, assumed), whether the legacy host api.polygon.io still answers (not used), rate limits and plan limits,
and the ``type`` code of ETFs (``etf`` search filter is therefore applied client-side on ``type`` in ETF/ETN/ETS/ETV).
"""

from __future__ import annotations

from urllib.parse import quote

from .base import (
    Provider,
    ProviderRequestError,
    RequestSpec,
    _iso,
    caps,
    clip,
    finish_frame,
    is_intraday,
    need,
    need_list,
    rows_to_frame,
    search_row,
)  # fmt: skip

_SPAN = {
    "1m": (1, "minute"), "5m": (5, "minute"), "15m": (15, "minute"), "30m": (30, "minute"), "1h": (1, "hour"),
    "4h": (4, "hour"), "1d": (1, "day"), "1w": (1, "week"), "1mo": (1, "month"),
}  # fmt: skip
_PREFIX = {"crypto": "X:", "fx": "C:", "index": "I:"}
_MARKET = {"stock": "stocks", "etf": "stocks", "index": "indices", "crypto": "crypto", "fx": "fx"}
_FROM_MARKET = {"stocks": "stock", "otc": "stock", "indices": "index", "crypto": "crypto", "fx": "fx"}
_ETF_TYPES = ("ETF", "ETN", "ETS", "ETV")


class Polygon(Provider):
    name = "polygon"
    env_var = "POLYGON_API_KEY"
    SUPPORT = {c: list(_SPAN) for c in ("stock", "etf", "index", "crypto", "fx")}
    CAPABILITIES = caps(SUPPORT, search=True, verified="docs")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        pre = _PREFIX.get(asset_class)
        if pre and not symbol.startswith(pre):
            raise ProviderRequestError(f"polygon: {asset_class} tickers use the {pre!r} prefix (X:BTCUSD, C:EURUSD, I:NDX)")
        if start is None or end is None:
            raise ProviderRequestError("polygon: start and end are required")
        mult, span = _SPAN[interval]
        p = dict(params)
        p.update({"adjusted": "true", "sort": "asc", "limit": 50000})
        sym = quote(symbol, safe="")
        return RequestSpec(
            f"https://api.massive.com/v2/aggs/ticker/{sym}/range/{mult}/{span}/{_iso(start)}/{_iso(end)}",
            p, key_header="Authorization", key_prefix="Bearer ",
        )  # fmt: skip

    def check_body(self, payload):
        if isinstance(payload, dict) and str(payload.get("status", "")).upper() in ("ERROR", "NOT_AUTHORIZED"):
            raise ProviderRequestError(f"polygon: {payload.get('error') or payload.get('message')}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        intra = is_intraday(interval)
        cols = ("open", "high", "low", "close", "volume")
        if need(payload, "resultsCount", "polygon response") == 0 and "results" not in payload:
            return finish_frame([], {c: [] for c in cols}, "polygon", "ms", intra)
        if payload.get("next_url"):
            raise ProviderRequestError("polygon: more rows than one response holds (next_url present); narrow the window")
        rows = need_list(need(payload, "results", "polygon response"), "polygon results")
        m = {"open": "o", "high": "h", "low": "l", "close": "c"}
        if asset_class == "index":  # index bars carry no volume (documented): NaN
            df = rows_to_frame(rows, "t", m, "polygon bars", opt={"volume": "v"}, intraday=intra, unit="ms")
        else:
            df = rows_to_frame(rows, "t", {**m, "volume": "v"}, "polygon bars", intraday=intra, unit="ms")
        return clip(df, start, end, intraday=True) if intra else df

    def build_search(self, q, asset_class):
        p = {"search": q, "active": "true", "limit": 100}
        if asset_class is not None:
            if asset_class not in _MARKET:
                raise self.unsupported(f"search for asset_class {asset_class!r} (Polygon markets: stocks crypto fx otc indices)")
            p["market"] = _MARKET[asset_class]
        return RequestSpec("https://api.massive.com/v3/reference/tickers", p, key_header="Authorization", key_prefix="Bearer ")

    def parse_search(self, payload, q, asset_class):
        if need(payload, "status", "polygon search response") != "OK":
            raise ProviderRequestError("polygon: search did not return status OK")
        out = []
        for r in payload.get("results") or []:  # absent when there are no hits
            label = _FROM_MARKET.get(str(need(r, "market", "polygon search hit")))
            if label == "stock" and str(r.get("type", "")).upper() in _ETF_TYPES:
                label = "etf"
            if asset_class is not None and label != asset_class:
                continue
            out.append(search_row(need(r, "ticker", "polygon search hit"), r.get("name"), label, r.get("primary_exchange"),
                                  r.get("currency_name"), "polygon search"))  # fmt: skip
        return out
