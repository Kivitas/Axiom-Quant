"""Finnhub, base ``https://finnhub.io/api/v1``; key via the ``X-Finnhub-Token`` header (never in the URL).

VERIFIED from Finnhub's official OpenAPI document (finnhub.io/static/swagger.json, read 2026-11-25) and the header form from
the official SDK sample in its docs: ``GET /stock/candle``, ``/crypto/candle``, ``/forex/candle`` with ``symbol``, ``resolution``
(1, 5, 15, 30, 60, D, W, M), ``from``/``to`` UNIX seconds; response ``{o, h, l, c, v, t, s}`` (arrays, ``s`` = ok|no_data).
Crypto symbols come from ``/crypto/symbol`` (``BINANCE:BTCUSDT``), forex from ``/forex/symbol`` (``OANDA:EUR_USD``); they are
passed as given. Only one month of intraday is returned per call (use the window); daily stock candles are split-adjusted,
intraday raw. ``GET /search?q=`` returns ``{count, result:[{description, displaySymbol, symbol, type}]}``: it is a stock/ETF
lookup, reports no exchange or currency (None), and cannot be asked for crypto/fx/commodity/index/macro (refused).
UNVERIFIED: whether ``/stock/candle`` is open on a given plan (a refusal surfaces as ProviderRequestError), rate limits,
the error body ``{"error": ...}`` (assumed), and the ``type`` label strings used to class search hits (``Common Stock`` ->
stock, ``ETP``/``ETF`` -> etf; others unclassified). ETFs and indices are not offered as separate classes (an ETF is
fetched as ``stock``).
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    caps,
    clip,
    finish_frame,
    is_intraday,
    need,
    search_row,
    unix_s,
)  # fmt: skip

_RES = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "1d": "D", "1w": "W", "1mo": "M"}
_PATH = {"stock": "stock", "crypto": "crypto", "fx": "forex"}
_LABEL = {"common stock": "stock", "adr": "stock", "etp": "etf", "etf": "etf"}


class Finnhub(Provider):
    name = "finnhub"
    env_var = "FINNHUB_API_KEY"
    SUPPORT = {c: list(_RES) for c in ("stock", "crypto", "fx")}
    CAPABILITIES = caps(SUPPORT, search=True, verified="docs")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        if start is None or end is None:
            raise ProviderRequestError("finnhub: start and end are required")
        p = dict(params)
        p.update({"symbol": symbol, "resolution": _RES[interval], "from": unix_s(start), "to": unix_s(end, True)})
        return RequestSpec(f"https://finnhub.io/api/v1/{_PATH[asset_class]}/candle", p, key_header="X-Finnhub-Token")

    def check_body(self, payload):
        if isinstance(payload, dict) and "error" in payload:
            raise ProviderRequestError(f"finnhub: {payload['error']}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        intra = is_intraday(interval)
        s = need(payload, "s", "finnhub response")
        names = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"}
        if s == "no_data":
            return finish_frame([], {c: [] for c in names}, "finnhub", "s", intra)
        if s != "ok":
            raise ProviderSchemaError(f"schema drift: unexpected status {str(s)[:20]!r}")
        cols = {c: need(payload, k, "finnhub response") for c, k in names.items()}
        t = need(payload, "t", "finnhub response")
        if any(not isinstance(v, list) for v in (t, *cols.values())) or any(len(v) != len(t) for v in cols.values()):
            raise ProviderSchemaError("schema drift: finnhub arrays differ in length")
        df = finish_frame(t, cols, "finnhub candles", "s", intra)
        return clip(df, start, end, intraday=True) if intra else df

    def build_search(self, q, asset_class):
        if asset_class not in (None, "stock", "etf"):
            raise self.unsupported(f"search for asset_class {asset_class!r} (Finnhub /search is a stock/ETF lookup)")
        return RequestSpec("https://finnhub.io/api/v1/search", {"q": q}, key_header="X-Finnhub-Token")

    def parse_search(self, payload, q, asset_class):
        results = need(payload, "result", "finnhub search response")
        if not isinstance(results, list):
            raise ProviderSchemaError("schema drift: expected list for finnhub search result")
        out = []
        for r in results:
            label = _LABEL.get(str(need(r, "type", "finnhub search hit")).lower())
            if asset_class is not None and label != asset_class:
                continue
            out.append(search_row(need(r, "symbol", "finnhub search hit"), r.get("description"), label, None, None,
                                  "finnhub search"))  # fmt: skip
        return out
