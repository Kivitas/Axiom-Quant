"""EODHD, key in the ``api_token`` query parameter. Tickers are ``CODE.EXCHANGE`` (``AAPL.US``, ``GSPC.INDX``,
``EURUSD.FOREX``, ``BTC-USD.CC``).

VERIFIED from eodhd.com/financial-apis (end-of-day, intraday and search pages, read 2026-11-25):
* End of day ``GET /api/eod/{TICKER}``: ``fmt=json`` (anything else silently returns CSV, so fmt is forced), ``from``/``to``
  YYYY-MM-DD, ``period`` d|w|m (any other value silently falls back to d, so it is validated here), fields ``date, open, high,
  low, close, adjusted_close, volume``; stocks, ETFs, indices, forex and crypto. Errors are HTTP 401/403/404 with plain-text
  bodies; an empty window is HTTP 200 ``[]``.
* Intraday ``GET /api/intraday/{TICKER}``: ``interval`` 1m|5m|1h, ``from``/``to`` UTC unix seconds (default: last 120 days;
  max window 120 days for 1m, 600 for 5m, 7200 for 1h), fields ``timestamp`` (UTC unix), ``datetime``, ``open, high, low,
  close, volume`` (raw, unadjusted); documented for stocks, forex and crypto (so index intraday is refused).
* Search ``GET /api/search/{query}``: ``type`` all|stock|etf|fund|index|crypto, ``limit`` 1-500, ``exchange``; hits
  ``Code, Exchange, Name, Type, Country, Currency, ...``. The server-side ``type`` filter is the only class filter (there is no
  forex/commodity type, so those searches are refused). The hit symbol is ``Code.Exchange`` (the documented ticker form).
NOT offered: commodities (docs page not found) and 15m/30m/4h bars (not served). UNVERIFIED: per-minute/daily call caps; the
Type label strings other than the examples (``Common Stock``, ``ETF``, ``Fund``) used when ``type=all``.
"""

from __future__ import annotations

from urllib.parse import quote

from .base import (
    Provider,
    RequestSpec,
    _iso,
    caps,
    clip,
    need,
    need_list,
    rows_to_frame,
    search_row,
    unix_s,
)  # fmt: skip

_DAILY = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
_PERIOD = {"1d": "d", "1w": "w", "1mo": "m"}
_INTRA = {"1m": "1m", "5m": "5m", "1h": "1h"}
_TYPE = {"stock": "stock", "etf": "etf", "index": "index", "crypto": "crypto"}
_LABEL = {"common stock": "stock", "etf": "etf", "index": "index", "crypto": "crypto"}


class Eodhd(Provider):
    name = "eodhd"
    env_var = "EODHD_API_KEY"
    SUPPORT = {
        "stock": ["1m", "5m", "1h", "1d", "1w", "1mo"],
        "etf": ["1m", "5m", "1h", "1d", "1w", "1mo"],
        "index": ["1d", "1w", "1mo"],
        "fx": ["1m", "5m", "1h", "1d", "1w", "1mo"],
        "crypto": ["1m", "5m", "1h", "1d", "1w", "1mo"],
    }
    CAPABILITIES = caps(SUPPORT, search=True, verified="docs")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        sym = quote(symbol, safe="")
        if interval in _INTRA:
            forced: dict = {"fmt": "json", "interval": _INTRA[interval]}
            if start is not None:
                forced["from"] = unix_s(start)
            if end is not None:
                forced["to"] = unix_s(end, True)
            p = dict(params)
            p.update(forced)
            return RequestSpec(f"https://eodhd.com/api/intraday/{sym}", p, key_param="api_token")
        p = dict(params)
        p.update({"fmt": "json", "from": _iso(start), "to": _iso(end), "period": _PERIOD[interval]})
        return RequestSpec(f"https://eodhd.com/api/eod/{sym}", p, key_param="api_token")

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        rows = need_list(payload, "eodhd response")
        if interval in _INTRA:  # the epoch ``timestamp`` is UTC by definition; ``datetime`` is not used
            df = rows_to_frame(rows, "timestamp", _DAILY, "eodhd intraday rows", intraday=True, unit="s")
            return clip(df, start, end, intraday=True)
        if asset_class in ("stock", "etf") and interval == "1d":
            return rows_to_frame(rows, "date", {**_DAILY, "adj_close": "adjusted_close"}, "eodhd rows")
        return rows_to_frame(rows, "date", {k: v for k, v in _DAILY.items() if k != "volume"}, "eodhd rows",
                             opt={"volume": "volume", "adj_close": "adjusted_close"})  # fmt: skip

    def build_search(self, q, asset_class):
        p = {"fmt": "json", "limit": 50}
        if asset_class is not None:
            if asset_class not in _TYPE:
                raise self.unsupported(f"search for asset_class {asset_class!r} (EODHD search types: stock, etf, index, crypto)")
            p["type"] = _TYPE[asset_class]
        return RequestSpec(f"https://eodhd.com/api/search/{quote(q, safe='')}", p, key_param="api_token")

    def parse_search(self, payload, q, asset_class):
        out = []
        for r in need_list(payload, "eodhd search response"):
            code, exch = need(r, "Code", "eodhd search hit"), need(r, "Exchange", "eodhd search hit")
            label = asset_class or _LABEL.get(str(r.get("Type", "")).lower())  # server-filtered hits carry the asked class
            out.append(search_row(f"{code}.{exch}", r.get("Name"), label, exch, r.get("Currency"), "eodhd search"))
        return out
