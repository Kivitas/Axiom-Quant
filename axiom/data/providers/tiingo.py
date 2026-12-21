"""Tiingo (api.tiingo.com); key via ``Authorization: Token <key>`` header (never in the URL).

VERIFIED from tiingo.com/documentation (general/connecting, end-of-day, iex, crypto, forex, utilities/search, read 2026-11-25):
* Auth header ``Authorization: Token <key>`` (the alternative is a ``token`` query parameter, not used).
* End of day ``GET /tiingo/daily/{ticker}/prices``: ``startDate``/``endDate``, ``resampleFreq`` (``monthly`` is the documented
  example), fields ``date, open, high, low, close, volume, adjOpen/High/Low/Close, adjVolume, divCash, splitFactor``.
* IEX intraday ``GET /iex/{ticker}/prices``: ``startDate``, ``resampleFreq`` (``5min`` is the documented example), ``columns``
  (``volume`` only appears if requested, so it is), fields ``date, open, high, low, close, volume``.
* Crypto ``GET /tiingo/crypto/prices``: ``tickers`` (``btcusd``), ``startDate``, ``resampleFreq``; entries carry ``ticker``,
  ``baseCurrency``, ``quoteCurrency``, ``priceData`` with ``date, open, high, low, close, volume, volumeNotional, tradesDone``.
* Forex ``GET /tiingo/fx/{ticker}/prices``: ``startDate``, ``resampleFreq`` (``5min``, ``1day``), fields ``date, ticker, open,
  high, low, close`` (no volume: NaN).
* Search ``GET /tiingo/utilities/search?query=`` (documented as early beta): hits ``ticker, name, assetType`` (Stock, ETF, Mutual
  Fund), ``isActive``, ``permaTicker``, ``openFIGI``; it reports no exchange or currency (None) and covers equities only, so
  other asset classes are refused. Mutual funds are left unclassified.
UNVERIFIED (hence ``verified='unverified'``): the other ``resampleFreq`` spellings (``1min 15min 30min 1hour``) used for the
requested intervals; ``endDate`` on the IEX/crypto/forex pages; that ``priceData`` is a JSON array (the page calls it an
object; an object raises ProviderSchemaError); ETF/index coverage of the daily endpoint (ETFs are requested as stocks; indices
are not offered); the HTTP error body (assumed ``{"detail": ...}``); rate limits. Weekly bars are not offered. Commodities are
not offered.
"""

from __future__ import annotations

from urllib.parse import quote

from .base import (
    Provider,
    ProviderRequestError,
    ProviderSchemaError,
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

_FREQ = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1hour", "1d": "1day"}
_OHLC = {"open": "open", "high": "high", "low": "low", "close": "close"}
_LABEL = {"stock": "stock", "etf": "etf"}


class Tiingo(Provider):
    name = "tiingo"
    env_var = "TIINGO_API_KEY"
    SUPPORT = {
        "stock": ["1m", "5m", "15m", "30m", "1h", "1d", "1mo"],
        "etf": ["1m", "5m", "15m", "30m", "1h", "1d", "1mo"],
        "fx": ["1m", "5m", "15m", "30m", "1h", "1d"],
        "crypto": ["1m", "5m", "15m", "30m", "1h", "1d"],
    }
    CAPABILITIES = caps(SUPPORT, search=True, verified="unverified")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        sym = quote(symbol, safe="")
        forced = {"startDate": _iso(start), "endDate": _iso(end)}
        if asset_class in ("stock", "etf"):
            if interval in ("1d", "1mo"):
                url = f"https://api.tiingo.com/tiingo/daily/{sym}/prices"
                if interval == "1mo":
                    forced["resampleFreq"] = "monthly"
            else:
                url = f"https://api.tiingo.com/iex/{sym}/prices"
                forced.update(resampleFreq=_FREQ[interval], columns="open,high,low,close,volume")
        elif asset_class == "fx":
            url = f"https://api.tiingo.com/tiingo/fx/{sym}/prices"
            forced["resampleFreq"] = _FREQ[interval]
        else:
            url = "https://api.tiingo.com/tiingo/crypto/prices"
            forced.update(tickers=symbol, resampleFreq=_FREQ[interval])
        p = dict(params)
        p.update(forced)
        return RequestSpec(url, p, key_header="Authorization", key_prefix="Token ")

    def check_body(self, payload):
        if isinstance(payload, dict) and "detail" in payload:
            raise ProviderRequestError(f"tiingo: {payload['detail']}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        rows = need_list(payload, "tiingo response")
        intra = is_intraday(interval)
        if asset_class == "crypto":
            if not rows:
                return finish_frame([], {c: [] for c in (*_OHLC, "volume")}, "tiingo crypto", None, intra)
            if len(rows) != 1:
                raise ProviderSchemaError("schema drift: expected one ticker entry in tiingo crypto response")
            rows = need(rows[0], "priceData", "tiingo crypto entry")
            if not isinstance(rows, list):
                raise ProviderSchemaError("schema drift: 'priceData' is not a list")
            df = rows_to_frame(rows, "date", {**_OHLC, "volume": "volume"}, "tiingo crypto bars", intraday=intra)
        elif asset_class == "fx":
            df = rows_to_frame(rows, "date", _OHLC, "tiingo fx bars", opt={"volume": "volume"}, intraday=intra)
        elif intra:
            df = rows_to_frame(rows, "date", {**_OHLC, "volume": "volume"}, "tiingo iex bars", intraday=True)
        else:
            df = rows_to_frame(rows, "date", {**_OHLC, "volume": "volume", "adj_close": "adjClose"}, "tiingo rows")
        return clip(df, start, end, intraday=True) if intra else df

    def build_search(self, q, asset_class):
        if asset_class not in (None, "stock", "etf"):
            raise self.unsupported(f"search for asset_class {asset_class!r} (Tiingo search covers stocks, ETFs and funds)")
        return RequestSpec(
            "https://api.tiingo.com/tiingo/utilities/search", {"query": q}, key_header="Authorization", key_prefix="Token "
        )  # fmt: skip

    def parse_search(self, payload, q, asset_class):
        out = []
        for r in need_list(payload, "tiingo search response"):
            label = _LABEL.get(str(need(r, "assetType", "tiingo search hit")).lower())
            if asset_class is not None and label != asset_class:
                continue
            out.append(search_row(need(r, "ticker", "tiingo search hit"), r.get("name"), label, None, None, "tiingo search"))
        return out

