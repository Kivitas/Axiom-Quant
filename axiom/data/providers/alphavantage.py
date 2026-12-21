"""Alpha Vantage (www.alphavantage.co/query), key in the ``apikey`` query parameter.

VERIFIED from alphavantage.co/documentation (request side only, read 2026-11-25):
* ``TIME_SERIES_INTRADAY`` (``symbol``, ``interval`` 1min 5min 15min 30min 60min, ``outputsize`` compact|full, ``month``
  YYYY-MM, ``adjusted``, ``extended_hours``; premium), ``TIME_SERIES_DAILY`` (``outputsize`` full is premium),
  ``TIME_SERIES_WEEKLY``, ``TIME_SERIES_MONTHLY``; the docs group stocks, ETFs and mutual funds under these functions.
* FX: ``FX_INTRADAY`` (premium; ``from_symbol``, ``to_symbol``, ``interval`` 1min..60min), ``FX_DAILY``, ``FX_WEEKLY``,
  ``FX_MONTHLY``. Crypto: ``CRYPTO_INTRADAY`` (premium; ``symbol``, ``market``, ``interval`` 1min..60min),
  ``DIGITAL_CURRENCY_DAILY`` / ``_WEEKLY`` / ``_MONTHLY`` (``symbol``, ``market``; refreshed daily at midnight UTC; prices in
  the market currency and USD).
* Commodities: ``WTI``, ``BRENT``, ``NATURAL_GAS`` (``interval`` daily|weekly|monthly), ``COPPER``, ``ALUMINUM``, ``WHEAT``,
  ``CORN``, ``COTTON``, ``SUGAR``, ``COFFEE`` (``interval`` monthly|quarterly|annual only): value-only series (column ``value``).
  The ``symbol`` for ``asset_class='commodity'`` is the function name; other intervals than the documented ones are refused.
* ``SYMBOL_SEARCH`` (``keywords``); equities only, so searching another asset class is refused.
NOT offered: index (the only documented index endpoint is DJI, premium) and 4h bars.
UNVERIFIED (the docs page does not show response bodies and no live call is made): every response key. Assumed, and parsed
defensively: the single top-level ``... Time Series ...`` object (``Time Series (Daily)``, ``Weekly Time Series``, ...) keyed by date/time with ``"1. open"`` ... ``"5. volume"``
fields (crypto/FX variants and the market-currency ``1a``/``1b`` key forms are tolerated; volume absent for FX is NaN), a
``Meta Data`` object carrying a ``... Time Zone`` entry used to convert intraday stamps to UTC (missing or ambiguous zone ->
ProviderSchemaError, never a guess), commodity bodies ``{data:[{date, value}]}`` with ``"."`` as missing, search bodies
``{bestMatches:[{"1. symbol","2. name","3. type","4. region","8. currency"}]}``, and the error-in-200 convention
(``Error Message``; ``Note``/``Information`` for rate and premium limits). Free-tier limits UNVERIFIED. The window
``start/end`` is applied client-side.
"""

from __future__ import annotations

import re

from .base import (
    Provider,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    caps,
    clip,
    finish_frame,
    is_intraday,
    need,
    need_list,
    rows_to_frame,
    search_row,
    to_utc,
)  # fmt: skip

_AV = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "60min"}
_COMMODITY = {  # function -> {axiom interval: Alpha Vantage interval}
    **{f: {"1d": "daily", "1w": "weekly", "1mo": "monthly"} for f in ("WTI", "BRENT", "NATURAL_GAS")},
    **{f: {"1mo": "monthly"} for f in ("COPPER", "ALUMINUM", "WHEAT", "CORN", "COTTON", "SUGAR", "COFFEE")},
}
_INTRA = ["1m", "5m", "15m", "30m", "1h"]
_PERIODS = ["1d", "1w", "1mo"]
_COL = re.compile(r"^\d+[a-z]?\.\s*(open|high|low|close|volume)\b", re.I)
_TYPE = {"equity": "stock", "etf": "etf"}


def _pair(symbol: str, asset_class: str) -> tuple[str, str]:
    a, sep, b = symbol.partition("/")
    if not sep or not a or not b:
        raise ProviderRequestError(f"alphavantage: {asset_class} symbols are BASE/QUOTE pairs such as 'EUR/USD'")
    return a.strip().upper(), b.strip().upper()


class AlphaVantage(Provider):
    name = "alphavantage"
    env_var = "ALPHAVANTAGE_API_KEY"
    SUPPORT = {
        "stock": [*_INTRA, *_PERIODS], "etf": [*_INTRA, *_PERIODS], "fx": [*_INTRA, *_PERIODS],
        "crypto": [*_INTRA, *_PERIODS], "commodity": list(_PERIODS),
    }  # fmt: skip
    CAPABILITIES = caps(SUPPORT, search=True, verified="unverified")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        intra = interval in _AV
        forced: dict = {}
        if asset_class in ("stock", "etf"):
            fn = "TIME_SERIES_INTRADAY" if intra else f"TIME_SERIES_{_fnname(interval)}"
            forced = {"function": fn, "symbol": symbol}
        elif asset_class == "fx":
            a, b = _pair(symbol, asset_class)
            forced = {"function": "FX_INTRADAY" if intra else f"FX_{_fnname(interval)}", "from_symbol": a, "to_symbol": b}
        elif asset_class == "crypto":
            a, b = _pair(symbol, asset_class)
            forced = {"function": "CRYPTO_INTRADAY" if intra else f"DIGITAL_CURRENCY_{_fnname(interval)}", "symbol": a, "market": b}
        else:  # commodity: the symbol is the function name
            fn = symbol.strip().upper()
            if fn not in _COMMODITY:
                raise self.unsupported(f"commodity {symbol[:20]!r} (supported: {', '.join(_COMMODITY)})")
            if interval not in _COMMODITY[fn]:
                raise self.unsupported(f"interval {interval!r} for commodity {fn} (supported: {', '.join(_COMMODITY[fn])})")
            forced = {"function": fn, "interval": _COMMODITY[fn][interval]}
        if intra:
            forced["interval"] = _AV[interval]
        low_p = {str(k).lower(): v for k, v in params.items()}
        p = dict(forced)
        if asset_class != "commodity":
            osize = str(low_p.get("outputsize", "compact")).lower()
            if osize not in ("compact", "full"):
                raise ProviderRequestError(f"alphavantage: invalid outputsize {osize!r} (expected 'compact' or 'full')")
            p["outputsize"] = osize
        return RequestSpec("https://www.alphavantage.co/query", p, key_param="apikey")

    def check_body(self, payload):
        if isinstance(payload, dict):
            if "Error Message" in payload:
                raise ProviderRequestError(f"alphavantage: {payload['Error Message']}"[:200], 200)
            has_data = any("Time Series" in str(k) for k in payload) or "data" in payload or "bestMatches" in payload
            for k in ("Note", "Information"):
                if k in payload and not has_data:
                    raise ProviderRateLimitError(f"alphavantage: {payload[k]}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        if asset_class == "commodity":
            rows = need_list(need(payload, "data", "alphavantage response"), "alphavantage data")
            df = rows_to_frame(rows, "date", {"value": "value"}, "alphavantage commodity data")
            return clip(df, start, end)
        keys = [k for k in (payload if isinstance(payload, dict) else {}) if "Time Series" in str(k)]
        if len(keys) != 1:
            raise ProviderSchemaError("schema drift: expected exactly one 'Time Series' object in alphavantage response")
        ts = payload[keys[0]]
        if not isinstance(ts, dict):
            raise ProviderSchemaError(f"schema drift: {keys[0]!r} is not an object")
        stamps, cols = list(ts), {c: [] for c in ("open", "high", "low", "close", "volume")}
        for st in stamps:
            row = ts[st]
            if not isinstance(row, dict):
                raise ProviderSchemaError("schema drift: non-object row in alphavantage series")
            found: dict[str, str] = {}
            for k in sorted(row):  # sorted: the market-currency "1a" key precedes the USD "1b" key
                m = _COL.match(str(k))
                if m:
                    found.setdefault(m.group(1).lower(), k)
            for c in cols:
                if c == "volume" and c not in found and asset_class == "fx":
                    cols[c].append(None)  # FX bars carry no volume
                elif c not in found:
                    raise ProviderSchemaError(f"schema drift: missing {c!r} in alphavantage row")
                else:
                    cols[c].append(row[found[c]])
        intra = is_intraday(interval)
        if intra:
            tz = self._time_zone(payload)
            stamps = to_utc(stamps, tz, "alphavantage series")
        df = finish_frame(stamps, cols, "alphavantage series", None, intra)
        return clip(df, start, end, intraday=intra)

    @staticmethod
    def _time_zone(payload) -> str:
        meta = payload.get("Meta Data")
        if isinstance(meta, dict):
            for k, v in meta.items():
                if "time zone" in str(k).lower() and isinstance(v, str) and v:
                    return v
        raise ProviderSchemaError("schema drift: no time zone in alphavantage 'Meta Data' (intraday stamps cannot be put in UTC)")

    def build_search(self, q, asset_class):
        if asset_class not in (None, "stock", "etf"):
            raise self.unsupported(f"search for asset_class {asset_class!r} (SYMBOL_SEARCH covers equities)")
        return RequestSpec("https://www.alphavantage.co/query", {"function": "SYMBOL_SEARCH", "keywords": q}, key_param="apikey")

    def parse_search(self, payload, q, asset_class):
        out = []
        for r in need_list(need(payload, "bestMatches", "alphavantage search response"), "bestMatches"):
            label = _TYPE.get(str(need(r, "3. type", "alphavantage search hit")).lower())
            if asset_class is not None and label != asset_class:
                continue
            out.append(search_row(need(r, "1. symbol", "alphavantage search hit"), r.get("2. name"), label, r.get("4. region"),
                                  r.get("8. currency"), "alphavantage search"))  # fmt: skip
        return out


def _fnname(interval: str) -> str:
    return {"1d": "DAILY", "1w": "WEEKLY", "1mo": "MONTHLY"}[interval]
