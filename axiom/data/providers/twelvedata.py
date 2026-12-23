"""Twelve Data, base ``https://api.twelvedata.com``; key via ``Authorization: apikey <key>`` header (never in the URL).

VERIFIED from Twelve Data's official OpenAPI document (api.twelvedata.com/doc/swagger/openapi.json, read 2026-11-25):
* Auth: header ``Authorization: apikey <key>`` or query ``apikey``; this adapter uses the header.
* ``GET /time_series``: ``symbol`` (``AAPL``, ``EUR/USD``, ``ETH/BTC``), ``interval`` in 1min 5min 15min 30min 45min 1h 2h 4h 8h
  1day 1week 1month, ``start_date``/``end_date`` (``2006-01-02`` or ``2006-01-02T15:04:05``), ``order`` asc|desc, ``timezone``
  (``UTC`` is requested so every stamp is UTC), ``outputsize`` 1-5000 (maximum when dates are given). Response
  ``{meta:{symbol, interval, currency, exchange_timezone, exchange, mic_code, type}, values:[{datetime, open, high, low, close,
  volume}], status}`` with string numbers; ``volume`` is absent for instruments without it (FX), kept NaN.
* Errors: JSON ``{code, message, status:"error"}`` (HTTP 400/401/403/404/414/429/500; code 429 = out of credits).
* ``GET /symbol_search``: ``symbol`` (query), ``outputsize`` <=120; hits ``{symbol, instrument_name, exchange, mic_code,
  exchange_timezone, instrument_type, country, currency}``. ``instrument_type`` is mapped Common Stock/ADR/... -> stock, ETF ->
  etf, Digital Currency -> crypto, Physical Currency -> fx; other labels stay unclassified (and are dropped by a class filter).
UNCONFIRMED: whether ``/time_series`` serves the instruments listed by the ``/commodities`` catalog (offered on that
assumption; the symbol is passed as given, e.g. ``XAU/USD``); equity indices are NOT offered (no index catalog in the spec).
Truncation at 5000 rows is possible for long intraday windows. Credit/rate limits are plan dependent (not asserted here).
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRateLimitError,
    ProviderRequestError,
    RequestSpec,
    _iso,
    caps,
    clip,
    is_intraday,
    need,
    need_list,
    rows_to_frame,
    search_row,
)  # fmt: skip

_INTERVAL = {
    "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1day", "1w": "1week", "1mo": "1month",
}  # fmt: skip
_ALL = list(_INTERVAL)
MAX_OUTPUT = 5000
_CLASS = {
    "common stock": "stock", "american depositary receipt": "stock", "depositary receipt": "stock", "reit": "stock",
    "preferred stock": "stock", "etf": "etf", "digital currency": "crypto", "physical currency": "fx",
}  # fmt: skip


class TwelveData(Provider):
    name = "twelvedata"
    env_var = "TWELVEDATA_API_KEY"
    SUPPORT = {c: list(_ALL) for c in ("stock", "etf", "crypto", "fx", "commodity")}
    CAPABILITIES = caps(SUPPORT, search=True, verified="docs")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        if asset_class in ("crypto", "fx") and "/" not in symbol:
            raise ProviderRequestError(f"twelvedata: {asset_class} symbols are BASE/QUOTE pairs such as 'EUR/USD'")
        intra = is_intraday(interval)
        e = _iso(end)
        p = dict(params)
        p.update({
            "symbol": symbol, "interval": _INTERVAL[interval], "start_date": _iso(start),
            "end_date": f"{e}T23:59:59" if (intra and e) else e, "order": "asc", "timezone": "UTC", "outputsize": MAX_OUTPUT,
        })  # fmt: skip
        return RequestSpec("https://api.twelvedata.com/time_series", p, key_header="Authorization", key_prefix="apikey ")

    def check_body(self, payload):
        if isinstance(payload, dict) and payload.get("status") == "error":
            code = payload.get("code")
            cls = ProviderRateLimitError if code == 429 else ProviderRequestError
            raise cls(f"twelvedata: {payload.get('message')}"[:200], code)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        rows = need_list(need(payload, "values", "twelvedata response"), "twelvedata values")
        if len(rows) >= MAX_OUTPUT:
            raise ProviderRequestError(f"twelvedata: a full page of {MAX_OUTPUT} rows came back, so the history may be "
                                       "truncated; narrow the window")
        m = {"open": "open", "high": "high", "low": "low", "close": "close"}
        df = rows_to_frame(rows, "datetime", m, "twelvedata values", opt={"volume": "volume"}, intraday=is_intraday(interval))
        return clip(df, start, end, intraday=is_intraday(interval)) if is_intraday(interval) else df

    def build_search(self, q, asset_class):
        return RequestSpec(
            "https://api.twelvedata.com/symbol_search", {"symbol": q, "outputsize": 50},
            key_header="Authorization", key_prefix="apikey ",
        )  # fmt: skip

    def parse_search(self, payload, q, asset_class):
        out = []
        for r in need_list(need(payload, "data", "twelvedata search response"), "twelvedata search data"):
            label = _CLASS.get(str(need(r, "instrument_type", "twelvedata search hit")).lower())
            if asset_class is not None and label != asset_class:
                continue
            out.append(search_row(need(r, "symbol", "twelvedata search hit"), r.get("instrument_name"), label,
                                  r.get("exchange"), r.get("currency"), "twelvedata search"))  # fmt: skip
        return out
