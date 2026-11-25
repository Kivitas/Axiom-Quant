"""Alpha Vantage TIME_SERIES_DAILY (www.alphavantage.co/query), key in the ``apikey`` query parameter.

VERIFIED from the docs page: params ``function``, ``symbol``, ``outputsize`` (compact|full; full is premium), ``apikey``.
UNVERIFIED (docs text not retrievable here): the JSON keys ``"Time Series (Daily)"`` and ``"1. open"`` ... ``"5. volume"``,
and the error-in-200 convention (``"Error Message"`` for bad calls, ``"Note"``/``"Information"`` for rate limits). Free-tier
limits UNVERIFIED. The window ``start/end`` is applied client-side after fetch.
"""

from __future__ import annotations

from .base import Provider, ProviderRateLimitError, ProviderRequestError, RequestSpec, clip, need, rows_to_frame

_MAP = {"open": "1. open", "high": "2. high", "low": "3. low", "close": "4. close", "volume": "5. volume"}


class AlphaVantage(Provider):
    name = "alphavantage"
    env_var = "ALPHAVANTAGE_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "compact"}
        p.update(params)
        return RequestSpec("https://www.alphavantage.co/query", p, key_param="apikey")

    def check_body(self, payload):
        if isinstance(payload, dict):
            if "Error Message" in payload:
                raise ProviderRequestError(f"alphavantage: {payload['Error Message']}"[:200], 200)
            for k in ("Note", "Information"):
                if k in payload and "Time Series (Daily)" not in payload:
                    raise ProviderRateLimitError(f"alphavantage: {payload[k]}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        ts = need(payload, "Time Series (Daily)", "alphavantage response")
        if not isinstance(ts, dict):
            from .base import ProviderSchemaError

            raise ProviderSchemaError("schema drift: 'Time Series (Daily)' is not an object")
        rows = [{"date": d, **v} for d, v in ts.items()]
        return clip(rows_to_frame(rows, "date", _MAP, "alphavantage series"), start, end)
