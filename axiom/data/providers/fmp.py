"""Financial Modeling Prep ``GET https://financialmodelingprep.com/stable/historical-price-eod/full``, key in ``apikey``.

UNVERIFIED (docs page returned HTTP 403 to the fetch tool): endpoint, params ``symbol/from/to``, response list of
``{date, open, high, low, close, volume, ...}`` and the error-in-body convention ``{"Error Message": ...}``. Limits UNVERIFIED.
"""

from __future__ import annotations

from .base import Provider, ProviderRequestError, RequestSpec, _iso, need_list, rows_to_frame

_MAP = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}


class Fmp(Provider):
    name = "fmp"
    env_var = "FMP_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"symbol": symbol, "from": _iso(start), "to": _iso(end)}
        p.update(params)
        return RequestSpec("https://financialmodelingprep.com/stable/historical-price-eod/full", p, key_param="apikey")

    def check_body(self, payload):
        if isinstance(payload, dict) and "Error Message" in payload:
            raise ProviderRequestError(f"fmp: {payload['Error Message']}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        return rows_to_frame(need_list(payload, "fmp response"), "date", _MAP, "fmp rows")
