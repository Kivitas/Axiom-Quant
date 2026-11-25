"""Twelve Data ``GET https://api.twelvedata.com/time_series``, key via ``Authorization: apikey <key>`` header.

UNVERIFIED (docs page was not retrievable here): endpoint, ``interval=1day``, ``start_date/end_date``, header auth (query
``apikey`` is the other documented style), response ``{meta, values:[{datetime, open, high, low, close, volume}], status}``
with string numbers, and the error-in-200 convention ``{code, message, status: "error"}`` (code 429 = rate limit). Limits UNVERIFIED.
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRateLimitError,
    ProviderRequestError,
    RequestSpec,
    _iso,
    need,
    need_list,
    rows_to_frame,
)

_MAP = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}


class TwelveData(Provider):
    name = "twelvedata"
    env_var = "TWELVEDATA_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"symbol": symbol, "interval": "1day", "start_date": _iso(start), "end_date": _iso(end), "order": "asc"}
        p.update(params)
        return RequestSpec(
            "https://api.twelvedata.com/time_series", p, key_header="Authorization", key_prefix="apikey "
        )

    def check_body(self, payload):
        if isinstance(payload, dict) and payload.get("status") == "error":
            code = payload.get("code")
            cls = ProviderRateLimitError if code == 429 else ProviderRequestError
            raise cls(f"twelvedata: {payload.get('message')}"[:200], code)

    def parse(self, payload, symbol, start, end):
        rows = need_list(need(payload, "values", "twelvedata response"), "twelvedata values")
        return rows_to_frame(rows, "datetime", _MAP, "twelvedata values")
