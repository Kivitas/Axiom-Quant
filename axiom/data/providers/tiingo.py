"""Tiingo end-of-day prices, ``GET https://api.tiingo.com/tiingo/daily/{ticker}/prices``.

VERIFIED from tiingo.com/documentation/end-of-day: that path, ``startDate``/``endDate`` params and fields ``date, open,
high, low, close, volume, adjOpen/High/Low/Close, adjVolume, divCash, splitFactor``. UNVERIFIED: header form
``Authorization: Token <key>`` (page says only that a token is required), error body (assumed ``{"detail": ...}``), rate limits.
"""

from __future__ import annotations

from .base import Provider, ProviderRequestError, RequestSpec, _iso, need_list, rows_to_frame

_MAP = {
    "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume", "adj_close": "adjClose",
}  # fmt: skip


class Tiingo(Provider):
    name = "tiingo"
    env_var = "TIINGO_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"startDate": _iso(start), "endDate": _iso(end)}
        p.update(params)
        return RequestSpec(
            f"https://api.tiingo.com/tiingo/daily/{symbol}/prices", p, key_header="Authorization", key_prefix="Token "
        )

    def check_body(self, payload):
        if isinstance(payload, dict) and "detail" in payload:
            raise ProviderRequestError(f"tiingo: {payload['detail']}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        return rows_to_frame(need_list(payload, "tiingo response"), "date", _MAP, "tiingo rows")
