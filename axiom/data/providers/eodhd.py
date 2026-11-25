"""EODHD end-of-day ``GET https://eodhd.com/api/eod/{SYMBOL.EXCHANGE}``, key in the ``api_token`` query parameter.

VERIFIED from eodhd.com/financial-apis/api-for-historical-data-and-volumes: path, ``api_token``, ``fmt=json`` (anything
else silently returns CSV, so fmt is forced), ``from``/``to`` YYYY-MM-DD inclusive, fields ``date, open, high, low, close,
adjusted_close, volume``; errors are HTTP 401/403/404 with plain-text bodies; an empty window is HTTP 200 ``[]``. Per-minute
and daily call caps exist but their numbers are UNVERIFIED.
"""

from __future__ import annotations

from .base import Provider, RequestSpec, _iso, need_list, rows_to_frame

_MAP = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj_close": "adjusted_close",
    "volume": "volume",
}


class Eodhd(Provider):
    name = "eodhd"
    env_var = "EODHD_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"fmt": "json", "from": _iso(start), "to": _iso(end)}
        p.update(params)
        p["fmt"] = "json"
        return RequestSpec(f"https://eodhd.com/api/eod/{symbol}", p, key_param="api_token")

    def parse(self, payload, symbol, start, end):
        return rows_to_frame(need_list(payload, "eodhd response"), "date", _MAP, "eodhd rows")
