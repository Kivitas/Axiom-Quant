"""Finnhub stock candles ``GET https://finnhub.io/api/v1/stock/candle``, key via ``X-Finnhub-Token`` header.

UNVERIFIED (docs page text not retrievable): endpoint, ``resolution=D`` with unix ``from``/``to``, response
``{c,h,l,o,t,v,s}`` where ``s`` is ``ok`` or ``no_data``, header name, error body ``{"error": ...}``. Whether this endpoint
is available on a free plan is UNVERIFIED (it may be restricted); a refusal surfaces as ProviderRequestError. Limits UNVERIFIED.
"""

from __future__ import annotations

import pandas as pd

from .base import Provider, ProviderRequestError, ProviderSchemaError, RequestSpec, finish_frame, need


def _unix(d, end=False):
    t = pd.Timestamp(d, tz="UTC")
    return int(t.timestamp()) + (86399 if end else 0)


class Finnhub(Provider):
    name = "finnhub"
    env_var = "FINNHUB_API_KEY"

    def build_request(self, symbol, start, end, **params):
        if start is None or end is None:
            raise ProviderRequestError("finnhub: start and end are required")
        p = {"symbol": symbol, "resolution": "D", "from": _unix(start), "to": _unix(end, True)}
        p.update(params)
        return RequestSpec("https://finnhub.io/api/v1/stock/candle", p, key_header="X-Finnhub-Token")

    def check_body(self, payload):
        if isinstance(payload, dict) and "error" in payload:
            raise ProviderRequestError(f"finnhub: {payload['error']}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        s = need(payload, "s", "finnhub response")
        names = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"}
        if s == "no_data":
            return finish_frame([], {c: [] for c in names}, "finnhub", "s")
        if s != "ok":
            raise ProviderSchemaError(f"schema drift: unexpected status {str(s)[:20]!r}")
        cols = {c: need(payload, k, "finnhub response") for c, k in names.items()}
        t = need(payload, "t", "finnhub response")
        if any(len(v) != len(t) for v in cols.values()):
            raise ProviderSchemaError("schema drift: finnhub arrays differ in length")
        return finish_frame(t, cols, "finnhub candles", "s")
